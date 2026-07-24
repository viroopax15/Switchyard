# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP endpoint serving a ``Switchyard`` as ``POST /v1/messages`` (Anthropic Messages API).

Paper-thin by design: wrap the raw JSON body in a Rust-backed Anthropic request,
run the chain, serialize the result.  All Anthropic ↔ OpenAI format
conversion lives inside the chain (``TranslationEngine`` and
``TranslationEngine``), so the endpoint itself contains zero
translation logic.

Streaming contract:

- When the request body carries ``"stream": true``, the chain's
  translation engine surfaces an async iterator of Anthropic event dicts; the
  endpoint frames them into Anthropic-style named-event SSE
  (``event: message_start\\ndata: {...}\\n\\n``, …) via
  :func:`iter_anthropic_sse`.
- Non-streaming requests return the Anthropic ``Message`` body as JSON.
"""

import logging
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from switchyard.lib.endpoints.base import Endpoint as NemoSwitchyardEndpoint
from switchyard.lib.endpoints.dispatch import (
    dispatch_chat_request,
    invalid_request_response,
    serialize_chain_result,
)
from switchyard.lib.endpoints.sse_helpers import iter_anthropic_sse
from switchyard.lib.endpoints.upstream_error import (
    context_exhausted_response,
    handle_chain_exception,
)
from switchyard.lib.proxy_context import ProxyContext
from switchyard.lib.request_metadata import (
    RequestMetadata,
    attach_caller_api_key,
    attach_request_metadata,
)
from switchyard_rust.core import (
    ChatRequest,
    SwitchyardContextPoolExhaustedError,
    SwitchyardContextWindowExceededError,
)

log = logging.getLogger(__name__)

#: Anthropic Messages API version sent upstream on forwarded count-token calls.
_ANTHROPIC_VERSION = "2023-06-01"


def _count_tokens_url(base_url: str | None) -> str:
    """Return the ``/v1/messages/count_tokens`` URL for *base_url*.

    Mirrors the native Anthropic backend's ``/v1/messages`` join so a target's
    ``base_url`` (bare host, ``/v1``, or ``/v1/messages``) resolves the same way.
    """
    base = (base_url or "https://api.anthropic.com").rstrip("/")
    if base.endswith("/v1/messages"):
        return f"{base}/count_tokens"
    if base.endswith("/v1"):
        return f"{base}/messages/count_tokens"
    return f"{base}/v1/messages/count_tokens"


def _strip_unsupported_output_config(body: dict[str, Any]) -> None:
    """Drop ``output_config.format`` from an inbound Anthropic body in place.

    Claude Code 2.1.1x sends ``output_config.format`` (a structured-output
    schema) that upstream Anthropic model groups reject with HTTP 400.
    ``output_config.effort`` is accepted, so only the ``format`` key is
    removed; if that leaves ``output_config`` empty it is dropped entirely.
    """
    oc = body.get("output_config")
    if isinstance(oc, dict) and "format" in oc:
        oc.pop("format", None)
        if not oc:
            body.pop("output_config", None)


class AnthropicMessagesEndpoint(NemoSwitchyardEndpoint):
    """Composable endpoint that exposes ``POST /v1/messages``."""

    def register(self, app: FastAPI) -> None:
        """Attach ``POST /v1/messages`` onto *app*."""
        router = APIRouter()

        @router.post("/v1/messages", response_model=None)
        async def anthropic_messages(
            request: Request,
            body: Annotated[dict[str, Any], Body(...)],
        ) -> Response:
            """Anthropic-compatible Messages endpoint."""
            obj = request.app.state.switchyard
            _strip_unsupported_output_config(body)
            model = str(body.get("model", "<none>"))
            stream = bool(body.get("stream"))
            log.debug(
                "POST /v1/messages model=%s stream=%s keys=%s",
                model,
                stream,
                list(body.keys()),
            )
            ctx = ProxyContext()
            attach_request_metadata(
                ctx,
                RequestMetadata.from_headers(request.headers),
                request.headers,
            )
            attach_caller_api_key(ctx, request.headers)

            chat_request = ChatRequest.anthropic(body)
            # Reject semantically invalid input (e.g. empty messages) at the
            # inbound boundary; raises SwitchyardInvalidRequestError -> 400.
            chat_request.validate()

            try:
                result: Any = await dispatch_chat_request(obj, chat_request, ctx)
                if not isinstance(result, Response):
                    log.debug(
                        "POST /v1/messages chain returned model=%s stream=%s result=%s",
                        model,
                        stream,
                        type(result).__name__,
                    )
                return serialize_chain_result(
                    result, stream=stream, sse_iter=iter_anthropic_sse, ctx=ctx
                )
            except (SwitchyardContextPoolExhaustedError, SwitchyardContextWindowExceededError) as exc:
                return context_exhausted_response(exc, inbound="anthropic")
            except Exception as exc:
                return handle_chain_exception(
                    exc,
                    ctx,
                    inbound="anthropic",
                    log_msg=f"POST /v1/messages chain raised model={model}",
                )

        @router.post("/v1/messages/count_tokens", response_model=None)
        async def anthropic_count_tokens(
            request: Request,
            body: Annotated[dict[str, Any], Body(...)],
        ) -> Response:
            """Anthropic-compatible token counting.

            Routing chains produce completions, not token counts, so this
            forwards the request to the route bundle's Anthropic-format target
            (the same upstream the capable tier calls) using that target's own
            credentials and model. Returns 400 when no Anthropic target exists.
            """
            target = getattr(request.app.state.switchyard, "anthropic_target", None)
            if target is None:
                return invalid_request_response(
                    "count_tokens is unavailable: the route bundle declares no "
                    "Anthropic-format target to forward to",
                    code="no_anthropic_target",
                )
            _strip_unsupported_output_config(body)
            body["model"] = target.model
            headers = {
                "content-type": "application/json",
                "anthropic-version": _ANTHROPIC_VERSION,
                **(target.extra_headers or {}),
            }
            if target.api_key:
                headers["x-api-key"] = target.api_key
            try:
                async with httpx.AsyncClient(
                    timeout=target.endpoint.timeout_secs or 30.0
                ) as client:
                    upstream = await client.post(
                        _count_tokens_url(target.base_url), json=body, headers=headers,
                    )
            except httpx.HTTPError as exc:
                log.warning("POST /v1/messages/count_tokens upstream error: %s", exc)
                return JSONResponse(
                    status_code=502,
                    content={
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": f"count_tokens upstream request failed: {exc}",
                        },
                    },
                )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type="application/json",
            )

        app.include_router(router, tags=["Anthropic Compatible"])
