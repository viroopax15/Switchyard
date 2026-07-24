# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``POST /v1/messages/count_tokens`` on the Anthropic endpoint."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from switchyard.lib.backends.llm_target import LlmTarget
from switchyard.lib.endpoints.anthropic_messages_endpoint import AnthropicMessagesEndpoint
from switchyard.lib.route_table import RouteTable


class _CapturingClient:
    """Fake ``httpx.AsyncClient`` that records the forwarded count-tokens call."""

    captured: dict[str, Any] = {}

    def __init__(self, **_kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> _CapturingClient:
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False

    async def post(
        self, url: str, *, json: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        type(self).captured = {"url": url, "json": json, "headers": headers}
        return httpx.Response(200, json={"input_tokens": 42})


def _app(table: RouteTable) -> FastAPI:
    app = FastAPI()
    AnthropicMessagesEndpoint().register(app)
    app.state.switchyard = table
    return app


def test_count_tokens_forwards_to_anthropic_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forwards to the noted Anthropic target with its key, version, and model."""
    monkeypatch.setattr(
        "switchyard.lib.endpoints.anthropic_messages_endpoint.httpx.AsyncClient",
        _CapturingClient,
    )
    table = RouteTable()
    table.note_anthropic_target(
        LlmTarget(
            id="strong",
            model="claude-opus-4-8",
            format="anthropic",
            base_url="https://up.example/v1",
            api_key="secret-key",
        )
    )

    with TestClient(_app(table)) as client:
        resp = client.post(
            "/v1/messages/count_tokens",
            json={"model": "switchyard", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 200
    assert resp.json() == {"input_tokens": 42}
    captured = _CapturingClient.captured
    assert captured["url"] == "https://up.example/v1/messages/count_tokens"
    assert captured["headers"]["x-api-key"] == "secret-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    # The inbound route name is rewritten to the real upstream model.
    assert captured["json"]["model"] == "claude-opus-4-8"


def test_count_tokens_without_anthropic_target_returns_400() -> None:
    """A route bundle with no Anthropic target yields a clean 400, not a hang."""
    with TestClient(_app(RouteTable())) as client:
        resp = client.post(
            "/v1/messages/count_tokens",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "no_anthropic_target"
