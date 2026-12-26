import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from litellm.proxy._experimental.mcp_server import oa_notifications as oa
from litellm.proxy._experimental.mcp_server.tool_list_notifications import Subscription, ToolListNotifications
from litellm.types.mcp_server.mcp_server_manager import MCPServer

URL = "https://gateway.example/test-oa-mcp-server/mcp"


def server() -> MCPServer:
    return MCPServer(
        server_id="test",
        alias="oa",
        name="oa",
        url=URL,
        transport="http",
        authentication_token="fixture-only",
        auth_type="bearer_token",
    )


@pytest.mark.asyncio
async def test_shared_stream_replacement_and_shutdown() -> None:
    listeners = oa.OaNotifications()
    target = server()
    active = asyncio.Event()

    async def watch(config: oa.Discovery) -> None:
        assert config.token == "fixture-only"
        active.set()
        await asyncio.Event().wait()

    with (
        patch.object(oa, "route_for", return_value=Mock(url=URL)),
        patch.object(oa, "_watch", side_effect=watch) as run,
    ):
        for field, value in (
            ("alias", "product_oa"),
            ("is_byok", True),
            ("url", "https://other.example"),
            ("authentication_token", None),
            ("extra_headers", ["X-Employee"]),
        ):
            assert oa._target(target.model_copy(update={field: value})) is None
        listeners.reconcile([target])
        await asyncio.wait_for(active.wait(), 1)
        listeners.reconcile([target.model_copy()])
        run.assert_called_once()
        original = listeners._streams["test"][1]
        listeners.reconcile([])
        await listeners.close()
        assert original.cancelled()
        assert not listeners._streams


@pytest.mark.asyncio
async def test_stream_propagates_only_catalog_events_to_visible_clients() -> None:
    calls = []
    bus = ToolListNotifications()
    subscribers = [
        Subscription(str(i), None, AsyncMock(), AsyncMock(return_value=frozenset()), frozenset((prefix,)))
        for i, prefix in enumerate(("oa", "oa", "other"))
    ]
    for sub in subscribers:
        bus.subscribe(str(sub.team_id), sub)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer fixture-only"
        assert str(request.url) == URL
        if request.method == "POST":
            method = json.loads(request.content)["method"]
            calls.append(method)
            if method == "initialize":
                return httpx.Response(
                    200,
                    json={
                        "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {"listChanged": True}}}
                    },
                )
            return httpx.Response(202)
        calls.append(request.method)
        assert request.headers["accept"] == "text/event-stream"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b': connected\n\ndata: {"jsonrpc":"2.0","method":"notifications/resources/list_changed"}\n\n'
                b'data: {"jsonrpc":"2.0","method":"notifications/tools/list_changed"}\n\n'
            ),
        )

    def factory(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)

    with (
        patch.object(oa.MCPClient, "_create_httpx_client_factory", return_value=factory),
        patch.object(oa, "tool_list_notifications", bus),
        patch.object(bus, "servers_changed", wraps=bus.servers_changed) as changed,
    ):
        await oa._listen(oa.Discovery(URL, "oa", "fixture-only"))
        await asyncio.gather(*(s.task for s in subscribers if s.task))
        assert changed.call_count == 2
        assert calls == ["initialize", "notifications/initialized", "GET"]
        assert [s.send.await_count for s in subscribers] == [1, 1, 0]


@pytest.mark.asyncio
async def test_reconnect_after_eof_and_temporary_proxy_failure() -> None:
    with patch.object(
        oa, "_listen", side_effect=[None, httpx.ConnectError("offline"), asyncio.CancelledError]
    ) as listen:
        with patch.object(oa.asyncio, "sleep", new_callable=AsyncMock) as wait:
            with pytest.raises(asyncio.CancelledError):
                await oa._watch(oa.Discovery(URL, "oa", "fixture-only"))
            assert listen.await_count == 3
            assert [call.args[0] for call in wait.await_args_list] == [1, 2]
