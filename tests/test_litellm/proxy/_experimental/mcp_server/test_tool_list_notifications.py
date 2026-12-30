import asyncio
import socket
from unittest.mock import AsyncMock, Mock, call, patch

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import ServerNotification, Tool, ToolListChangedNotification
from starlette.requests import Request

from litellm.proxy._experimental.mcp_server import server
from litellm.proxy._experimental.mcp_server.faults.list_outcomes import ServerListFault, ServerListOk
from litellm.proxy._experimental.mcp_server.tool_list_notifications import (
    Subscription,
    ToolListNotifications,
    tool_list_notifications,
)
from litellm.proxy._experimental.mcp_server.db import LiteLLM_MCPServerTable
from litellm.proxy._experimental.mcp_server.mcp_server_manager import MCPServerManager
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.proxy._types import UserAPIKeyAuth


@pytest.mark.asyncio
async def test_notifications_scope_and_replay() -> None:
    bus = ToolListNotifications()
    send = AsyncMock()
    other = AsyncMock()
    first = Subscription("team", "hash", send, AsyncMock(return_value=frozenset(("new",))), frozenset(("old",)))
    second = Subscription("other", "b", other, AsyncMock(return_value=frozenset()))
    bus.subscribe("a", first)
    bus.subscribe("b", second)
    bus.permissions_changed(team_id="team")
    bus.permissions_changed(key_hash="hash")
    await asyncio.sleep(0)
    send.assert_awaited_once_with()
    bus.stream_opened("a")
    await asyncio.sleep(0)
    assert send.await_count == 2
    for alias in ("new", "old"):
        first = Subscription("team", "hash", send, first.visible_servers, first.listed)
        bus.subscribe("a", first)
        bus.servers_changed(frozenset({alias}))
        await asyncio.sleep(0)
    assert send.await_count == 4
    other.assert_not_awaited()
    bus.remove("a")
    bus.permissions_changed(team_id="team")
    await asyncio.sleep(0)
    assert send.await_count == 4


@pytest.mark.asyncio
async def test_streamable_http_refreshes_same_session(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("session_manager_stateless", "session_manager_stateful", "sse_session_manager"):
        manager = server.StreamableHTTPSessionManager(app=server.server, stateless=name != "session_manager_stateful")
        monkeypatch.setattr(server, name, manager)
    auth = UserAPIKeyAuth(api_key="sk-test-only", team_id="example")

    async def authenticate(scope, path):
        return auth, None, None, {}, {}, dict(Request(scope).headers)

    monkeypatch.setattr(server, "extract_mcp_auth_context", authenticate)
    monkeypatch.setattr(server, "_get_allowed_mcp_servers", AsyncMock(return_value=[]))
    listing = AsyncMock(return_value=server.AggregateToolListing(tools=[], outcomes={}))
    monkeypatch.setattr(server, "_list_mcp_tools", listing)
    changed = asyncio.Event()

    async def receive(message):
        if isinstance(message, ServerNotification) and isinstance(message.root, ToolListChangedNotification):
            changed.set()

    app = uvicorn.Server(uvicorn.Config(server.handle_streamable_http_mcp, lifespan="off", log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp/"
        async with server.lifespan(None):
            task = asyncio.create_task(app.serve(sockets=[sock]))
            try:
                while not app.started:
                    if task.done():
                        await task
                        pytest.fail("HTTP server failed to start")
                    await asyncio.sleep(0.01)
                async with httpx.AsyncClient(trust_env=False) as http:
                    async with streamable_http_client(url, http_client=http) as (reader, writer, get_id):
                        async with ClientSession(reader, writer, message_handler=receive) as client:
                            init = await client.initialize()
                            assert init.capabilities.tools.listChanged
                            sid = get_id()
                            assert sid
                            assert (await client.list_tools()).tools == []
                            assert sid in tool_list_notifications.sessions
                            bound = tool_list_notifications.sessions[sid]
                            with patch.object(server, "get_active_auth_context", return_value=None):
                                await client.list_tools()
                            assert tool_list_notifications.sessions[sid] is bound
                            listing.return_value = server.AggregateToolListing(
                                tools=[Tool(name="demo", inputSchema={"type": "object"})], outcomes={}
                            )
                            tool_list_notifications.permissions_changed(team_id="example")
                            await asyncio.wait_for(changed.wait(), 3)
                            assert [t.name for t in (await client.list_tools()).tools] == ["demo"]
                            changed.clear()
                            listing.return_value = server.AggregateToolListing(
                                tools=[], outcomes={"demo": ServerListFault(tag="timeout")}
                            )
                            assert not (await client.list_tools()).tools
                            await asyncio.wait_for(changed.wait(), 4)
                            listing.return_value = server.AggregateToolListing(
                                tools=[Tool(name="demo", inputSchema={"type": "object"})],
                                outcomes={"demo": ServerListOk(tool_count=1)},
                            )
                            assert [t.name for t in (await client.list_tools()).tools] == ["demo"]
                            assert tool_list_notifications.sessions[sid].retry_count == 0
                            assert tool_list_notifications.sessions[sid].retry_timer is None
                            assert get_id() == sid
                            assert not tool_list_notifications.sessions[sid].pending
                assert sid not in tool_list_notifications.sessions
            finally:
                app.should_exit = True
                await task


@pytest.mark.asyncio
async def test_registry_changes_notify_on_rename_disable_and_reenable(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = MCPServerManager()
    row = LiteLLM_MCPServerTable(server_id="one", transport="http", server_name="demo", approval_status="active")
    original = MCPServer(server_id="one", name="demo", alias="before", transport="http")
    renamed = original.model_copy(update={"alias": "after"})
    monkeypatch.setattr(manager, "build_mcp_server_from_table", AsyncMock(side_effect=[original, renamed, renamed]))
    changes = Mock()
    monkeypatch.setattr(tool_list_notifications, "servers_changed", changes)
    await manager.add_server(row)
    await manager.update_server(row)
    await manager.update_server(row.model_copy(update={"approval_status": "rejected"}))
    assert not manager.registry
    await manager.update_server(row)
    assert manager.registry["one"] is renamed
    manager.remove_server(row)
    assert changes.call_args_list == [
        call(frozenset({"before"})),
        call(frozenset({"before", "after"})),
        call(frozenset({"after"})),
        call(frozenset({"after"})),
        call(frozenset({"after"})),
    ]


@pytest.mark.asyncio
async def test_key_only_changes_and_failed_delivery() -> None:
    bus = ToolListNotifications()
    send = AsyncMock(side_effect=[ConnectionError(), None])
    other = AsyncMock()
    first = Subscription("team", "one", send, AsyncMock())
    second = Subscription("team", "two", other, AsyncMock())
    bus.subscribe("a", first)
    bus.subscribe("b", second)
    bus.permissions_changed(key_hash="one")
    await asyncio.sleep(0)
    assert first.pending and not second.pending
    bus.stream_opened("a")
    await asyncio.sleep(0)
    assert send.await_count == 2
    other.assert_not_awaited()
    bus.clear()
    assert not bus.sessions


@pytest.mark.asyncio
async def test_recovery_is_bounded_and_cancelled_on_session_removal() -> None:
    bus = ToolListNotifications()
    send = AsyncMock()
    with patch("litellm.proxy._experimental.mcp_server.tool_list_notifications._RETRY_DELAYS", (60, 60)):
        timer = None
        for attempt in range(3):
            sub = Subscription("team", "hash", send, AsyncMock())
            bus.subscribe("a", sub)
            if timer is not None:
                assert timer.cancelled()
            sub.listing_finished(frozenset({"wiki"}), True)
            timer = sub.retry_timer
            if attempt < 2:
                assert timer is not None
            else:
                assert timer is None
        sub = Subscription("team", "hash", send, AsyncMock())
        bus.subscribe("b", sub)
        sub.listing_finished(frozenset({"wiki"}), True)
        bus.remove("b")
        assert sub.retry_timer is not None and sub.retry_timer.cancelled()
        send.assert_not_awaited()
