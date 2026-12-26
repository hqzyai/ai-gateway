"""Shared, discovery-only notification streams for the test OA route."""

import asyncio
import contextvars
import json
from dataclasses import dataclass, field
from typing import Iterable

import httpx
from fastapi import HTTPException

from litellm._logging import verbose_logger
from litellm.experimental_mcp_client.client import MCPClient
from litellm.types.mcp_server.mcp_server_manager import MCPServer

from .auth.agentos import route_for
from .tool_list_notifications import tool_list_notifications
from .utils import get_server_prefix


@dataclass(frozen=True)
class Discovery:
    url: str
    prefix: str
    token: str = field(repr=False)


def _target(server: MCPServer) -> Discovery | None:
    if server.alias != "oa" or not server.authentication_token:
        return None
    try:
        route = route_for(server)
    except HTTPException:
        verbose_logger.warning("Cannot load OA discovery route")
        return None
    if (
        not route
        or route.url != server.url
        or server.transport != "http"
        or server.auth_type != "bearer_token"
        or server.static_headers
        or server.extra_headers
        or server.is_byok
        or server.delegate_auth_to_upstream
    ):
        return None
    return Discovery(route.url, get_server_prefix(server) or server.alias, server.authentication_token)


async def _listen(target: Discovery) -> None:
    from httpx_sse import aconnect_sse

    client = MCPClient(server_url=target.url)
    factory = client._create_httpx_client_factory()
    headers = {"Authorization": f"Bearer {target.token}", "Accept": "application/json, text/event-stream"}
    async with factory(headers=headers, timeout=httpx.Timeout(60, connect=10)) as http:
        http.follow_redirects = False
        response = await http.post(
            target.url,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "clientInfo": {"name": "agentos-oa-discovery", "version": "1"},
                    "capabilities": {},
                },
            },
        )
        response.raise_for_status()
        result = response.json()["result"]
        if result["capabilities"].get("tools", {}).get("listChanged") is not True:
            raise ValueError("OA tool notifications unavailable")
        http.headers["MCP-Protocol-Version"] = result["protocolVersion"]
        initialized = await http.post(target.url, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        initialized.raise_for_status()
        async with aconnect_sse(http, "GET", target.url) as source:
            source.response.raise_for_status()
            if source.response.headers.get("content-type", "").split(";")[0].strip() != "text/event-stream":
                raise ValueError("Expected OA event stream")
            changed = frozenset((target.prefix,))
            tool_list_notifications.servers_changed(changed)
            async for event in source.aiter_sse():
                if not event.data:
                    continue
                message = json.loads(event.data)
                if (
                    isinstance(message, dict)
                    and message.get("jsonrpc") == "2.0"
                    and "id" not in message
                    and message.get("method") == "notifications/tools/list_changed"
                ):
                    tool_list_notifications.servers_changed(changed)


async def _watch(target: Discovery) -> None:
    delay = 1
    loop = asyncio.get_running_loop()
    while True:
        started = loop.time()
        try:
            await _listen(target)
        except Exception as exc:
            verbose_logger.warning("OA discovery stream interrupted (%s), reconnecting", type(exc).__name__)
        if loop.time() - started >= 60:
            delay = 1
        await asyncio.sleep(delay)
        delay = min(60, delay * 2)


class OaNotifications:
    def __init__(self) -> None:
        self._streams: dict[str, tuple[Discovery, asyncio.Task[None]]] = {}
        self._closing: set[asyncio.Task[None]] = set()

    def reconcile(self, servers: Iterable[MCPServer]) -> None:
        desired = {s.server_id: target for s in servers if (target := _target(s)) is not None}
        for sid, (current, task) in tuple(self._streams.items()):
            if current != desired.get(sid) or task.done():
                del self._streams[sid]
                self._closing.add(task)
                task.add_done_callback(self._closing.discard)
                task.cancel()
        for sid, target in desired.items():
            if sid not in self._streams:
                task = contextvars.Context().run(asyncio.create_task, _watch(target))
                self._streams[sid] = target, task

    async def close(self) -> None:
        self.reconcile(())
        await asyncio.gather(*self._closing, return_exceptions=True)
