import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Optional
from weakref import WeakValueDictionary

import anyio

from litellm._logging import verbose_logger


@dataclass
class Subscription:
    team_id: Optional[str]
    key_hash: Optional[str]
    send: Callable[[], Awaitable[None]]
    visible_servers: Callable[[], Awaitable[frozenset[str]]]
    listed: frozenset[str] = frozenset()
    pending: bool = False
    changes: frozenset[str] = frozenset()
    task: Optional[asyncio.Task[None]] = None

    def schedule(self, prefixes: frozenset[str] = frozenset()) -> None:
        if prefixes:
            if self.pending:
                return
            self.changes |= prefixes
        else:
            self.pending = True
        if self.task is None:
            self.task = asyncio.create_task(self._deliver())

    async def _deliver(self) -> None:
        try:
            with anyio.fail_after(5):
                while not self.pending:
                    changed = self.changes
                    self.changes = frozenset()
                    if not changed:
                        return
                    if changed & self.listed or changed & await self.visible_servers():
                        self.pending = True
                await self.send()
        except Exception:
            verbose_logger.warning("MCP tool list notification failed")
        finally:
            self.task = None


class ToolListNotifications:
    def __init__(self) -> None:
        self.sessions: WeakValueDictionary[str, Subscription] = WeakValueDictionary()

    def remove(self, sid: str) -> None:
        sub = self.sessions.pop(sid, None)
        if sub and sub.task:
            sub.task.cancel()

    def clear(self) -> None:
        for sid in tuple(self.sessions):
            self.remove(sid)

    def subscribe(self, sid: str, subscription: Subscription) -> None:
        previous = self.sessions.get(sid)
        if previous:
            subscription.listed = previous.listed
        self.remove(sid)
        self.sessions[sid] = subscription

    def permissions_changed(self, *, team_id: Optional[str] = None, key_hash: Optional[str] = None) -> None:
        for sub in self.sessions.values():
            if (team_id and team_id == sub.team_id) or (key_hash and key_hash == sub.key_hash):
                sub.schedule()

    def servers_changed(self, prefixes: frozenset[str]) -> None:
        if prefixes:
            for sub in self.sessions.values():
                sub.schedule(prefixes)

    def stream_opened(self, sid: str) -> None:
        sub = self.sessions.get(sid)
        if sub and sub.pending:
            sub.schedule()


tool_list_notifications = ToolListNotifications()
