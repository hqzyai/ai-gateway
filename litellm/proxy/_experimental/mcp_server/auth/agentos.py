from __future__ import annotations

import hashlib
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import jwt
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer

from .user_api_key_auth_mcp import MCPRequestHandler


class AgentOSRoute(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str = Field(pattern="^https://")
    audience: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    organization: str = Field(min_length=1)
    identity_public_key: str = Field(min_length=1)
    signing_key: str = Field(min_length=1)
    kid: str = Field(min_length=1)
    allow_writes: bool = False


@lru_cache(maxsize=1)
def _routes(path: str) -> dict[str, AgentOSRoute]:
    return TypeAdapter(dict[str, AgentOSRoute]).validate_json(Path(path).read_bytes())


def route_for(server: MCPServer) -> AgentOSRoute | None:
    path = os.environ.get("LITELLM_AGENTOS_MCP_ROUTES")
    if not path:
        return None
    try:
        return _routes(path).get(server.server_id)
    except (ValueError, OSError):
        raise HTTPException(503, "Invalid AgentOS MCP route configuration") from None


async def authorize_invocation(
    route: AgentOSRoute,
    server: MCPServer,
    auth: UserAPIKeyAuth | None,
    header: str | dict[str, str] | None,
    tool: str,
    arguments: dict[str, Any],
) -> dict[str, str]:
    denied = HTTPException(403, "MCP invocation not authorized")
    if (
        not auth
        or not auth.user_id
        or not auth.team_id
        or not auth.api_key
        or server.url != route.url
        or server.transport != "http"
        or server.auth_type != "bearer_token"
        or server.static_headers
        or server.extra_headers
        or server.is_byok
        or server.delegate_auth_to_upstream
        or server.tool_name_to_display_name
        or not isinstance(header, dict)
    ):
        raise denied
    bearer = header.get("Authorization", "")
    if not bearer.startswith("Bearer "):
        raise denied
    try:
        claims = jwt.decode(
            bearer[7:],
            Path(route.identity_public_key).read_bytes(),
            algorithms=["RS256"],
            issuer=route.issuer,
            audience=route.audience,
            options={"require": ["sub", "org_id", "oa_user_id", "iat", "exp", "jti", "server_id", "tool", "aggregate"]},
        )
    except (jwt.PyJWTError, ValueError, TypeError, OSError):
        raise denied from None
    sid = server.server_id
    limit = claims.get("instance_tools")
    if (
        claims.get("scope") != "mcp:identity"
        or claims["server_id"] != sid
        or claims["tool"] != tool
        or claims["org_id"] != route.organization
        or claims["aud"] != route.audience
        or claims.get("gateway_team") != auth.team_id
        or claims.get("gateway_user") != auth.user_id
        or claims.get("key_binding") != hashlib.sha256(auth.api_key.encode()).hexdigest()
        or type(claims["exp"]) is not int
        or type(claims["iat"]) is not int
        or not 0 < claims["exp"] - claims["iat"] <= 90
        or type(claims["aggregate"]) is not bool
        or "instance_tools" not in claims
        or (limit is None and not claims["aggregate"])
        or (limit is not None and (not isinstance(limit, list) or tool not in limit))
    ):
        raise denied
    try:
        team = await MCPRequestHandler._get_team_object_permission(auth)
        key = auth.object_permission
        servers = await MCPRequestHandler.get_allowed_mcp_servers(auth)
        allowed = await MCPRequestHandler.is_tool_allowed_for_server(
            server_id=sid, tool_name=tool, user_api_key_auth=auth
        )
    except Exception:
        raise HTTPException(503, "MCP permissions unavailable") from None
    if (
        not team
        or sid not in (team.mcp_servers or [])
        or (key is None and auth.object_permission_id is not None)
        or (key and key.mcp_servers and sid not in key.mcp_servers)
        or (key and "no-mcp-servers" in (key.mcp_servers or []))
        or (key and (key.mcp_tool_permissions or {}).get(sid) == [])
        or (
            not claims["aggregate"]
            and (
                not key
                or sid not in (key.mcp_servers or [])
                or tool not in (key.mcp_tool_permissions or {}).get(sid, [])
            )
        )
        or sid not in servers
        or not allowed
    ):
        raise denied
    now = int(time.time())
    grant = {k: claims[k] for k in ("sub", "org_id", "oa_user_id", "server_id", "tool", "key_binding")}
    grant.update(
        iss="urn:agentos:mcp-gateway",
        aud=route.audience,
        iat=now,
        exp=min(now + 30, claims["exp"]),
        jti=str(uuid.uuid4()),
        scope="mcp:invoke",
        write=route.allow_writes,
        trace_id=claims.get("trace_id"),
    )
    for field in ("previewId", "idempotencyKey"):
        if field in arguments:
            if not isinstance(arguments[field], str) or len(arguments[field]) > 128:
                raise denied
            grant[field] = arguments[field]
    token = jwt.encode(grant, Path(route.signing_key).read_bytes(), algorithm="RS256", headers={"kid": route.kid})
    return {"Authorization": "Bearer " + token}
