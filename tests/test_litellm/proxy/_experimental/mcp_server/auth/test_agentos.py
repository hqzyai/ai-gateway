import hashlib
import json
import time
from unittest.mock import AsyncMock

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

from litellm.proxy._experimental.mcp_server.auth.agentos import route_for, authorize_invocation
from litellm.proxy._experimental.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@pytest.mark.asyncio
async def test_gateway_receipt_is_bound_to_identity_key_tool_and_server(tmp_path, monkeypatch):
    signer = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    gateway = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = tmp_path / "identity.pem"
    public.write_bytes(
        signer.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    private = tmp_path / "gateway.pem"
    private.write_bytes(
        gateway.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    server = MCPServer(
        server_id="sid",
        name="renamed",
        alias="new",
        url="https://oa.example/mcp",
        transport="http",
        auth_type="bearer_token",
    )
    acl = LiteLLM_ObjectPermissionTable(
        object_permission_id="acl", mcp_servers=["sid"], mcp_tool_permissions={"sid": ["oa_custom"]}
    )
    auth = UserAPIKeyAuth(api_key="sk-fixture", user_id="u", team_id="t", object_permission=acl)
    routes = tmp_path / "routes.json"
    routes.write_text(
        json.dumps(
            {
                "sid": dict(
                    url=server.url,
                    issuer="bff",
                    audience="source",
                    organization="org",
                    identity_public_key=str(public),
                    signing_key=str(private),
                    kid="gw",
                )
            }
        )
    )
    monkeypatch.setenv("LITELLM_AGENTOS_MCP_ROUTES", str(routes))
    route = route_for(server)
    assert route and route.allow_writes is False
    monkeypatch.setattr(MCPRequestHandler, "_get_team_object_permission", AsyncMock(return_value=acl))
    monkeypatch.setattr(MCPRequestHandler, "get_allowed_mcp_servers", AsyncMock(return_value=["sid"]))
    now = int(time.time())
    claims = dict(
        iss="bff",
        sub="employee",
        org_id="org",
        oa_user_id="42",
        iat=now,
        exp=now + 90,
        jti="request",
        aud="source",
        server_id="sid",
        tool="oa_custom",
        scope="mcp:identity",
        gateway_team="t",
        gateway_user="u",
        key_binding=hashlib.sha256(auth.api_key.encode()).hexdigest(),
        instance_tools=None,
        aggregate=True,
    )

    async def invoke(**changes):
        identity = jwt.encode({**claims, **changes}, signer, algorithm="RS256")
        return await authorize_invocation(
            route,
            server,
            auth,
            {"Authorization": "Bearer " + identity},
            "oa_custom",
            {"previewId": "preview", "idempotencyKey": "once"},
        )

    response = await invoke()
    grant = jwt.decode(
        response["Authorization"][7:],
        gateway.public_key(),
        algorithms=["RS256"],
        audience="source",
        issuer="urn:agentos:mcp-gateway",
    )
    assert grant["scope"] == "mcp:invoke" and not grant["write"]
    assert grant["tool"] == "oa_custom" and grant["previewId"] == "preview" and grant["idempotencyKey"] == "once"
    assert grant["exp"] - grant["iat"] <= 30
    for patch in (
        dict(instance_tools=[]),
        dict(instance_tools=["other"]),
        dict(key_binding="other"),
        dict(tool="other"),
        dict(server_id="other"),
        dict(gateway_team="other"),
        dict(aggregate=False),
        dict(scope="oa:read"),
        dict(exp=now - 1),
    ):
        with pytest.raises(HTTPException):
            await invoke(**patch)
    original_key = auth.object_permission
    auth.object_permission = None
    auth.object_permission_id = None
    await invoke()
    auth.object_permission_id = "unresolved"
    with pytest.raises(HTTPException):
        await invoke()
    auth.object_permission = original_key
    auth.object_permission_id = None
    route.allow_writes = True
    response = await invoke(instance_tools=["oa_custom"])
    assert jwt.decode(response["Authorization"][7:], gateway.public_key(), algorithms=["RS256"], audience="source")[
        "write"
    ]
    acl.mcp_tool_permissions = {"sid": []}
    with pytest.raises(HTTPException):
        await invoke()
    acl.mcp_tool_permissions = {}
    acl.mcp_servers = []
    with pytest.raises(HTTPException):
        await invoke()
    monkeypatch.setattr(MCPRequestHandler, "_get_team_object_permission", AsyncMock(side_effect=TimeoutError))
    with pytest.raises(HTTPException) as exc:
        await invoke()
    assert exc.value.status_code == 503
