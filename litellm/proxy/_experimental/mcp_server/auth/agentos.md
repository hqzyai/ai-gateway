# AgentOS MCP authorization

Set `LITELLM_AGENTOS_MCP_ROUTES` to a read-only JSON file path. Each key is the registered server ID. Restart the gateway after changing routes.

```json
{
  "example-server-id": {
    "url": "https://oa.example.org/mcp",
    "audience": "example-oa",
    "organization": "example-org",
    "issuer": "urn:example:bff",
    "identity_public_key": "/run/config/bff-public.pem",
    "signing_key": "/run/secrets/gateway-private.pem",
    "kid": "gateway-1",
    "allow_writes": false
  }
}
```

Register an HTTP bearer server with a discovery token and an exact HTTPS URL. Leave custom headers, tool renaming, BYOK and delegated auth disabled. Use distinct RSA key pairs for BFF identity and gateway invocation. Keep the private signing key on the gateway. Configure OA with only the gateway public JWKS and matching server ID, organization and audience. Set `gateway_authorization` on the BFF route.

For tools/call the gateway checks the BFF identity against the authenticated virtual key, team, user, server and tool. Explicit instance restrictions narrow the available tools. The aggregate entry can inherit team access. A dedicated installation needs explicit key grants. An empty tool list denies access. A successful call receives a signed grant valid for at most 30 seconds. Discovery still uses the registered token.

Writes default to off. Enable them only on designated test routes with separate keys, audiences and OA action storage. Grant both preview and execution tools. Verify denied calls after revocation and verify OA refuses direct BFF tokens before enabling writes. Unconfigured services keep their original transport.

For the test alias `oa`, each gateway worker shares one discovery stream per registered server. Allow GET and POST on the test MCP URL. The stream uses only the discovery token. On connection, reconnection or a tool list change, subscribed clients with access to that server receive a refresh notification. Clients fetch their own authorized tools. No employee credentials are retained by the listener.
