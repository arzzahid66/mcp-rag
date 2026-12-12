"""Multi-user isolation + MCP auth. Uses the real Neon DB (skipped without DATABASE_URL).
No OpenAI / Pinecone calls are made."""
import secrets

import pytest

from rag_core.config import get_settings

pytestmark = [pytest.mark.db, pytest.mark.skipif(not get_settings().database_url, reason="DATABASE_URL not set")]


@pytest.fixture(scope="module")
def two_users():
    from rag_core import auth, db
    from rag_core.db import migrate

    migrate()
    users = []
    for name in ("alice", "bob"):
        u = auth.signup(f"test-{name}-{secrets.token_hex(4)}@example.com", "password123")
        db.execute("""INSERT INTO documents (user_id, namespace, filename, content_hash, n_chunks)
                      VALUES (%s, %s, %s, %s, 1)""",
                   (u["id"], f"u{u['id']}-{name}-doc", f"{name}.txt", secrets.token_hex(16)))
        u["key"] = auth.create_api_key(u["id"], "pytest")
        users.append(u)
    yield users
    for u in users:
        db.execute("DELETE FROM users WHERE id=%s", (u["id"],))


def test_service_only_returns_own_documents(two_users):
    from rag_core import service

    alice, bob = two_users
    assert [d["filename"] for d in service.list_documents(alice["id"])] == ["alice.txt"]
    with pytest.raises(service.NotFoundError):
        service.get_document(alice["id"], f"u{bob['id']}-bob-doc")


async def test_token_verifier_accepts_valid_rejects_bad_and_revoked(two_users):
    from mcp_server import RagOAuthProvider
    from rag_core import auth

    alice, _ = two_users
    v = RagOAuthProvider()
    tok = await v.load_access_token(alice["key"])
    assert tok is not None and tok.subject == str(alice["id"]) and tok.scopes == ["rag"]
    assert await v.load_access_token("rk_not-a-real-key") is None
    assert await v.load_access_token("Bearer junk") is None

    temp = auth.create_api_key(alice["id"], "temp")
    key_id = auth.list_api_keys(alice["id"])[0]["id"]
    auth.revoke_api_key(alice["id"], key_id)
    assert await v.load_access_token(temp) is None


async def test_oauth_flow_like_claude_ai(two_users, monkeypatch):
    """register -> authorize (-> Streamlit) -> Allow -> callback -> token (PKCE) -> /mcp -> refresh."""
    import base64
    import hashlib
    from urllib.parse import parse_qs, urlparse

    import httpx
    from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
    from mcp.server.fastmcp import FastMCP

    import mcp_server
    from rag_core import oauth

    alice, _ = two_users
    oauth.ensure_tables()
    base = "http://localhost"
    monkeypatch.setattr(mcp_server, "STREAMLIT_URL", "https://app.example")
    monkeypatch.setattr(mcp_server, "PUBLIC_URL", base)
    server = FastMCP("t", auth_server_provider=mcp_server.RagOAuthProvider(), auth=AuthSettings(
        issuer_url=base, resource_server_url=f"{base}/mcp", required_scopes=["rag"],
        client_registration_options=ClientRegistrationOptions(enabled=True, valid_scopes=["rag"],
                                                              default_scopes=["rag"]),
        revocation_options=RevocationOptions(enabled=True), validate_token_resource=False))
    server.custom_route("/oauth/callback", methods=["GET"])(mcp_server.oauth_callback)
    app = server.streamable_http_app()
    cb = "https://claude.ai/api/mcp/auth_callback"
    verifier = "v" * 64
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()

    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
        r = await c.get("/mcp")
        assert r.status_code == 401 and "resource_metadata" in r.headers["www-authenticate"]
        assert (await c.get("/.well-known/oauth-authorization-server")).json()["registration_endpoint"]

        reg = (await c.post("/register", json={"redirect_uris": [cb], "client_name": "Claude",
                                                "token_endpoint_auth_method": "none",
                                                "grant_types": ["authorization_code", "refresh_token"]})).json()
        r = await c.get("/authorize", params={"response_type": "code", "client_id": reg["client_id"],
                                              "redirect_uri": cb, "code_challenge": challenge,
                                              "code_challenge_method": "S256", "state": "xyz"})
        assert r.status_code == 302 and r.headers["location"].startswith("https://app.example/?mcp_auth=")
        request_token = parse_qs(urlparse(r.headers["location"]).query)["mcp_auth"][0]

        # What the Streamlit "Allow" button links to, after Alice logged in:
        allow = urlparse(oauth.approval_url(request_token, alice, approved=True))
        r = await c.get(allow.path + "?" + allow.query)
        assert r.status_code == 302 and r.headers["location"].startswith(cb)
        q = parse_qs(urlparse(r.headers["location"]).query)
        assert q["state"] == ["xyz"]
        assert (await c.get(allow.path + "?" + allow.query)).status_code == 400  # ticket is single-use

        tok = (await c.post("/token", data={"grant_type": "authorization_code", "code": q["code"][0],
                                            "redirect_uri": cb, "client_id": reg["client_id"],
                                            "code_verifier": verifier})).json()
        assert tok["access_token"].startswith("rk_") and tok["refresh_token"]
        headers = {"Authorization": f"Bearer {tok['access_token']}", "Accept": "application/json, text/event-stream"}
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
        assert (await c.post("/mcp", json=init, headers=headers)).status_code == 200

        new = (await c.post("/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"],
                                            "client_id": reg["client_id"]})).json()
        assert new["access_token"] != tok["access_token"]
        assert await mcp_server.RagOAuthProvider().load_access_token(tok["access_token"]) is None  # rotated

        # Cancel -> access_denied back to Claude
        r = await c.get("/authorize", params={"response_type": "code", "client_id": reg["client_id"],
                                              "redirect_uri": cb, "code_challenge": challenge,
                                              "code_challenge_method": "S256", "state": "s2"})
        rt = parse_qs(urlparse(r.headers["location"]).query)["mcp_auth"][0]
        deny = urlparse(oauth.approval_url(rt, alice, approved=False))
        r = await c.get(deny.path + "?" + deny.query)
        assert "error=access_denied" in r.headers["location"]


async def test_mcp_tools_are_scoped_to_the_caller(two_users, monkeypatch):
    from mcp.shared.memory import create_connected_server_and_client_session

    import mcp_server

    alice, bob = two_users
    monkeypatch.setenv("RAG_API_KEY", bob["key"])
    monkeypatch.setattr(mcp_server, "_stdio_user", None)
    async with create_connected_server_and_client_session(mcp_server.mcp) as client:
        me = await client.call_tool("whoami", {})
        assert me.structuredContent["user_id"] == bob["id"]

        docs = await client.call_tool("list_documents", {})
        names = [d["filename"] for d in docs.structuredContent["result"]]
        assert names == ["bob.txt"]

        # Bob cannot chat with Alice's document: same error as a non-existent one.
        res = await client.call_tool("chat", {"question": "hi", "namespace": f"u{alice['id']}-alice-doc"})
        assert res.isError and "not found" in res.content[0].text


async def test_mcp_rejects_missing_api_key(monkeypatch):
    from mcp.shared.memory import create_connected_server_and_client_session

    import mcp_server

    monkeypatch.setenv("RAG_API_KEY", "")
    monkeypatch.setattr(mcp_server, "_stdio_user", None)
    async with create_connected_server_and_client_session(mcp_server.mcp) as client:
        res = await client.call_tool("list_documents", {})
        assert res.isError and "RAG_API_KEY" in res.content[0].text
