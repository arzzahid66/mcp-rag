"""OAuth 2.1 for remote MCP clients (claude.ai connectors, Claude Code `/mcp` login).

The MCP server is the authorization server; Streamlit is only the login screen.

    claude.ai ──/register──▶ MCP server            (dynamic client registration, stored in Neon)
    claude.ai ──/authorize─▶ MCP server ──302──▶ Streamlit /?mcp_auth=<signed request>
    user logs in on Streamlit, clicks "Allow"  ──▶ MCP server /oauth/callback?ticket=<signed ticket>
    MCP server ──302──▶ claude.ai redirect_uri?code=...&state=...
    claude.ai ──/token (code + PKCE verifier)──▶ access token (an `rk_` API key) + refresh token

Streamlit and the MCP server share no memory, only APP_SECRET_KEY and Neon, so the request
and the ticket are short-lived signed JWTs: nobody can forge them or change the redirect target.

Nothing here imports `mcp`, so Streamlit can use it without the MCP SDK installed.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from typing import Any

import jwt

from . import db
from .auth import API_KEY_PREFIX, AuthError
from .config import get_settings

REQUEST_TTL = 15 * 60   # time the user has to log in on Streamlit
TICKET_TTL = 5 * 60     # time between clicking "Allow" and reaching the callback
CODE_TTL = 5 * 60       # authorization code lifetime
_REQ_AUD, _TICKET_AUD = "mcp-oauth-request", "mcp-oauth-ticket"

SCHEMA = """
CREATE TABLE IF NOT EXISTS oauth_clients (
    client_id  TEXT PRIMARY KEY,
    info       JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS oauth_codes (
    code_hash  TEXT PRIMARY KEY,
    ticket_id  TEXT NOT NULL UNIQUE,          -- a ticket can be redeemed only once
    client_id  TEXT NOT NULL,
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    data       JSONB NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    used_at    TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS oauth_refresh_tokens (
    token_hash TEXT PRIMARY KEY,
    client_id  TEXT NOT NULL,
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    api_key_id BIGINT REFERENCES api_keys(id) ON DELETE SET NULL,
    scopes     TEXT NOT NULL DEFAULT '',
    resource   TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at TIMESTAMPTZ
);
"""


def ensure_tables() -> None:
    with db.conn() as c:
        c.execute(SCHEMA)


def _h(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _secret() -> str:
    return get_settings().app_secret_key


# ---------------------------------------------------------------- signed request / ticket
def sign_request(params: dict[str, Any], callback_url: str) -> str:
    """MCP server -> Streamlit. Carries the whole /authorize request plus where to come back."""
    now = int(time.time())
    payload = {**params, "cb": callback_url, "jti": uuid.uuid4().hex, "iat": now, "exp": now + REQUEST_TTL,
               "aud": _REQ_AUD}
    return jwt.encode(payload, _secret(), algorithm="HS256")


def read_request(token: str) -> dict:
    try:
        return jwt.decode(token, _secret(), algorithms=["HS256"], audience=_REQ_AUD)
    except jwt.ExpiredSignatureError:
        raise AuthError("This connection request expired. Start again from Claude.") from None
    except jwt.PyJWTError:
        raise AuthError("Invalid connection request.") from None


def approval_url(request_token: str, user: dict | None, approved: bool) -> str:
    """Streamlit -> MCP server callback URL, signed so it proves who logged in."""
    req = read_request(request_token)
    now = int(time.time())
    ticket = jwt.encode(
        {"req": request_token, "ok": approved, "sub": str(user["id"]) if user else None,
         "jti": uuid.uuid4().hex, "iat": now, "exp": now + TICKET_TTL, "aud": _TICKET_AUD},
        _secret(), algorithm="HS256")
    return f"{req['cb']}?ticket={ticket}"


def read_ticket(ticket: str) -> tuple[dict, dict]:
    """Return (ticket claims, original request claims)."""
    try:
        t = jwt.decode(ticket, _secret(), algorithms=["HS256"], audience=_TICKET_AUD)
    except jwt.ExpiredSignatureError:
        raise AuthError("The login took too long. Start again from Claude.") from None
    except jwt.PyJWTError:
        raise AuthError("Invalid login ticket.") from None
    return t, read_request(t["req"])


# ---------------------------------------------------------------- clients (dynamic registration)
def save_client(client_id: str, info: dict) -> None:
    db.execute("INSERT INTO oauth_clients (client_id, info) VALUES (%s, %s) "
               "ON CONFLICT (client_id) DO UPDATE SET info=EXCLUDED.info", (client_id, json.dumps(info)))


def get_client(client_id: str) -> dict | None:
    row = db.fetch_one("SELECT info FROM oauth_clients WHERE client_id=%s", (client_id,))
    return row["info"] if row else None


# ---------------------------------------------------------------- authorization codes
def create_code(ticket_id: str, client_id: str, user_id: int, data: dict) -> str:
    code = secrets.token_urlsafe(32)  # 256 bits
    row = db.fetch_one(
        """INSERT INTO oauth_codes (code_hash, ticket_id, client_id, user_id, data, expires_at)
           VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (ticket_id) DO NOTHING RETURNING code_hash""",
        (_h(code), ticket_id, client_id, user_id, json.dumps(data), time.time() + CODE_TTL))
    if not row:
        raise AuthError("This login link was already used. Start again from Claude.")
    return code


def load_code(client_id: str, code: str) -> dict | None:
    row = db.fetch_one("SELECT user_id, data, expires_at FROM oauth_codes "
                       "WHERE code_hash=%s AND client_id=%s AND used_at IS NULL", (_h(code), client_id))
    if not row:
        return None
    return {**row["data"], "user_id": row["user_id"], "expires_at": row["expires_at"]}


def consume_code(code: str) -> bool:
    """Mark a code used. False if it was already used (replay)."""
    return db.fetch_one("UPDATE oauth_codes SET used_at=now() WHERE code_hash=%s AND used_at IS NULL "
                        "RETURNING code_hash", (_h(code),)) is not None


# ---------------------------------------------------------------- tokens
def issue_tokens(user_id: int, client_id: str, client_name: str, scopes: list[str],
                 resource: str | None) -> tuple[str, str]:
    """Access token = a normal `rk_` API key (so it shows up, and can be revoked, on the Account
    page). Refresh token = a separate random secret that can mint a new access token."""
    access = API_KEY_PREFIX + secrets.token_urlsafe(32)
    key_row = db.fetch_one(
        "INSERT INTO api_keys (user_id, key_hash, key_prefix, label) VALUES (%s, %s, %s, %s) RETURNING id",
        (user_id, _h(access), access[:10], f"OAuth: {client_name}"[:100]))
    refresh = "rr_" + secrets.token_urlsafe(32)
    db.execute("""INSERT INTO oauth_refresh_tokens (token_hash, client_id, user_id, api_key_id, scopes, resource)
                  VALUES (%s, %s, %s, %s, %s, %s)""",
               (_h(refresh), client_id, user_id, key_row["id"], " ".join(scopes), resource))
    return access, refresh


def load_refresh(client_id: str, token: str) -> dict | None:
    return db.fetch_one("SELECT user_id, scopes, resource FROM oauth_refresh_tokens "
                        "WHERE token_hash=%s AND client_id=%s AND revoked_at IS NULL", (_h(token), client_id))


def revoke_refresh(token: str) -> bool:
    """Revoke a refresh token and the access token it minted. False if it was already revoked."""
    row = db.fetch_one("UPDATE oauth_refresh_tokens SET revoked_at=now() WHERE token_hash=%s AND revoked_at IS NULL "
                       "RETURNING api_key_id", (_h(token),))
    if row and row["api_key_id"]:
        db.execute("UPDATE api_keys SET revoked_at=now() WHERE id=%s AND revoked_at IS NULL", (row["api_key_id"],))
    return row is not None


def revoke_access(token: str) -> None:
    key = db.fetch_one("UPDATE api_keys SET revoked_at=now() WHERE key_hash=%s AND revoked_at IS NULL RETURNING id",
                       (_h(token),))
    if key:
        db.execute("UPDATE oauth_refresh_tokens SET revoked_at=now() WHERE api_key_id=%s AND revoked_at IS NULL",
                   (key["id"],))
