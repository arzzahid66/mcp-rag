"""Authentication backed by Neon.

Three kinds of secrets, three different treatments:
1. Passwords      -> argon2 hash (slow on purpose, salted). We can never read them back.
2. MCP API keys   -> random token shown ONCE; we store only its sha256 hash.
                     (A fast hash is fine here: the token has ~256 bits of randomness.)
3. Pinecone keys  -> we must use them later, so they are ENCRYPTED (Fernet), not hashed.

Login sessions for Streamlit are short-lived signed JWTs.
"""
from __future__ import annotations

import base64
import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken

from . import db
from .config import get_settings

_ph = PasswordHasher()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
API_KEY_PREFIX = "rk_"


class AuthError(Exception):
    """Raised for any login / key problem. The message is safe to show to users."""


# ---------------------------------------------------------------- users
def signup(email: str, password: str) -> dict:
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address.")
    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters.")
    row = db.fetch_one(
        "INSERT INTO users (email, password_hash) VALUES (%s, %s) ON CONFLICT (email) DO NOTHING RETURNING id, email",
        (email, _ph.hash(password)),
    )
    if not row:
        raise AuthError("An account with this email already exists.")
    return row


def login(email: str, password: str) -> dict:
    row = db.fetch_one("SELECT id, email, password_hash FROM users WHERE email=%s", (email.strip().lower(),))
    # Same error for "no such user" and "wrong password": don't reveal which emails exist.
    if not row:
        _ph.hash(password)  # spend similar time either way (timing side-channel)
        raise AuthError("Wrong email or password.")
    try:
        _ph.verify(row["password_hash"], password)
    except (VerifyMismatchError, InvalidHashError):
        raise AuthError("Wrong email or password.") from None
    if _ph.check_needs_rehash(row["password_hash"]):
        db.execute("UPDATE users SET password_hash=%s WHERE id=%s", (_ph.hash(password), row["id"]))
    return {"id": row["id"], "email": row["email"]}


def get_user(user_id: int) -> dict | None:
    return db.fetch_one("SELECT id, email, created_at FROM users WHERE id=%s", (user_id,))


# ---------------------------------------------------------------- sessions (Streamlit)
def issue_session_token(user: dict) -> str:
    s = get_settings()
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user["id"]), "email": user["email"], "iat": now, "exp": now + timedelta(hours=s.session_hours)}
    return jwt.encode(payload, s.app_secret_key, algorithm="HS256")


def verify_session_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, get_settings().app_secret_key, algorithms=["HS256"])
    except jwt.PyJWTError as e:
        raise AuthError("Session expired, please log in again.") from e
    return {"id": int(payload["sub"]), "email": payload["email"]}


# ---------------------------------------------------------------- API keys (MCP)
def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(user_id: int, label: str = "") -> str:
    """Return the plain key. It is shown once and never stored."""
    key = API_KEY_PREFIX + secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO api_keys (user_id, key_hash, key_prefix, label) VALUES (%s, %s, %s, %s)",
        (user_id, _hash_key(key), key[:10], label.strip()),
    )
    return key


def list_api_keys(user_id: int) -> list[dict]:
    return db.fetch_all(
        """SELECT id, key_prefix, label, created_at, last_used_at, revoked_at
           FROM api_keys WHERE user_id=%s ORDER BY created_at DESC""",
        (user_id,),
    )


def revoke_api_key(user_id: int, key_id: int) -> None:
    db.execute("UPDATE api_keys SET revoked_at=now() WHERE id=%s AND user_id=%s AND revoked_at IS NULL", (key_id, user_id))


def verify_api_key(key: str) -> dict:
    """Return the user for a valid, non-revoked key, else raise AuthError."""
    if not key or not key.startswith(API_KEY_PREFIX):
        raise AuthError("Invalid API key.")
    row = db.fetch_one(
        """UPDATE api_keys SET last_used_at=now()
           WHERE key_hash=%s AND revoked_at IS NULL
           RETURNING user_id""",
        (_hash_key(key),),
    )
    if not row:
        raise AuthError("Invalid or revoked API key.")
    return db.fetch_one("SELECT id, email FROM users WHERE id=%s", (row["user_id"],))


# ---------------------------------------------------------------- Pinecone key (encrypted)
def _fernet() -> Fernet:
    # Derive a Fernet key from APP_SECRET_KEY so there is one less secret to manage.
    digest = hashlib.sha256(("pinecone-key:" + get_settings().app_secret_key).encode()).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def save_pinecone_key(user_id: int, key: str) -> None:
    key = key.strip()
    if not key:
        raise AuthError("Pinecone key is empty.")
    db.execute("UPDATE users SET pinecone_key_enc=%s WHERE id=%s", (_fernet().encrypt(key.encode()).decode(), user_id))


def get_pinecone_key(user_id: int) -> str | None:
    """The user's own key, else the server fallback from .env, else None."""
    row = db.fetch_one("SELECT pinecone_key_enc FROM users WHERE id=%s", (user_id,))
    if row and row["pinecone_key_enc"]:
        try:
            return _fernet().decrypt(row["pinecone_key_enc"].encode()).decode()
        except InvalidToken:
            pass  # APP_SECRET_KEY changed; user must save the key again
    return get_settings().pinecone_api_key or None


def set_pinecone_index(user_id: int, index_name: str | None) -> None:
    """None / empty = choose automatically."""
    db.execute("UPDATE users SET pinecone_index=%s WHERE id=%s", (index_name or None, user_id))


def get_pinecone_index(user_id: int) -> str | None:
    row = db.fetch_one("SELECT pinecone_index FROM users WHERE id=%s", (user_id,))
    return row["pinecone_index"] if row else None


def has_own_pinecone_key(user_id: int) -> bool:
    row = db.fetch_one("SELECT pinecone_key_enc IS NOT NULL AS has FROM users WHERE id=%s", (user_id,))
    return bool(row and row["has"])
