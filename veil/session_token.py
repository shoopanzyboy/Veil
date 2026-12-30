"""Stateless session vaults for PUBLIC_DEMO (serverless: no shared memory between requests).

The vault travels as a Fernet token (AES-128-CBC + HMAC-SHA256, timestamped): the server encrypts it,
the browser holds it and sends it back each turn. The server stores nothing. The browser can't read or
change it, and it expires after 30 min idle or 4h in total, like the in-memory sessions.

Limit of statelessness: ending a session discards the browser's copy. The server can't revoke a copy
someone kept, so that copy keeps working until it expires.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken

from veil.sessions import STORE
from veil.vault import Vault, VaultFull

VERSION = 1
MAX_ENTRIES = 100
MAX_TOKEN_CHARS = 100_000
clock: Callable[[], float] = time.time


class NotConfigured(Exception):
    """VEIL_SESSION_KEY is missing or malformed. Never fall back to a generated or default key."""


class BadToken(Exception):
    """Tampered, expired, foreign or malformed token. Deliberately doesn't say which."""


@dataclass
class TokenSession:
    vault: Vault
    created: int


def _fernet() -> Fernet:
    try:
        return Fernet(os.environ["VEIL_SESSION_KEY"].strip())
    except (KeyError, ValueError):
        raise NotConfigured from None


def new() -> TokenSession:
    return TokenSession(Vault(max_entries=MAX_ENTRIES), int(clock()))


def seal(s: TokenSession) -> tuple[str, int]:
    """(token, seconds until it expires). Raises VaultFull if the token would be too large."""
    payload = {"v": VERSION, "created": s.created, "vault": s.vault.export()}
    now = int(clock())
    token = _fernet().encrypt_at_time(json.dumps(payload, ensure_ascii=False).encode(), now).decode()
    if len(token) > MAX_TOKEN_CHARS:
        raise VaultFull
    return token, max(0, int(min(STORE.idle_s, s.created + STORE.max_s - now)))


def unseal(token: str) -> TokenSession:
    fernet, now = _fernet(), int(clock())
    if len(token) > MAX_TOKEN_CHARS:
        raise BadToken
    try:
        payload = json.loads(fernet.decrypt_at_time(token.encode(), ttl=int(STORE.idle_s), current_time=now))
        if payload["v"] != VERSION or now - payload["created"] > STORE.max_s:
            raise BadToken
        return TokenSession(Vault.load(payload["vault"], max_entries=MAX_ENTRIES), payload["created"])
    except (InvalidToken, ValueError, KeyError, TypeError):
        raise BadToken from None
