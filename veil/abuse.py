"""Abuse limits and browser hardening for PUBLIC_DEMO. A pass-through when the mode is off.

Pure ASGI middleware, so oversized bodies are refused while they arrive, before any parsing.
Nothing here logs: request bodies, tokens and IP addresses stay out of the logs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from urllib.parse import urlsplit

from veil import public_demo

MAX_INPUT_CHARS = 20_000  # messages + documents together
MAX_ITEMS = 40  # messages + documents: each one costs a detector pass
MAX_BODY_BYTES = 400_000  # 20k characters fully escaped as JSON, plus a session token
RATE_LIMIT, RATE_WINDOW_S = 30, 60.0  # requests per IP per minute


class RateLimiter:
    """Sliding window per key, in memory. On serverless each instance counts separately."""

    def __init__(
        self, limit: int = RATE_LIMIT, window_s: float = RATE_WINDOW_S, max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit, self.window_s, self.max_keys, self.clock = limit, window_s, max_keys, clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int:
        """0 if the request may pass (and is counted), else seconds to wait."""
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            self._hits.move_to_end(key)
            while len(self._hits) > self.max_keys:  # bounded memory: forget the least recently seen
                self._hits.popitem(last=False)
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(self.window_s - (now - hits[0])) + 1)
            hits.append(now)
            return 0


LIMITER = RateLimiter()


def client_ip(scope: dict, headers: dict[str, str]) -> str:
    """Forwarding headers are trusted only on Vercel, which overwrites whatever the client sent."""
    if os.getenv("VERCEL"):
        ip = headers.get("x-vercel-forwarded-for") or headers.get("x-forwarded-for", "")
        if ip:
            return ip.split(",")[0].strip()
    return (scope.get("client") or ("unknown",))[0]


def cross_origin(headers: dict[str, str]) -> bool:
    """True for a browser request from another site. The API is same-origin only; no CORS headers are ever sent."""
    origin = headers.get("origin")
    if origin is not None:
        return urlsplit(origin).netloc.lower() != headers.get("host", "").lower()  # also catches "null"
    return headers.get("sec-fetch-site") == "cross-site"


def security_headers(page_html: str) -> dict[str, str]:
    """Strict headers. Inline scripts are allowed by hash, so an injected script can't run."""
    hashes = " ".join(
        "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'"
        for s in re.findall(r"<script>(.*?)</script>", page_html, re.DOTALL)
    )
    return {
        "content-security-policy": (
            f"default-src 'none'; script-src {hashes}; style-src 'unsafe-inline'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        ),
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
        "permissions-policy": "camera=(), microphone=(), geolocation=()",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "same-origin",
        "strict-transport-security": "max-age=31536000",
    }


class PublicDemoGuard:
    def __init__(self, app, page_html: str) -> None:
        self.app = app
        self.extra = [(k.encode(), v.encode()) for k, v in security_headers(page_html).items()]

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not public_demo.enabled():
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        api = scope["path"].startswith("/v1/")

        async def send_hardened(message) -> None:
            if message["type"] == "http.response.start":
                extra = self.extra + ([(b"cache-control", b"no-store")] if api else [])
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        async def refuse(status: int, detail: str, *more: tuple[bytes, bytes]) -> None:
            await send_hardened({"type": "http.response.start", "status": status,
                                 "headers": [(b"content-type", b"application/json"), *more]})
            await send_hardened({"type": "http.response.body", "body": json.dumps({"detail": detail}).encode()})

        if not api:
            await self.app(scope, receive, send_hardened)
            return
        if cross_origin(headers):
            await refuse(403, "Cross-origin requests are not allowed")
            return
        if wait := LIMITER.retry_after(client_ip(scope, headers)):
            await refuse(429, f"Too many requests. Please wait {wait} seconds.", (b"retry-after", str(wait).encode()))
            return

        # Read the body here with a hard cap (content-length can be absent or wrong), then replay it.
        too_big = "Request is too large for the public demo"
        length = headers.get("content-length", "0")
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            await refuse(413, too_big)
            return
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > MAX_BODY_BYTES:
                await refuse(413, too_big)
                return
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send_hardened)


def input_problem(texts: list[str]) -> str | None:
    """Why this input is refused in PUBLIC_DEMO, or None."""
    if not public_demo.enabled():
        return None
    if len(texts) > MAX_ITEMS:
        return f"Too many messages or documents (max {MAX_ITEMS} in the public demo)"
    if sum(map(len, texts)) > MAX_INPUT_CHARS:
        return f"Input is too long (max {MAX_INPUT_CHARS:,} characters in the public demo)"
    return None
