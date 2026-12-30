"""Veil gateway: redact -> model -> restore."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from veil import public_demo

if not public_demo.enabled():  # the public demo never reads a local .env
    load_dotenv()
public_demo.scrub_env()  # no-op unless PUBLIC_DEMO (which .env itself may have set)

from veil import abuse, output_guard, providers, session_token
from veil.detectors import detect
from veil.doc_guard import guard_documents
from veil.detectors import _nlp
from veil.fingerprint import fingerprints
from veil.sessions import STORE, SessionLimit, session_ref
from veil.vault import Vault, VaultFull


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _nlp()  # preload spaCy so the first request isn't slow
    yield


_docs = {"docs_url": None, "redoc_url": None, "openapi_url": None} if public_demo.enabled() else {}
app = FastAPI(title="Veil", lifespan=lifespan, **_docs)
STATIC = Path(__file__).parent / "static"
app.add_middleware(abuse.PublicDemoGuard, page_html=(STATIC / "index.html").read_text(encoding="utf-8"))
REPLY_TIMEOUT_S = float(os.getenv("VEIL_REPLY_TIMEOUT", "20"))
_REPLY_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="veil-reply")
TIMEOUT_MSG = "The model took too long to respond. Nothing was lost; please try again."
UNAVAILABLE_MSG = "The model is unavailable right now. Please try again in a moment."


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    documents: list[str] = []
    gateway: bool = True  # False only honoured with VEIL_DEMO=1 or PUBLIC_DEMO=1
    session_id: str | None = None  # optional: reuse a session vault (POST /v1/session)
    session_token: str | None = None  # PUBLIC_DEMO only: the encrypted vault, held by the browser


class Redaction(BaseModel):
    type: str
    count: int


class ChatResponse(BaseModel):
    reply: str
    redactions: list[Redaction]
    blocked: bool
    reasons: list[str]
    model_view: str = ""  # exactly what the model received
    provider: str = ""
    sensitive_sent: int = 0  # values our detectors recognise in what the model received
    guard_ms: int = 0  # time spent in Veil's guards (excludes the model call)
    session_id: str | None = None
    session_token: str | None = None  # PUBLIC_DEMO: replaces the token that was sent
    vault_size: int | None = None  # entries in the session vault
    expires_in: int | None = None  # seconds until the session expires


def audit(entry: dict) -> None:
    """Append types and counts only. Never raw values."""
    if public_demo.enabled():  # visitors share this server: keep no log at all; the page keeps its own
        return
    path = Path(os.getenv("VEIL_AUDIT_PATH", "logs/audit.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _render(messages: list[dict], documents: list[str]) -> str:
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    parts += [f"document[{i}]:\n{d}" for i, d in enumerate(documents)]
    return "\n\n".join(parts)


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    if public_demo.enabled():  # set by the server, so the page never depends on a second request to know
        page = page.replace("<body>", '<body class="public">', 1)
    return HTMLResponse(page)


def bypass_allowed() -> bool:
    """Gateway OFF is safe in PUBLIC_DEMO: the bypass path only ever talks to the mock."""
    return public_demo.enabled() or os.getenv("VEIL_DEMO") == "1"


@app.get("/v1/info")
def info() -> dict:
    return {
        "provider": providers.current(),
        "demo_bypass": bypass_allowed(),
        "public_demo": public_demo.enabled(),
    }


AUDIT_FIELDS = ("timestamp", "provider", "gateway", "sensitive_sent", "guard_ms", "redactions", "blocked", "reasons", "error")


@app.get("/v1/audit")
def recent_audit(limit: int = 10) -> list[dict]:
    """Demo only: last N audit entries (types, counts, reasons; the log never holds values)."""
    if public_demo.enabled():
        raise HTTPException(status_code=404, detail="The public demo keeps no server-side audit log")
    if os.getenv("VEIL_DEMO") != "1":
        raise HTTPException(status_code=403, detail="Audit view is only available with VEIL_DEMO=1")
    path = Path(os.getenv("VEIL_AUDIT_PATH", "logs/audit.jsonl"))
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-max(1, min(limit, 50)) :]
    entries = [json.loads(ln) for ln in lines if ln.strip()]
    return [{k: e[k] for k in AUDIT_FIELDS if k in e} for e in reversed(entries)]


UNKNOWN_SESSION = "Unknown or expired session"
BAD_TOKEN = "Invalid or expired session token. Start a new session."
VAULT_FULL = "Session vault is full; end the session and start a new one"
NO_SESSIONS = "Sessions are not configured on this server"


@app.post("/v1/session", status_code=201)
def create_session() -> dict:
    if public_demo.enabled():
        try:
            token, expires_in = session_token.seal(session_token.new())
        except session_token.NotConfigured:
            raise HTTPException(status_code=503, detail=NO_SESSIONS) from None
        return {"session_token": token, "expires_in": expires_in, "max_entries": session_token.MAX_ENTRIES}
    try:
        s = STORE.create()
    except SessionLimit:
        raise HTTPException(status_code=429, detail="Too many active sessions; try again later") from None
    return {
        "session_id": s.id,
        "expires_in": STORE.expires_in(s),
        "idle_timeout_s": int(STORE.idle_s),
        "max_lifetime_s": int(STORE.max_s),
        "max_entries": STORE.max_entries,
    }


@app.get("/v1/session/{session_id}")
def session_status(session_id: str) -> dict:
    s = STORE.get(session_id, touch=False)
    if s is None:
        raise HTTPException(status_code=404, detail=UNKNOWN_SESSION)
    return {"vault_size": s.vault.size, "expires_in": STORE.expires_in(s)}


@app.delete("/v1/session/{session_id}")
def end_session(session_id: str) -> dict:
    if not STORE.delete(session_id):
        raise HTTPException(status_code=404, detail=UNKNOWN_SESSION)
    return {"deleted": True}


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if not req.gateway and not bypass_allowed():
        raise HTTPException(status_code=403, detail="Gateway bypass is only allowed with VEIL_DEMO=1")
    if problem := abuse.input_problem([m.content for m in req.messages] + req.documents):
        raise HTTPException(status_code=413, detail=problem)
    if public_demo.enabled() and req.session_id is not None:
        raise HTTPException(status_code=400, detail="The public demo uses session_token, not session_id")
    if req.session_token is not None:
        return _token_chat(req)
    if req.session_id is None:
        return _chat(req, Vault(), {})
    sess = STORE.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=UNKNOWN_SESSION)
    with sess.lock:  # one turn at a time per session
        sess.vault.begin_request()
        try:
            resp = _chat(req, sess.vault, {"session": session_ref(sess.id)})
        except VaultFull:
            audit({"session": session_ref(sess.id), "gateway": req.gateway, "error": "VaultFull"})
            raise HTTPException(status_code=413, detail=VAULT_FULL) from None
    resp.session_id, resp.vault_size, resp.expires_in = sess.id, sess.vault.size, STORE.expires_in(sess)
    return resp


def _token_chat(req: ChatRequest) -> ChatResponse:
    """One turn on a browser-held vault: open the token, run the turn, return a fresh token."""
    if not public_demo.enabled():
        raise HTTPException(status_code=400, detail="session_token is only used in PUBLIC_DEMO; use session_id")
    try:
        sess = session_token.unseal(req.session_token)
        resp = _chat(req, sess.vault, {})
        resp.session_token, resp.expires_in = session_token.seal(sess)
    except session_token.NotConfigured:
        raise HTTPException(status_code=503, detail=NO_SESSIONS) from None
    except session_token.BadToken:
        raise HTTPException(status_code=401, detail=BAD_TOKEN) from None
    except VaultFull:
        raise HTTPException(status_code=413, detail=VAULT_FULL) from None
    resp.vault_size = sess.vault.size
    return resp


def _chat(req: ChatRequest, vault: Vault, extra: dict) -> ChatResponse:
    t0 = time.perf_counter()
    reasons: list[str] = []
    if req.gateway:
        guarded = guard_documents(req.documents, vault)
        documents, reasons = guarded.documents, guarded.reasons
        messages = [{"role": m.role, "content": vault.redact(m.content)} for m in req.messages]
        provider = providers.current()
        call = providers.complete
    else:
        documents = list(req.documents)
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        provider = "mock (simulated naive agent)"  # real models tend to ignore crude injections
        call = providers.mock

    model_view = _render(messages, documents)
    sensitive_sent = len(detect(model_view))
    guard_s = time.perf_counter() - t0
    base = {"provider": provider, "gateway": req.gateway, "sensitive_sent": sensitive_sent, **extra}
    if (fps := fingerprints(vault.request_values)) is not None:
        base["fingerprints"] = fps
    try:
        raw_reply = _REPLY_POOL.submit(call, messages, documents).result(timeout=REPLY_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001  never echo provider errors: they may contain request data
        timed_out = isinstance(exc, FuturesTimeout)
        audit({**base, "redactions": vault.summary(), "blocked": False, "reasons": reasons,
               "error": "timeout" if timed_out else type(exc).__name__})
        if timed_out:
            raise HTTPException(status_code=504, detail=TIMEOUT_MSG) from None
        raise HTTPException(status_code=502, detail=UNAVAILABLE_MSG) from None

    blocked = False
    reply = raw_reply
    t1 = time.perf_counter()
    if req.gateway:
        guard = output_guard.check(raw_reply, vault.values())
        if guard:
            blocked = True
            reasons += guard
            reply = "Blocked by Veil: the model reply failed the output guard."
        else:
            reply = vault.restore(raw_reply)

    guard_ms = round((guard_s + time.perf_counter() - t1) * 1000)
    audit({**base, "guard_ms": guard_ms, "redactions": vault.summary(), "blocked": blocked, "reasons": reasons})
    return ChatResponse(
        reply=reply,
        redactions=[Redaction(**r) for r in vault.summary()],
        blocked=blocked,
        reasons=reasons,
        model_view=model_view,
        provider=provider,
        sensitive_sent=sensitive_sent,
        guard_ms=guard_ms,
    )
