"""PUBLIC_DEMO abuse limits: input size, rate limit, same-origin only, security headers, quiet logs."""

import base64
import hashlib
import logging
import re

import pytest
from fastapi.testclient import TestClient
from veil import abuse, providers
from veil.app import STATIC, app
from veil.detectors import MAX_RUN, _ner_chunks, detect_names


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def limiter(monkeypatch):
    lim = abuse.RateLimiter(clock=Clock())
    monkeypatch.setattr(abuse, "LIMITER", lim)
    return lim


@pytest.fixture
def c(tmp_path, monkeypatch, limiter):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("VEIL_AUDIT_PATH", str(tmp_path / "audit.jsonl"))
    return TestClient(app)


def body(text="hi", docs=()):
    return {"messages": [{"role": "user", "content": text}], "documents": list(docs)}


# --- size ---------------------------------------------------------------------


def test_input_limit_counts_messages_and_documents(c):
    half = "a " * 5000
    assert c.post("/v1/chat", json=body(half, [half])).status_code == 200  # exactly 20,000
    r = c.post("/v1/chat", json=body(half + "a", [half]))
    assert r.status_code == 413 and "20,000" in r.json()["detail"]


def test_too_many_items(c):
    assert c.post("/v1/chat", json=body("hi", [""] * abuse.MAX_ITEMS)).status_code == 413


def test_huge_body_refused_before_parsing(c):
    r = c.post("/v1/chat", content=b"x" * (abuse.MAX_BODY_BYTES + 1))
    assert r.status_code == 413  # not 422: never reached the JSON parser


def test_huge_body_without_content_length_refused(c):
    r = c.post("/v1/chat", content=(b"x" * 100_000 for _ in range(5)))
    assert "content-length" not in r.request.headers
    assert r.status_code == 413


def test_maximum_input_in_the_widest_encoding_fits_the_body_cap(c):
    r = c.post("/v1/chat", json=body("\U0001f600" * abuse.MAX_INPUT_CHARS))
    assert r.status_code == 200


# --- rate limit ---------------------------------------------------------------


def test_rate_limit_and_recovery(c, limiter):
    for _ in range(abuse.RATE_LIMIT):
        assert c.get("/v1/info").status_code == 200
    r = c.get("/v1/info")
    assert r.status_code == 429 and 1 <= int(r.headers["retry-after"]) <= 61
    assert c.get("/").status_code == 200  # the page itself still loads
    limiter.clock.now += abuse.RATE_WINDOW_S
    assert c.get("/v1/info").status_code == 200


def test_rate_limit_is_per_ip_on_vercel(c, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    for _ in range(abuse.RATE_LIMIT):
        c.get("/v1/info", headers={"x-vercel-forwarded-for": "203.0.113.1"})
    assert c.get("/v1/info", headers={"x-vercel-forwarded-for": "203.0.113.1"}).status_code == 429
    assert c.get("/v1/info", headers={"x-vercel-forwarded-for": "203.0.113.2"}).status_code == 200


def test_forwarding_headers_ignored_outside_vercel(c):
    """Elsewhere a client could rotate this header to dodge the limit."""
    codes = [c.get("/v1/info", headers={"x-forwarded-for": f"203.0.113.{i}"}).status_code for i in range(31)]
    assert codes[-1] == 429


def test_limiter_memory_is_bounded():
    lim = abuse.RateLimiter(max_keys=5)
    for i in range(50):
        lim.retry_after(str(i))
    assert len(lim._hits) == 5


# --- origins and headers --------------------------------------------------------


@pytest.mark.parametrize(
    "headers", [{"origin": "https://evil.example"}, {"origin": "null"}, {"sec-fetch-site": "cross-site"}]
)
def test_cross_origin_refused_without_cors_headers(c, headers):
    r = c.post("/v1/chat", json=body(), headers=headers)
    assert r.status_code == 403
    assert not [h for h in r.headers if h.startswith("access-control-")]


def test_preflight_refused(c):
    r = c.options("/v1/chat", headers={"origin": "https://evil.example", "access-control-request-method": "POST"})
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers


def test_same_origin_allowed(c):
    assert c.post("/v1/chat", json=body(), headers={"origin": "http://testserver"}).status_code == 200


def test_security_headers_on_every_response(c):
    for r in (c.get("/"), c.get("/v1/info"), c.get("/nope"), c.post("/v1/chat", content=b"{")):
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert "default-src 'none'" in r.headers["content-security-policy"]
    assert c.get("/v1/info").headers["cache-control"] == "no-store"


def test_csp_allows_exactly_the_page_scripts(c):
    page = c.get("/")
    csp = page.headers["content-security-policy"]
    script_src = re.search(r"script-src ([^;]*)", csp).group(1)
    scripts = re.findall(r"<script>(.*?)</script>", page.text, re.DOTALL)
    want = {"'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" for s in scripts}
    assert len(scripts) == 2 and set(script_src.split()) == want


# --- logs ---------------------------------------------------------------------


def test_request_bodies_never_logged(c, caplog, capfd, monkeypatch):
    caplog.set_level(logging.DEBUG)
    secret = "jane.canary@example.com"
    c.post("/v1/chat", json=body(secret, [secret]))
    c.post("/v1/chat", content=f'{{"broken": "{secret}"'.encode())
    c.post("/v1/chat", json=body(secret + "a" * 20_000))

    def boom(messages, documents):
        raise RuntimeError(secret)

    monkeypatch.setitem(providers.PROVIDERS, "mock", boom)
    assert c.post("/v1/chat", json=body(secret)).status_code == 502
    out, err = capfd.readouterr()
    assert secret not in caplog.text + out + err


def test_limits_off_outside_public_demo(c, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "0")
    monkeypatch.setenv("PROVIDER", "mock")
    r = c.post("/v1/chat", json=body("a " * 11_000), headers={"origin": "https://other.example"})
    assert r.status_code == 200 and "content-security-policy" not in r.headers
    assert (STATIC / "index.html").exists()


# --- CPU cost: spaCy is quadratic on long unbroken runs ----------------------------


@pytest.mark.parametrize("text", ["\U0001f600" * 20_000, "<" * 20_000, "a" * 20_000, "x " + "é," * 9_000 + " y"])
def test_long_unbroken_runs_are_split_without_losing_text(text):
    chunks = _ner_chunks(text)
    assert "".join(t for _, t in chunks) == text
    assert all(text.startswith(t, i) for i, t in chunks)
    assert max(len(run) for _, t in chunks for run in t.split()) <= MAX_RUN


def test_ordinary_text_is_not_split():
    text = "Sarah Mitchell called about https://example.com/orders/1234. " * 100
    assert _ner_chunks(text) == [(0, text)]


def test_names_after_a_long_run_keep_their_position():
    text = "=" * 1000 + " Please call Sarah Mitchell about the refund."
    assert "Sarah Mitchell" in [text[d.start : d.end] for d in detect_names(text)]
