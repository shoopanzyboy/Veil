"""PUBLIC_DEMO session vault: an encrypted, signed, expiring token held by the browser."""

import base64

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from veil import abuse, session_token, sessions
from veil.app import app


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    monkeypatch.setenv("VEIL_SESSION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("VEIL_AUDIT_PATH", str(tmp_path / "audit.jsonl"))
    monkeypatch.setattr(abuse, "LIMITER", abuse.RateLimiter(limit=1000))
    clock = Clock()
    monkeypatch.setattr(session_token, "clock", clock)
    return TestClient(app), clock


def start(c) -> str:
    r = c.post("/v1/session")
    assert r.status_code == 201
    return r.json()["session_token"]


def say(c, text, token=None):
    body = {"messages": [{"role": "user", "content": text}]}
    if token is not None:
        body["session_token"] = token
    return c.post("/v1/chat", json=body)


def test_tokens_stable_across_turns_with_no_server_state(env):
    c, _ = env
    t1 = say(c, "Customer jane@example.com called.", start(c)).json()
    t2 = say(c, "Reply to jane@example.com and cc tom@example.com", t1["session_token"]).json()
    assert "[EMAIL_1]" in t2["model_view"] and "[EMAIL_2]" in t2["model_view"]
    assert (t1["vault_size"], t2["vault_size"]) == (1, 2)
    t3 = say(c, "Repeat [EMAIL_1]", t2["session_token"]).json()
    assert "jane@example.com" in t3["reply"]
    assert len(sessions.STORE) == 0


def test_linked_names_survive_the_round_trip(env):
    c, _ = env
    t1 = say(c, "Please call Sarah Mitchell about the refund.", start(c)).json()
    t2 = say(c, "Please tell Sarah that it is done.", t1["session_token"]).json()
    assert "[NAME_1]" in t2["model_view"] and "[NAME_2]" not in t2["model_view"]


def test_token_does_not_reveal_values(env):
    c, _ = env
    token = say(c, "Customer jane@example.com called.", start(c)).json()["session_token"]
    assert "jane" not in token and b"jane" not in base64.urlsafe_b64decode(token)


def test_without_the_token_nothing_is_restored(env):
    """What "End session" relies on: once the browser drops the token, the values are unreachable."""
    c, _ = env
    say(c, "Customer jane@example.com called.", start(c))
    for token in (None, start(c)):  # no session, and a different session
        reply = say(c, "Repeat [EMAIL_1]", token).json()["reply"]
        assert "[EMAIL_1]" in reply and "jane" not in reply


@pytest.mark.parametrize("where", [0, 5, 20, 60, -40, -3])
def test_tampered_token_rejected(env, where):
    c, _ = env
    raw = bytearray(base64.urlsafe_b64decode(say(c, "jane@example.com", start(c)).json()["session_token"]))
    raw[where] ^= 1  # version, timestamp, IV, ciphertext, signature
    r = say(c, "Repeat [EMAIL_1]", base64.urlsafe_b64encode(bytes(raw)).decode())
    assert r.status_code == 401 and "jane" not in r.text


@pytest.mark.parametrize("token", ["", "nope", "é", "A" * 200, "x" * (session_token.MAX_TOKEN_CHARS + 1)])
def test_garbage_token_rejected(env, token):
    c, _ = env
    assert say(c, "hi", token).status_code == 401


def test_token_from_another_key_rejected(env, monkeypatch):
    c, _ = env
    token = start(c)
    monkeypatch.setenv("VEIL_SESSION_KEY", Fernet.generate_key().decode())
    assert say(c, "hi", token).status_code == 401


def test_idle_expiry(env):
    c, clock = env
    token = say(c, "jane@example.com", start(c)).json()["session_token"]
    clock.now += 1800
    assert say(c, "still here", token).status_code == 200
    clock.now += 1
    r = say(c, "Repeat [EMAIL_1]", token)
    assert r.status_code == 401 and "jane" not in r.text


def test_max_lifetime_even_when_active(env):
    c, clock = env
    token = start(c)
    for _ in range(8):
        clock.now += 1700
        r = say(c, "still here", token)
        assert r.status_code == 200
        token = r.json()["session_token"]
    assert r.json()["expires_in"] == 800  # capped by the 4h maximum, not the 30 min idle limit
    clock.now += 801
    assert say(c, "hi", token).status_code == 401


@pytest.mark.parametrize("key", [None, "", "short", "x" * 44])
def test_missing_or_bad_key_fails_closed(env, monkeypatch, key):
    c, _ = env
    token = start(c)
    monkeypatch.delenv("VEIL_SESSION_KEY")
    if key is not None:
        monkeypatch.setenv("VEIL_SESSION_KEY", key)
    assert c.post("/v1/session").status_code == 503
    assert say(c, "hi", token).status_code == 503
    assert say(c, "hi").status_code == 200  # single requests don't need a session


def test_entry_cap(env):
    c, _ = env
    many = " ".join(f"user{i}@example.com" for i in range(session_token.MAX_ENTRIES + 1))
    assert say(c, many, start(c)).status_code == 413


def test_modes_do_not_mix(env, monkeypatch):
    c, _ = env
    token = start(c)
    r = c.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}], "session_id": "0" * 32})
    assert r.status_code == 400
    monkeypatch.setenv("PUBLIC_DEMO", "0")
    monkeypatch.setenv("PROVIDER", "mock")
    assert say(c, "hi", token).status_code == 400
    assert "session_id" in c.post("/v1/session").json()  # in-memory sessions unchanged
