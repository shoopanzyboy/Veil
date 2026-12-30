"""PUBLIC_DEMO=1: safe settings for an anonymous, zero-cost, internet-facing demo.

Everything that could cost money, reach another service or link visitors to each other is off:
mock model only, no AI judge, no cloud clients, no HMAC fingerprints, no server-side audit log.
"""

from __future__ import annotations

import os

# Credentials and model settings that must have no effect in the public demo.
_IGNORED_PREFIXES = ("GOOGLE_", "ANTHROPIC_", "GEMINI_", "CLAUDE_", "GCLOUD_", "CLOUDSDK_", "VEIL_CLASSIFIER_")
_IGNORED_NAMES = {"PROVIDER", "VEIL_LLM_GUARD", "VEIL_AUDIT_KEY"}


class OutboundCallBlocked(RuntimeError):
    """A real model client was requested while PUBLIC_DEMO is on."""


def enabled() -> bool:
    # Any value except an explicit "off" counts, so PUBLIC_DEMO=true can't silently leave the mode off.
    return os.getenv("PUBLIC_DEMO", "").strip().lower() not in ("", "0", "false", "no", "off")


def forbid_outbound() -> None:
    """Called first by everything that would build a client for, or call, a real model."""
    if enabled():
        raise OutboundCallBlocked("real model calls are disabled in PUBLIC_DEMO")


def scrub_env() -> None:
    """Drop ignored variables from this process, so no library can pick them up either."""
    if enabled():
        for name in list(os.environ):
            if name in _IGNORED_NAMES or name.startswith(_IGNORED_PREFIXES):
                del os.environ[name]
