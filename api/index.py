"""Vercel entrypoint. This deployment is always the public demo, even if the env var was forgotten."""

import os

os.environ["PUBLIC_DEMO"] = "1"  # before veil is imported: it reads this at start-up

from veil.app import app  # noqa: E402

__all__ = ["app"]
