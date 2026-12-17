"""The app's access token: one shared secret, sent by the phone with every request.

Resolution order: ``$RCFC_APP_TOKEN``, then ``[app] token`` in the config, then a token
stored in ``<data_dir>/app/token.txt``, which is created (random, 128 bits) on the first
run. Keeping it in a file means the phone's saved login survives server restarts; delete
the file to revoke every phone.

The token protects the API on the home LAN against other devices on the same Wi-Fi. It is
not a substitute for HTTPS: on plain HTTP anyone who can sniff the Wi-Fi traffic can read
it (docs/APP.md, "Security").
"""

from __future__ import annotations

import hmac
import os
import secrets
from pathlib import Path

TOKEN_ENV_VAR = "RCFC_APP_TOKEN"
MIN_TOKEN_LENGTH = 12


def token_file(data_dir: Path) -> Path:
    return data_dir / "app" / "token.txt"


def resolve_token(configured: str | None, data_dir: Path) -> tuple[str, str]:
    """Return ``(token, where it came from)``; create and store one if none exists."""
    env = os.environ.get(TOKEN_ENV_VAR)
    if env:
        return _checked(env, f"${TOKEN_ENV_VAR}"), f"${TOKEN_ENV_VAR}"
    if configured:
        return _checked(configured, "[app] token"), "config"
    path = token_file(data_dir)
    if path.is_file():
        return _checked(path.read_text(encoding="utf-8").strip(), str(path)), str(path)
    token = secrets.token_urlsafe(16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token + "\n", encoding="utf-8")
    return token, f"{path} (new)"


def _checked(token: str, where: str) -> str:
    token = token.strip()
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f"app token from {where} is too short (min {MIN_TOKEN_LENGTH} chars)")
    return token


def token_matches(expected: str, given: str | None) -> bool:
    """Constant-time comparison (no timing hints about the token)."""
    if not given:
        return False
    return hmac.compare_digest(expected.encode(), given.encode())
