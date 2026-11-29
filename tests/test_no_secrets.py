"""No credential may be committed: this repository is public.

A bot token committed to .env.example on 2026-05-17 stayed readable in the
history even after the line was cleared. Only rotating a leaked secret undoes it;
this test stops the next one before it is pushed.
"""
from __future__ import annotations

import io
import re
import subprocess
from pathlib import Path

import pytest
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "Telegram bot token": r"(?<![A-Za-z0-9])\d{8,11}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])",
    "Alpaca key id": r"\b(?:PK|AK)[A-Z0-9]{18}\b",
    "Supabase access token": r"\bsbp_[a-f0-9]{40}\b",
    "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{36}\b",
    "private key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "Discord webhook": r"discord(?:app)?\.com/api/webhooks/\d{10,}/[A-Za-z0-9_-]{40,}",
}


def find_secrets(text: str) -> list[str]:
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, text)]


def _tracked_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / name.decode("utf-8") for name in listed.split(b"\0") if name]


def test_no_tracked_file_holds_a_secret():
    found = []
    for path in _tracked_files():
        if not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        data = path.read_bytes()
        if b"\0" in data[:4096]:
            continue                       # binary
        found += [f"{path.relative_to(ROOT)}: {name}" for name in find_secrets(data.decode("utf-8", "replace"))]
    assert not found, "Remove these and rotate the secret: " + "; ".join(found)


def test_example_env_file_has_no_values_for_secrets():
    values = dotenv_values(stream=io.StringIO((ROOT / ".env.example").read_text(encoding="utf-8")))
    secret = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|WEBHOOK", re.I)
    placeholder = re.compile(r"^$|your|here|xxx|change|example|<|\.\.\.|replace|^(0|1|true|false)$", re.I)
    filled = [name for name, value in values.items() if secret.search(name) and not placeholder.search(value or "")]
    assert not filled, f"Leave these empty in .env.example: {filled}"


@pytest.mark.parametrize("kind,sample", [
    ("Telegram bot token", "TOKEN=" + "812345678" + ":" + "A" * 35),
    ("Alpaca key id", "key " + "PK" + "ABCDEFGH12345678XY"),
    ("Supabase access token", "sbp_" + "0123456789abcdef" * 2 + "01234567"),
])
def test_the_scanner_recognises_each_shape(kind, sample):
    assert find_secrets(sample) == [kind]
