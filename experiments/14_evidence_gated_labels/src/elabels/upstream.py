"""Upstream (experiment-12 ``dirkd``) pin.

Experiment 12 is frozen by policy.  ``UPSTREAM_PIN.json`` records the sha256 of
the ``dirkd`` sources at the commit experiment 14 was built on, so an accidental
edit turns into a loud ``BLOCKED`` instead of a silent behaviour change.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from . import EXP, EXP12
from . import __name__ as _pkg  # noqa: F401

DIRKD = EXP12 / "src" / "dirkd"
PIN_NAMES = (
    "views.py", "trainer.py", "sampler.py", "losses.py", "teachers.py",
    "tcorrupt_shim.py", "gfdata_shim.py", "arms.py",
)
PIN_FILE = EXP / "UPSTREAM_PIN.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current() -> dict[str, str]:
    return {name: sha256(DIRKD / name) for name in PIN_NAMES if (DIRKD / name).exists()}


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(EXP), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build_pin() -> dict:
    return {"commit": git_sha(), "files": current()}


def write_pin() -> Path:
    PIN_FILE.write_text(json.dumps(build_pin(), indent=1, sort_keys=True) + "\n")
    return PIN_FILE


def describe() -> dict:
    if not PIN_FILE.exists():
        return {"pinned": False}
    pin = json.loads(PIN_FILE.read_text())
    return {"pinned": True, "commit": pin.get("commit"),
            "files": pin.get("files", {})}


def check_pins(strict: bool = True) -> None:
    """Exit 4 if any pinned dirkd file changed."""
    if not PIN_FILE.exists():
        msg = f"BLOCKED: missing {PIN_FILE} (run pin_upstream.py --write)"
        if strict:
            print(msg)
            raise SystemExit(4)
        print(msg)
        return
    pin = json.loads(PIN_FILE.read_text())
    cur = current()
    changed = sorted(n for n in pin.get("files", {})
                     if cur.get(n) != pin["files"][n])
    if changed:
        msg = "BLOCKED: upstream dirkd changed: " + ", ".join(changed)
        if strict:
            print(msg)
            raise SystemExit(4)
        print(msg)
        return
    print("upstream pin ok (8 dirkd files)")
