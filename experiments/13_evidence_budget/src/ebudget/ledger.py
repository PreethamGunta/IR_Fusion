"""Forecast-ledger access and freeze verification."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from . import paths

LEDGER = paths.EXP / "prereg" / "FORECAST_LEDGER_v1.yaml"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ledger_sha() -> str:
    return sha256_file(LEDGER)


def _entries():
    import yaml

    d = yaml.safe_load(LEDGER.read_text())
    return d.get("entries", [])


def entry(eid: str):
    for e in _entries():
        if str(e.get("id")) == str(eid):
            return e
    return None


def assert_frozen() -> None:
    sha_file = LEDGER.with_suffix(LEDGER.suffix + ".sha256")
    if not sha_file.exists():
        print("BLOCKED: ledger hash missing")
        raise SystemExit(4)
    want = sha_file.read_text().split()[0].strip()
    got = ledger_sha()
    if want != got:
        print("BLOCKED: ledger changed since it was hashed")
        raise SystemExit(4)
    try:
        r = subprocess.run(["git", "-C", str(paths.REPO), "diff", "--quiet", "--",
                            str(LEDGER)], capture_output=True)
        if r.returncode not in (0,):
            print("BLOCKED: ledger has uncommitted changes")
            raise SystemExit(4)
    except FileNotFoundError:
        pass
