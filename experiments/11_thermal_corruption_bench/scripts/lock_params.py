#!/usr/bin/env python3
"""Lock params + split into PREREG_benchmark_v1.md (requires explicit --approve)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve", action="store_true",
                    help="confirm the user approved the lock")
    ap.add_argument("--prereg", default=str(EXP / "prereg" / "PREREG_benchmark_v1.md"))
    ap.add_argument("--out", default=str(EXP / "params" / "LOCKED_v1.json"))
    args = ap.parse_args()
    if not args.approve:
        print("BLOCKED: params lock needs explicit user approval (--approve)")
        raise SystemExit(4)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"REFUSING to overwrite {out}")
    rec = {"version": 1, "params_sha": tc.PARAMS_SHA, "split_sha": tc.SPLIT_SHA,
           "api_version": tc.API_VERSION,
           "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
           "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.write_text(json.dumps(rec, indent=1))
    prereg = Path(args.prereg)
    text = prereg.read_text()
    if "## LOCK (binding)" not in text:
        text += f"""
## LOCK (binding)

Locked {rec['locked_utc']} at git `{rec['git_sha'][:12]}`.

```
PARAMS_SHA = {tc.PARAMS_SHA}
SPLIT_SHA  = {tc.SPLIT_SHA}
```

Any change after this point is v1.1 and reruns every corrupted evaluation.
"""
        prereg.write_text(text)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
