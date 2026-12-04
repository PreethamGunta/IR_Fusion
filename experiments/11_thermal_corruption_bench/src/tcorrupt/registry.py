"""Registry: the frozen identity of the ThermalChain benchmark.

Nothing in this module depends on torch/ultralytics; node 2 can import it from a
CPU-only process.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parent
EXP = PKG.parents[1]
PARAMS_PATH = EXP / "params" / "dvtc_v1.yaml"

_RAW = PARAMS_PATH.read_bytes()
PARAMS = yaml.safe_load(_RAW)
PARAMS_SHA = hashlib.sha256(_RAW).hexdigest()
PARAMS_BASE = int(PARAMS["base_seed"])

API_VERSION = "1.0"

FAMILIES: tuple[str, ...] = (
    "S1_lowcontrast", "S2_crossover", "A1_fog", "G1_altitude",
    "O1_defocus", "O2_inertia", "O3_biasfield",
    "D1_netd", "D2_stripes", "D3_pixelfpn", "D4_defects",
    "P1_agc", "P2_hotsource", "T1_jpeg", "T2_h264",
)

STAGES: dict[str, str] = {f: str(PARAMS["families"][f]["stage"]) for f in FAMILIES}

SEEN = ("S1_lowcontrast", "O1_defocus", "O3_biasfield", "D1_netd",
        "D2_stripes", "P1_agc", "T1_jpeg")
HELDOUT = ("S2_crossover", "A1_fog", "G1_altitude", "O2_inertia",
           "D3_pixelfpn", "D4_defects", "P2_hotsource", "T2_h264")
BOX_AWARE = ("S2_crossover",)
SEVERITIES = (1, 2, 3, 4, 5)

#: sha256 of the canonical JSON of (FAMILIES, SEEN, HELDOUT). Changing the
#: membership or the order changes the benchmark identity.
SPLIT_SHA = hashlib.sha256(
    json.dumps([list(FAMILIES), list(SEEN), list(HELDOUT)],
               separators=(",", ":")).encode()
).hexdigest()


def seed_for(base: int, *parts) -> int:
    """Stable 32-bit seed: (base + crc32("p1|p2|...")) % 2**32."""
    payload = "|".join(map(str, parts)).encode()
    return (int(base) + zlib.crc32(payload)) % (2 ** 32)


def params_for(family: str, severity: int):
    """Return the raw parameter value(s) for one family/severity."""
    fam = PARAMS["families"][family]
    return fam["values"][int(severity)]
