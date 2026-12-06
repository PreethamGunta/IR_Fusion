import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from elabels import upstream  # noqa: E402


def test_check_passes_on_pinned_tree():
    upstream.check_pins(strict=True)


def test_check_exits_4_on_change(monkeypatch):
    monkeypatch.setattr(upstream, "current",
                        lambda: {"views.py": "0" * 64})
    try:
        upstream.check_pins(strict=True)
    except SystemExit as e:
        assert e.code == 4
        return
    raise AssertionError("expected SystemExit(4)")


def test_pin_file_records_all_eight_files():
    import json
    pin = json.loads((EXP / "UPSTREAM_PIN.json").read_text())
    assert set(pin["files"]) == set(upstream.PIN_NAMES)
