import shutil
from pathlib import Path

import pytest

from ebudget import ledger


def test_assert_frozen_on_committed_ledger():
    ledger.assert_frozen()


def test_assert_frozen_detects_modification(tmp_path, monkeypatch):
    src = ledger.LEDGER
    dst = tmp_path / src.name
    shutil.copy(src, dst)
    shutil.copy(src.with_suffix(src.suffix + ".sha256"),
                dst.with_suffix(dst.suffix + ".sha256"))
    dst.write_text(dst.read_text() + "\n# tampered\n")
    monkeypatch.setattr(ledger, "LEDGER", dst)
    with pytest.raises(SystemExit):
        ledger.assert_frozen()
