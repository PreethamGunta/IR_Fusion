import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ebudget import paths  # noqa: E402


@pytest.fixture
def dv_available():
    return (paths.dv_root() / "ir" / "images" / "val").is_dir()


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
