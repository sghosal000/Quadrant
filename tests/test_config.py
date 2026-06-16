"""Tests for quadrant.config.load_config.
"""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from quadrant.config import Config, load_config


REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CONFIG = REPO_ROOT / "quadrant.toml"


def test_loads_repo_config_values():
    """The shipped quadrant.toml parses into the expected defaults."""
    cfg = load_config(REAL_CONFIG)
    assert isinstance(cfg, Config)
    assert cfg.catalog.mag_limit == 6.5
    assert cfg.seed == 0
    # The column map must at least cover the fields the loader relies on.
    for key in ("ra", "dec", "mag"):
        assert key in cfg.catalog.columns


def test_path_is_coerced_to_path():
    """catalog.path comes back as a Path object, not a raw string (D1, step 3)."""
    cfg = load_config(REAL_CONFIG)
    assert isinstance(cfg.catalog.path, Path)


def test_missing_file_raises():
    """A nonexistent path must fail loudly, not return silent defaults."""
    with pytest.raises(FileNotFoundError):
        load_config(REPO_ROOT / "definitely_not_here.toml")


def test_config_is_immutable():
    """frozen=True means you cannot reassign a field after construction."""
    cfg = load_config(REAL_CONFIG)
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 99


def test_missing_required_table_fails_loudly(tmp_path):
    """A config missing the [catalog] table raises instead of guessing.

    `tmp_path` is a built-in pytest fixture: an empty temp directory unique to
    this test. Ask for it by adding it as a parameter and pytest supplies it.
    """
    broken = tmp_path / "broken.toml"
    broken.write_text("[run]\nseed = 0\n")  # valid TOML, but no [catalog] table
    with pytest.raises((ValueError, KeyError)):
        load_config(broken)
