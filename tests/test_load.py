"""Tests for quadrant.catalog.load (Phase 0, D3).

No real HYG download is needed: we write small synthetic CSVs into a temp dir
(pytest's built-in `tmp_path` fixture), so the tests are fast and deterministic.
A final test runs against the real catalog *if* it has been downloaded, and is
skipped otherwise.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quadrant.catalog.load import load_hyg

# logical-name -> header map, matching quadrant.toml's [catalog.columns].
DEFAULT_COLUMNS = {
    "ra": "ra",
    "dec": "dec",
    "mag": "mag",
    "proper": "proper",
    "hd": "hd",
    "hr": "hr",
}

# 5 rows: a named star, an HD-only star, an HR-only star, a too-faint star, and
# a star with a missing magnitude. The last two must be filtered out.
SAMPLE_ROWS = """ra,dec,mag,proper,hd,hr
6.75,-16.7,-1.46,Sirius,48915,2491
0.0,0.0,2.0,,12345,
12.0,45.0,3.0,,,9999
3.0,10.0,8.0,FaintStar,1,1
4.0,20.0,,NoMag,2,2
"""


@pytest.fixture
def hyg_csv(tmp_path):
    path = tmp_path / "hyg_sample.csv"
    path.write_text(SAMPLE_ROWS, encoding="utf-8")
    return path


def test_filters_faint_and_missing_mag(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    assert len(cat.mag) == 3  # faint (mag 8) and missing-mag rows dropped


def test_parallel_arrays_same_length(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    n = len(cat.mag)
    assert len(cat.ra_rad) == n
    assert len(cat.dec_rad) == n
    assert cat.unit_vectors.shape == (n, 3)
    assert len(cat.names) == n


def test_value_ranges(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    assert np.all(cat.mag <= 6.5)
    assert np.all((cat.ra_rad >= 0) & (cat.ra_rad < 2 * np.pi))
    assert np.all(np.abs(cat.dec_rad) <= np.pi / 2)


def test_unit_vectors_normalized(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    norms = np.linalg.norm(cat.unit_vectors, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-12)


def test_name_fallback_chain(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    assert cat.names == ["Sirius", "HD 12345", "HR 9999"]


def test_sirius_spot_check(hyg_csv):
    cat = load_hyg(hyg_csv, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    i = cat.names.index("Sirius")
    assert np.isclose(np.degrees(cat.ra_rad[i]), 101.25)  # 6.75 h * 15 = 101.25 deg
    assert np.isclose(cat.mag[i], -1.46)


def test_honors_column_remap(tmp_path):
    """The same data with renamed headers loads via a matching columns map —
    proving header variation is a config edit, not a code edit."""
    renamed = "RA_h,DE_deg,Vmag,name,hd_id,hr_id\n6.75,-16.7,-1.46,Sirius,48915,2491\n"
    path = tmp_path / "renamed.csv"
    path.write_text(renamed, encoding="utf-8")
    columns = {
        "ra": "RA_h",
        "dec": "DE_deg",
        "mag": "Vmag",
        "proper": "name",
        "hd": "hd_id",
        "hr": "hr_id",
    }
    cat = load_hyg(path, mag_limit=6.5, columns=columns)
    assert len(cat.mag) == 1
    assert cat.names == ["Sirius"]


# --- oracle test against the real catalog (skipped if not downloaded) --------
REAL_HYG = Path(__file__).resolve().parent.parent / "data" / "hygdata_v41.csv"


@pytest.mark.skipif(not REAL_HYG.exists(), reason="HYG catalog not downloaded")
def test_real_catalog_matches_precomputed_radians():
    cat = load_hyg(REAL_HYG, mag_limit=6.5, columns=DEFAULT_COLUMNS)
    assert len(cat.mag) > 1000  # naked-eye set is a few thousand stars

    df = pd.read_csv(REAL_HYG)
    df = df[df["mag"] <= 6.5]
    df = df[df["proper"] != "Sol"]  # loader drops the Sun; mirror that here
    if "rarad" in df.columns and "decrad" in df.columns:
        # Dec matches HYG's precomputed decrad essentially exactly.
        assert np.allclose(cat.dec_rad, df["decrad"].to_numpy(), atol=1e-6)
        # RA only matches to the precision of HYG's *rounded* `ra` (hours) column:
        # rarad is full precision, so converting the rounded display column lands
        # within ~1.5 arcmin (≈4e-4 rad), not 1e-6. A catalog quirk, not a bug.
        assert np.allclose(cat.ra_rad, df["rarad"].to_numpy(), atol=1e-3)
