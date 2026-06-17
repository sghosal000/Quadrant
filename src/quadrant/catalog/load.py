from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quadrant.geometry.sphere import radec_to_unit_vector


@dataclass
class Catalog:
    ra_rad: np.ndarray
    dec_rad: np.ndarray
    mag: np.ndarray
    unit_vectors: np.ndarray
    names: list[str]


def _display_names(df: pd.DataFrame, columns: dict[str, str]) -> list[str]:
    """Best label per star: proper name -> "HD <id>" -> "HR <id>" -> ""."""
    proper = df[columns["proper"]].fillna("").astype(str).str.strip()
    hd = df[columns["hd"]]
    hr = df[columns["hr"]]
    names: list[str] = []
    for p, h, r in zip(proper, hd, hr, strict=True):
        if p:
            names.append(p)
        elif pd.notna(h):
            names.append(f"HD {int(h)}")
        elif pd.notna(r):
            names.append(f"HR {int(r)}")
        else:
            names.append("")
    return names


def load_hyg(csv_path: Path, mag_limit: float, columns: dict[str, str]) -> Catalog:
    """Read the CSV data into a Catalog.

    Args:
        csv_path (pathlib.Path):  path to the HYG CSV.
        mag_limit (float): keep rows with mag <= mag_limit (no default — caller passes it).
        columns (dict[str, str]):   logical-name -> CSV-header map; every header lookup goes through
                                    this, so a new HYG version is a config edit, not a code edit.
    Returns:
        Catalog with parallel arrays of length N (the filtered star count).
    """
    df = pd.read_csv(csv_path)
    df = df[df[columns["mag"]] <= mag_limit]
    # HYG includes the Sun ("Sol", mag -26.7) at ra=dec=0; it's not a target star
    # and would be a bogus point in the spatial index, so drop it.
    df = df[df[columns["proper"]] != "Sol"]

    ra_rad = np.deg2rad(df[columns["ra"]].multiply(15).to_numpy())
    dec_rad = np.deg2rad(df[columns["dec"]].to_numpy())
    mag = df[columns["mag"]].to_numpy()
    unit_vectors = radec_to_unit_vector(ra_rad, dec_rad)
    names = _display_names(df, columns)

    return Catalog(
        ra_rad=ra_rad,
        dec_rad=dec_rad,
        mag=mag,
        unit_vectors=unit_vectors,
        names=names,
    )
