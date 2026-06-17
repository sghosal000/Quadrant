"""Tests for quadrant.geometry.sphere (Phase 0, D2).

Two flavours of test here:
  - exact-value tables (parametrized): hand-computable cases from the doc.
  - property tests: invariants that must hold for *any* input (norm 1, round-trip,
    separation symmetry/range, chord monotonicity).

`@pytest.mark.parametrize` runs the same test body once per row in the list, so
each table entry becomes its own pass/fail line.
"""

import numpy as np
import pytest

from quadrant.geometry.sphere import (
    angular_separation,
    cone_radius_to_chord,
    radec_to_unit_vector,
    unit_vector_to_radec,
)

H = np.pi / 12  # one hour of RA in radians (24 h = 2π)


@pytest.mark.parametrize(
    "ra_hours, dec_deg, expected",
    [
        (0, 0, (1, 0, 0)),
        (6, 0, (0, 1, 0)),
        (12, 0, (-1, 0, 0)),
        (0, 90, (0, 0, 1)),
        (0, -90, (0, 0, -1)),
    ],
)
def test_radec_to_unit_vector_exact(ra_hours, dec_deg, expected):
    vec = radec_to_unit_vector(ra_hours * H, np.deg2rad(dec_deg))
    assert np.allclose(vec, expected, atol=1e-12)


@pytest.mark.parametrize(
    "a, b, expected_deg",
    [
        ((0, 0), (1, 0), 15),
        ((0, 0), (0, 45), 45),
        ((0, 0), (12, 0), 180),
        ((0, 90), (0, -90), 180),
    ],
)
def test_angular_separation_exact(a, b, expected_deg):
    va = radec_to_unit_vector(a[0] * H, np.deg2rad(a[1]))
    vb = radec_to_unit_vector(b[0] * H, np.deg2rad(b[1]))
    assert np.isclose(np.degrees(angular_separation(va, vb)), expected_deg)


def test_unit_vectors_have_norm_one():
    rng = np.random.default_rng(0)
    ra = rng.uniform(0, 2 * np.pi, 200)
    dec = rng.uniform(-np.pi / 2, np.pi / 2, 200)
    norms = np.linalg.norm(radec_to_unit_vector(ra, dec), axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-12)


def test_radec_roundtrip():
    rng = np.random.default_rng(1)
    ra = rng.uniform(0, 2 * np.pi, 200)
    # keep dec away from the exact poles: there RA is undefined (x = y = 0), so a
    # round-trip can't recover the original RA — that's geometry, not a bug.
    dec = rng.uniform(-1.5, 1.5, 200)
    ra2, dec2 = unit_vector_to_radec(radec_to_unit_vector(ra, dec))
    assert np.allclose(ra2, ra, atol=1e-9)
    assert np.allclose(dec2, dec, atol=1e-9)


def test_angular_separation_properties():
    rng = np.random.default_rng(2)
    ra = rng.uniform(0, 2 * np.pi, 100)
    dec = rng.uniform(-1.5, 1.5, 100)
    v = radec_to_unit_vector(ra, dec)
    a, b = v[:50], v[50:]
    sep = angular_separation(a, b)
    assert np.allclose(sep, angular_separation(b, a))          # symmetric
    assert np.all(sep >= 0) and np.all(sep <= np.pi)           # range [0, π]
    assert np.isclose(angular_separation(a[0], a[0]), 0.0)     # identical -> 0


def test_cone_radius_to_chord_monotonic():
    theta = np.linspace(0, np.pi, 100)
    chord = cone_radius_to_chord(theta)
    assert np.all(np.diff(chord) > 0)        # strictly increasing
    assert np.isclose(chord[0], 0.0)         # θ=0   -> chord 0
    assert np.isclose(chord[-1], 2.0)        # θ=π   -> chord 2 (antipode)
