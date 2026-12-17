"""Degenerate inputs: field-free cells, line and sheet nulls, rounding."""

import numpy as np
import pytest
from conftest import random_solenoidal, run, sample

import nullfinder_proto as nf
from nullfinder_proto import core


def rotated_line_null(seed, dtype):
    """B = J x with J of rank 2: a null line along a random direction."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    J = Q @ np.diag([1.0, -1.0, 0.0]) @ Q.T
    g = [np.arange(8.0) - 3.5 + rng.uniform(-0.4, 0.4) for _ in range(3)]
    return run(
        *sample(
            lambda X, Y, Z: np.einsum("ij,j...->i...", J, np.stack([X, Y, Z])),
            *g,
            dtype=dtype,
        ),
        *g,
    )


@pytest.mark.filterwarnings("ignore:max_roots_per_cell")
def test_field_free_cells_are_skipped():
    # Subdividing one cell with B = 0 everywhere would take 8**certify_depth
    # boxes (hours at the default depth).
    x = np.arange(8.0)
    B = sample(lambda X, Y, Z: (X - 1.3, Y - 1.4, -2 * (Z - 1.6)), x, x, x)
    for b in B:
        b[4:, 4:, 4:] = 0.0
    for exclusion_depth in (0, 5):
        r = run(*B, x, x, x, exclusion_depth=exclusion_depth)
        assert r["n_cells_zero_field"] == 27
        assert not (r["cell"] >= 4).all(axis=1).any()
        # Away from the surface of the field-free region, where B = 0 too, the
        # only null is the analytic one.
        away = (r["pos"] < 4.0 - 1e-9).any(axis=1)
        assert away.sum() == 1
        np.testing.assert_allclose(r["pos"][away][0], [1.3, 1.4, 1.6])
        assert r["null_charge"][away][0] == -1


def test_sheet_null_stops_at_the_box_limit():
    # Only one independent component: would need about 4**certify_depth boxes.
    x = np.arange(4.0)
    z = np.arange(8.0) - 3.6
    r = run(*sample(lambda X, Y, Z: (np.tanh(Z), 0 * X, 0 * X), x, x, z), x, x, z)
    assert r["n_cells_uncertified"] == 9
    assert np.all(r["null_charge"] == 0)


def test_box_limit_is_not_reached_by_ordinary_cells():
    # White noise is the worst ordinary case; every cell must be verified.
    x = np.arange(32.0)
    B = np.random.default_rng(4).normal(size=(3, 32, 32, 32))
    r = run(*B, x, x, x)
    assert len(r["pos"]) > 5000
    assert r["n_cells_uncertified"] == 0
    assert not r["is_singular"].any()


def test_line_null_points_are_marked_singular():
    # The line passes through Newton starts, which are accepted as they are.
    x = np.array([-0.5, 0.5])
    r = run(*sample(lambda X, Y, Z: (X, -Y, 0 * Z), x, x, x), x, x, x)
    assert r["is_singular"].all()
    assert r["total_charge"] == 0
    rep = nf.topology_report(r, expected_charge=0, use="poincare", verbose=False)
    assert rep["n_singular"] == len(r["pos"])
    assert rep["n_cells_poincare_valid"] == 0
    assert rep["charge_ok"] is None


@pytest.mark.filterwarnings("ignore:max_roots_per_cell")
def test_line_null_of_float32_data_gives_no_regular_nulls():
    # Rounding turns the line into isolated roots with sign(det J) = +-1.
    results = [rotated_line_null(s, np.float32) for s in range(10)]
    assert sum(len(r["pos"]) for r in results) > 10
    for r in results:
        assert r["is_singular"].all()
        assert np.all(r["null_charge"] == 0)
        assert np.all(r["null_type"] == nf.NULL_TYPE_UNKNOWN)


def test_line_null_is_not_certified_absent():
    # In float64, det J ~ 1e-17: the Krawczyk test must be inconclusive.
    for seed in range(5):
        r = rotated_line_null(seed, np.float64)
        assert len(r["pos"]) > 0 or r["n_cells_uncertified"] > 0


@pytest.mark.parametrize("aspect", [1.0, 1e-4])
def test_singular_test_ignores_units_and_aspect_ratio(aspect):
    (B, x) = random_solenoidal(n=24, seed=5)
    ref = run(*B, x, x, x)
    r = run(*[1e-6 * b for b in B], 1e8 * x, 1e8 * x, 1e8 * aspect * x)
    assert not ref["is_singular"].any()
    assert not r["is_singular"].any()
    np.testing.assert_array_equal(r["null_charge"], ref["null_charge"])


def test_singular_measure_follows_singular_values():
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.normal(size=(200, 3, 3)))
    V, _ = np.linalg.qr(rng.normal(size=(200, 3, 3)))
    ratio = 10.0 ** rng.uniform(-9, -3, 200)
    s = np.stack([np.ones(200), rng.uniform(0.1, 1, 200), 0.1 * ratio], axis=1)
    J = np.einsum("nij,nj,nkj->nik", U, s, V)
    x = np.arange(2.0)
    flag = core._is_singular(J, np.zeros((200, 3), dtype=np.int64), x, x, x, 1e-6)
    assert np.all(flag[0.1 * ratio < 1e-6])
    assert not np.any(flag[0.1 * ratio > 3.1e-6])
