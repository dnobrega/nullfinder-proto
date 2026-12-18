"""Nearly coincident or weakly conditioned roots, and nulls on cell faces."""

import numpy as np
import pytest
from conftest import run, sample

import nullfinder_proto as nf

UNIT = [np.array([-0.5, 0.5])] * 3


def three_roots(k, d):
    """Solenoidal and exactly trilinear: nulls at x = y = 0, +-sqrt(d)/k.

    z = k x^2 and det J = 3 k^2 x^2 - d: charge -1 at the origin, +1 outside.
    """
    return lambda X, Y, Z: (Y - X, Z - k * X * Y + Y - X, X * (k * Z - d))


def test_distinct_roots_are_never_merged():
    # The outer roots have equal charge and are 0.0007 cells apart.
    r = run(*sample(three_roots(100.0, 0.025**2), *UNIT), *UNIT, certify_depth=20)
    np.testing.assert_allclose(np.sort(r["pos"][:, 0]), [-2.5e-4, 0, 2.5e-4], atol=1e-9)
    assert r["total_charge"] == 1
    assert r["is_verified"].all()
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_cells_poincare_disagree"] == 0


def test_repeated_convergence_to_a_weak_root_is_merged():
    # det J is small, so the starts end at points that differ by more than the
    # position tolerance of a regular root.
    g = [np.arange(4.0) - 1.3, np.arange(4.0) - 1.4, np.arange(4.0) - 1.6]
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        J = np.array([[1, 2, 3], [2, 1, -1], [3, 3, 2 + eps]])
        B = np.einsum("ij,j...->i...", J, np.stack(np.meshgrid(*g, indexing="ij")))
        assert len(run(*B, *g)["pos"]) == 1


def test_flag_does_not_change_the_charge():
    g = [np.array([-q, 1.0 - q]) for q in (0.27, 0.45, 0.53)]
    r = run(*sample(three_roots(1.0, 3e-6), *g), *g, certify_depth=24)
    assert sorted(r["null_charge"]) == [-1, 1, 1]
    assert r["is_singular"].sum() == 1
    rep = nf.topology_report(r, expected_charge=1, verbose=False)
    assert rep["charge_ok"]
    assert rep["poincare_agreement"] == 1.0


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_axis_reversal_on_a_stretched_grid(axis):
    # The null lies on the face between two cells of very different size.
    e = 2.0**-17
    out = []
    for step in (1, -1):
        g = [np.array([-0.5, 0.5])] * 3
        g[axis] = np.array([-1.0, 0.0, 1 / 16])[::step]
        s = np.roll([e, 1.0, -(1 + e)], axis)
        r = run(*sample(lambda X, Y, Z, s=s: (s[0] * X, s[1] * Y, s[2] * Z), *g), *g)
        out.append([r[k].tolist() for k in ("null_charge", "null_type", "is_singular")])
        assert out[-1][0] == [-1]
    assert out[0] == out[1]


@pytest.mark.parametrize("remove_duplicates", [True, False])
def test_null_on_a_shared_face_excludes_both_cells(remove_duplicates):
    g = [np.array([-0.75, -0.25, 0.75]), np.array([-0.31, 0.69])]
    g.append(np.array([-0.43, 0.57]))
    B = sample(lambda X, Y, Z: (X * Z - 1 / 16, -Y * (1 + Z), Z - X), *g)
    r = run(*B, *g, remove_duplicates=remove_duplicates)
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_cells"] == 2
    assert rep["n_cells_poincare_valid"] == 0


def test_candidates_next_to_a_double_root_are_not_verified(capsys):
    g = [np.array([-0.75, 0.75])] * 3
    B = sample(lambda X, Y, Z: (X * Z, -Y * (1 + Z), Z - X), *g)
    r = run(*B, *g)
    assert len(r["pos"]) > 0
    assert not r["is_verified"].any()
    off = run(*sample(three_roots(1.0, 0.04), *g), *g, certify_depth=0)
    assert not off["is_verified"].any()
    nf.topology_report(off)
    assert "all (certify_depth=0)" in capsys.readouterr().out


@pytest.mark.parametrize("scale", [1e-30, 1e-24, 1.0, 1e20])
def test_extreme_float32_field_scales(scale):
    B = sample(
        lambda X, Y, Z: (scale * X, scale * Y, -2 * scale * Z), *UNIT, dtype=np.float32
    )
    r = run(*B, *UNIT)
    assert r["null_charge"].tolist() == [-1]
    assert r["n_cells_zero_field"] == 0


def test_cell_whose_index_disagrees_is_not_verified():
    # Two opposite roots 7e-7 cells apart are merged by root_duplicate_q_tol;
    # the cell index (0) then differs from the charge of what is left (-1).
    s = 2.0**-22

    def pair(X, Y, Z):
        return 16 * (X * Z - s * s), -(1 + 16 * Z) * Y, Z - X

    kw = {"certify_depth": 28, "b_tol_rel": 1e-16}
    r = run(*sample(pair, *UNIT), *UNIT, **kw)
    assert len(r["pos"]) == 1
    assert r["n_cells_degree_mismatch"] == 1
    assert not r["is_verified"].any()
    both = run(*sample(pair, *UNIT), *UNIT, root_duplicate_q_tol=1e-9, **kw)
    assert sorted(both["null_charge"]) == [-1, 1]
    assert both["is_verified"].all()
    assert both["n_cells_degree_mismatch"] == 0


def close_pair(**kw):
    """Opposite roots 7e-7 cells apart: one is dropped by root_duplicate_q_tol."""
    s = 2.0**-22

    def pair(X, Y, Z):
        return 16 * (X * Z - s * s), -(1 + 16 * Z) * Y, Z - X

    return run(*sample(pair, *UNIT), *UNIT, certify_depth=28, b_tol_rel=1e-16, **kw)


def test_dropped_root_leaves_the_cell_unverified_without_poincare():
    r = close_pair(poincare_diag=False)
    assert len(r["pos"]) == 1
    assert r["n_cells_uncertified"] == 1
    assert not r["is_verified"].any()


def test_report_counts_unverified_occupied_cells(capsys):
    rep = nf.topology_report(close_pair())
    assert rep["n_cells_unverified"] == 1
    assert "occupied cells not verified: 1" in capsys.readouterr().out
