"""Cell-level accounting and coverage of topology_report; parameter checks."""

import numpy as np
import pytest
from conftest import offset_grid, pair_field, run, sample

import nullfinder_proto as nf

G3 = (np.array([-1.2, 1.2]), np.array([-1.2, 1.2]), np.array([-0.3, 1.3]))


def three_nulls(X, Y, Z):
    """Solenoidal, exactly trilinear: charges -1, +1, +1 inside one cell."""
    return X - Y * Z, Y - X * Z, 2 * (X * Y - Z)


def linear_b(X, Y, Z):
    return X, Y, -2 * Z


def test_degree_is_counted_once_per_cell():
    r = run(*sample(three_nulls, *G3), *G3)
    assert sorted(r["null_charge"]) == [-1, 1, 1]
    np.testing.assert_array_equal(r["poincare"], [1, 1, 1])  # still per null
    rep = nf.topology_report(r, expected_charge=1, use="poincare", verbose=False)
    assert rep["poincare_counts"] == {1: 1}
    assert rep["sum_poincare_regular"] == 1
    assert rep["poincare_agreement"] == 1.0
    assert rep["n_cells"] == rep["n_cells_poincare_valid"] == 1
    assert rep["charge_ok"] is True


def test_cancelling_pair_counts_as_agreement():
    x = np.linspace(-1, 1, 6) + 0.11
    r = run(*sample(lambda X, Y, Z: (X * Z - 0.0025, Y, Z - X), x, x, x), x, x, x)
    rep = nf.topology_report(r, verbose=False)
    assert rep["poincare_counts"] == {0: 1}
    assert rep["poincare_agreement"] == 1.0


def test_discarded_roots_show_as_disagreement(capsys):
    with pytest.warns(RuntimeWarning, match="discarded"):
        r = run(*sample(three_nulls, *G3), *G3, max_roots_per_cell=1)
    rep = nf.topology_report(r)
    assert rep["n_cells_root_overflow"] == 1
    assert rep["n_cells_poincare_disagree"] == 1
    assert rep["poincare_agreement"] == 0.0
    assert "cells with roots discarded: 1" in capsys.readouterr().out


@pytest.mark.parametrize("q", [(0.0, 0.0), (0.5, 0.5), (0.31, 0.43)])
def test_null_on_a_face_is_not_comparable(q):
    # B = 0 on the cell surface: its degree is undefined, also when no sample
    # falls on the null and the computed index looks regular.
    g = [np.arange(-2.0, 3.0), np.arange(4.0) - 1 - q[0], np.arange(4.0) - 1 - q[1]]
    r = run(*sample(linear_b, *g), *g)
    assert len(r["pos"]) == 1
    rep = nf.topology_report(r, expected_charge=0, use="poincare", verbose=False)
    assert rep["n_cells_poincare_valid"] == 0
    assert np.isnan(rep["poincare_agreement"])
    assert rep["charge_ok"] is None


def test_null_next_to_a_face_is_comparable():
    for d in (1e-3, 1e-6, 1e-8):
        g = [np.arange(4.0) - 1 - d, np.arange(4.0) - 1.31, np.arange(4.0) - 1.43]
        r = run(*sample(linear_b, *g), *g)
        rep = nf.topology_report(r, expected_charge=-1, use="poincare", verbose=False)
        assert rep["charge_ok"] is True


def test_null_table_without_resolution_diagnostics(capsys):
    x, y, z = offset_grid(12)
    B = sample(pair_field, x, y, z)
    r = run(*B, x, y, z, add_resolution_diagnostics=False)
    nf.topology_report(r, show_null_table=True)
    out = capsys.readouterr().out
    assert "null table: showing 2/2" in out
    assert "nearest opp" not in out


def test_report_accepts_no_nulls():
    b = np.ones((4, 4, 4))
    x = np.arange(4.0)
    rep = nf.topology_report(run(b, b, b, x, x, x), expected_charge=0)
    assert rep["n_cells"] == 0
    assert rep["charge_ok"]


def test_expected_charge_must_be_an_integer():
    x, y, z = offset_grid(12)
    r = run(*sample(linear_b, x, y, z), x, y, z)
    assert nf.topology_report(r, expected_charge=-1.0, verbose=False)["charge_ok"]
    with pytest.raises(ValueError, match="integer"):
        nf.topology_report(r, expected_charge=-1.9, verbose=False)


@pytest.mark.parametrize(
    "kw",
    [
        {"classify": "False"},
        {"remove_duplicates": "no"},
        {"current_tol": np.nan},
        {"div_tol_rel": -0.1},
        {"singular_tol": np.inf},
        {"duplicate_tol_factor": np.nan},
        {"root_duplicate_q_tol": np.nan},
        {"resolution_resolved_threshold": 0.2},
    ],
)
def test_rejects_bad_options(kw):
    x, y, z = offset_grid(12)
    with pytest.raises(ValueError, match=next(iter(kw))):
        run(*sample(linear_b, x, y, z), x, y, z, **kw)


def test_integer_options_are_not_truncated():
    # certify_depth=0.9 would become 0, which disables the verification.
    x, y, z = offset_grid(12)
    with pytest.raises(TypeError, match="integer"):
        run(*sample(linear_b, x, y, z), x, y, z, certify_depth=0.9)


def test_zero_current_tol_accepts_zero_current():
    x = np.arange(4.0) - 1.5
    r = run(*sample(linear_b, x, x, x), x, x, x, current_tol=0.0)
    assert r["current_ratio"][0] == 0.0
    assert r["is_potential"][0]
