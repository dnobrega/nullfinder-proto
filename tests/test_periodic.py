"""Null catalogue on periodic axes: one entry per null, nearest-image distances."""

import numpy as np
import pytest
from conftest import random_solenoidal, run

import nullfinder_proto as nf

K = np.pi / 4  # period 8


def seam_field(f, df, step=1):
    """B = (f(x), y, -(1 + f'(x)) z), solenoidal, on nodes 0..+-7 of period 8."""
    x = step * np.arange(8.0)
    g = (x, np.array([-0.25, 0.75]), np.array([-0.4, 0.6]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    return nf.pad_periodic(f(X), Y, -(1 + df(X)) * Z, *g, axes=(0,))


@pytest.mark.parametrize("step", [1, -1])
def test_null_on_the_seam_is_listed_once(step):
    def f(x):
        return 0.1 * np.sin(K * x)

    def df(x):
        return 0.1 * K * np.cos(K * x)

    B = seam_field(f, df, step)
    assert run(*B)["total_charge"] == -1  # x = 0 and its image both listed
    r = run(*B, periodic_axes=(0,))
    assert len(r["pos"]) == 2
    assert r["total_charge"] == 0
    np.testing.assert_allclose(np.sort(r["pos"][:, 0] % 8), [0, 4], atol=1e-9)


@pytest.mark.parametrize("step", [1, -1])
def test_pair_across_the_seam(step):
    c = 1 - np.cos(K)

    def f(x):
        return 0.05 * ((1 - np.cos(K * x)) / c - 0.1)

    def df(x):
        return 0.05 * K * np.sin(K * x) / c

    B = seam_field(f, df, step)
    assert run(*B)["min_opposite_distance_cells"] == pytest.approx(7.8)
    r = run(*B, periodic_axes=[0])
    assert r["min_opposite_distance_cells"] == pytest.approx(0.2)
    assert r["snapshot_resolution"] == "unresolved"
    np.testing.assert_allclose(r["nearest_opposite_distance"], 0.2)
    np.testing.assert_allclose(r["opposite_pair_distance_cells"], 0.2)
    assert r["opposite_pairs"][0]["distance"] == pytest.approx(0.2)


def test_catalogue_does_not_depend_on_the_periodic_origin():
    n = 24
    B, x = random_solenoidal(n=n, seed=3)
    axes = (0, 1, 2)
    ref = None
    for shift in ((0, 0, 0), (5, 11, 17)):
        S = [np.asfortranarray(np.roll(b, shift, axis=axes)) for b in B]
        r = run(
            *nf.pad_periodic(*S, x, x, x, axes=axes),
            periodic_axes=axes,
            jacobian_check=True,
        )
        assert r["total_charge"] == 0
        pos = np.mod(r["pos"] - shift, n)
        order = np.lexsort(np.round(pos, 6).T)
        got = [pos[order]]
        got += [
            r[key][order]
            for key in (
                "null_charge",
                "null_type",
                "nearest_opposite_distance",
                "nearest_opposite_distance_cells",
                "jacobian_fd",
                "type_stable",
            )
        ]
        if ref is None:
            ref = got
        for a, b in zip(got, ref, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)


def test_physical_distance_on_a_stretched_periodic_axis():
    # Same samples, nodes at other heights: 0.1 cells on each side of the seam.
    c = 1 - np.cos(K)
    f = 0.05 * ((1 - np.cos(K * np.arange(8.0))) / c - 0.1)
    x = np.array([0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    g = (x, np.array([-0.25, 0.75]), np.array([-0.4, 0.6]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    P = nf.pad_periodic(f[:, None, None] + 0 * X, Y, -Z, *g, axes=(0,), periods={0: 9})
    r = run(*P, periodic_axes=(0,))
    assert r["min_opposite_distance_cells"] == pytest.approx(0.2)
    np.testing.assert_allclose(r["nearest_opposite_distance"], 0.1 * 2 + 0.1 * 1)


def test_face_null_excludes_the_cell_across_the_seam():
    # The null on the seam plane is found in the first and in the last cell.
    x = np.arange(5.0)
    g = (x, np.array([-0.31, 0.69]), np.array([-0.43, 0.57]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    bx = np.array([0.0, 1.0, 1.0, 1.0, 0.0])[:, None, None] + 0 * X
    B = [bx, Y, -Z]
    r = run(*B, *g, periodic_axes=(0,), remove_duplicates=False)
    assert len(r["pos"]) == 2
    # Keep only the copy of the first cell, and occupy the last cell with a
    # null away from its surface.
    r["q"][r["cell"][:, 0] == 3] = 0.5
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_cells"] == 2
    assert rep["n_cells_poincare_valid"] == 0


def test_rejects_unpadded_arrays_and_bad_axes():
    B, x = random_solenoidal(n=16, seed=1)
    with pytest.raises(ValueError, match="pad_periodic"):
        run(*B, x, x, x, periodic_axes=(0,))
    with pytest.raises(ValueError, match="periodic_axes"):
        run(*B, x, x, x, periodic_axes=(3,))


def test_accepts_grids_that_include_both_ends():
    # sin(2 pi) is not exactly 0, and the whole first layer of bx is ~0.
    x = np.linspace(0, 2 * np.pi, 17)
    y = np.linspace(-1, 1, 6) + 0.03
    X, Y, Z = np.meshgrid(x, y, y, indexing="ij")
    r = run(np.sin(X), Y, -(1 + np.cos(X)) * Z, x, y, y, periodic_axes=(0,))
    assert r["settings"]["periodic_axes"] == (0,)
    assert r["settings"]["period_cells"] == (16, 0, 0)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("axes", [(0,), (0, 1), (0, 1, 2), ()])
def test_pad_periodic_values_and_layout(order, axes):
    rng = np.random.default_rng(0)
    b = np.asarray(rng.normal(size=(4, 5, 6)), dtype=np.float32, order=order)
    c = [np.arange(4.0), -np.arange(5.0), 2 * np.arange(6.0)]
    P = nf.pad_periodic(b, 2 * b, 3 * b, *c, axes=axes)
    expected = np.pad(b, [(0, int(ax in axes)) for ax in range(3)], mode="wrap")
    np.testing.assert_array_equal(P[0], expected)
    np.testing.assert_array_equal(P[2], 3 * expected)
    assert P[0].dtype == np.float32
    assert P[0].flags[f"{order}_CONTIGUOUS"]
    for ax in range(3):
        step = c[ax][1] - c[ax][0]
        n = c[ax].size + (ax in axes)
        np.testing.assert_allclose(P[3 + ax], step * np.arange(n))
