"""Null catalogue on periodic axes: one entry per null, nearest-image distances."""

import warnings

import numpy as np
import pytest
from conftest import random_solenoidal, run, sample

import nullfinder_proto as nf

K = np.pi / 4  # period 8


def seam_field(f, df, step=1):
    """B = (f(x), y, -(1 + f'(x)) z), solenoidal, on nodes 0..+-7 of period 8."""
    x = step * np.arange(8.0)
    g = (x, np.array([-0.25, 0.75]), np.array([-0.4, 0.6]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    return f(X), Y, -(1 + df(X)) * Z, *g


@pytest.mark.parametrize("step", [1, -1])
def test_null_on_the_seam_is_listed_once(step):
    def f(x):
        return 0.1 * np.sin(K * x)

    def df(x):
        return 0.1 * K * np.cos(K * x)

    B = seam_field(f, df, step)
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
            *S,
            x,
            x,
            x,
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
    x = np.array([0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])  # and 9 = 0
    g = (x, np.array([-0.25, 0.75]), np.array([-0.4, 0.6]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    r = run(f[:, None, None] + 0 * X, Y, -Z, *g, periodic_axes=(0,), periods={0: 9})
    assert r["min_opposite_distance_cells"] == pytest.approx(0.2)
    np.testing.assert_allclose(r["nearest_opposite_distance"], 0.1 * 2 + 0.1 * 1)


def test_face_null_excludes_the_cell_across_the_seam():
    # The null on the seam plane is found in the first and in the last cell.
    x = np.arange(4.0)
    g = (x, np.array([-0.31, 0.69]), np.array([-0.43, 0.57]))
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    bx = np.array([0.0, 1.0, 1.0, 1.0])[:, None, None] + 0 * X
    B = [bx, Y, -Z]
    r = run(*B, *g, periodic_axes=(0,), remove_duplicates=False)
    assert len(r["pos"]) == 2
    # Keep only the copy of the first cell, and occupy the last cell with a
    # null away from its surface.
    r["q"][r["cell"][:, 0] == 3] = 0.5
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_cells"] == 2
    assert rep["n_cells_poincare_valid"] == 0


PER_NULL = (
    "q",
    "jacobian",
    "null_charge",
    "null_type",
    "poincare",
    "is_verified",
    "is_singular",
    "jacobian_fd",
    "type_stable",
    "nearest_opposite_distance",
    "nearest_opposite_distance_cells",
    "resolution_flag",
)


def assert_same_as_tiled(B, coords, axes, periods=None):
    """Compare with the central period of three, searched as an open volume."""
    n = np.array(B[0].shape)
    c = list(coords)
    for ax in axes:
        length = (periods or {}).get(ax, n[ax] * abs(c[ax][1] - c[ax][0]))
        length *= np.sign(c[ax][1] - c[ax][0])
        c[ax] = np.concatenate([c[ax] - length, c[ax], c[ax] + length])
    T = [np.tile(b, [3 if ax in axes else 1 for ax in range(3)]) for b in B]
    a = run(*T, *c, jacobian_check=True)
    b = run(*B, *coords, periodic_axes=axes, periods=periods, jacobian_check=True)
    shift = np.where(np.isin(range(3), axes), n, 0)
    cell = a["cell"] - shift
    inside = np.all((cell >= 0) & ((cell < n) | (shift == 0)), axis=1)
    ia = np.flatnonzero(inside)
    ia = ia[np.lexsort(np.c_[a["q"], cell][ia].round(9).T)]
    ib = np.lexsort(np.c_[b["q"], b["cell"]].round(9).T)
    assert len(ia) == len(ib) > 0
    np.testing.assert_array_equal(cell[ia], b["cell"][ib])
    np.testing.assert_allclose(a["pos"][ia], b["pos"][ib], atol=1e-9)
    for key in PER_NULL:
        np.testing.assert_allclose(
            a[key][ia], b[key][ib], rtol=1e-6, atol=1e-8, err_msg=key
        )
    assert b["counts"].sum() == b["n_candidates"]
    return b


@pytest.mark.parametrize("axes", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_same_catalogue_as_in_a_tiled_volume(axes):
    rng = np.random.default_rng(5)  # white noise: nulls in every kind of seam cell
    B = [np.asfortranarray(b) for b in rng.normal(size=(3, 9, 10, 11))]
    r = assert_same_as_tiled(B, [np.arange(float(n)) for n in (9, 10, 11)], axes)
    for ax in axes:
        assert np.any(r["cell"][:, ax] == B[0].shape[ax] - 1)


@pytest.mark.parametrize("layout", ["C", "strided"])
def test_same_catalogue_for_other_layouts_and_directions(layout):
    b = np.random.default_rng(6).normal(size=(3, 9, 10, 22)).astype(np.float32)
    B = [v[:, :, ::2] if layout == "strided" else v[:, :, :11].copy() for v in b]
    c = [np.arange(9.0), -np.arange(10.0), 2 * np.arange(11.0)]
    assert_same_as_tiled(B, c, (0, 1, 2))


def test_same_catalogue_on_stretched_axes():
    b = np.random.default_rng(7).normal(size=(3, 9, 10, 11))
    c = [np.arange(n) + 0.3 * np.sin(np.arange(n)) for n in (9, 10, 11)]
    with pytest.raises(ValueError, match="periods"):
        run(*b, *c, periodic_axes=(0,))
    assert_same_as_tiled(b, c, (0, 2), periods={0: 9.0, 2: 12.5})


@pytest.mark.parametrize("origin", [0.0, 1e7])
def test_stretched_axis_is_recognised_far_from_the_origin(origin):
    x = origin + np.array([0.0, 1.0, 2.0, 3.0, 5.0, 6.0])  # period 8
    g = (x, np.array([-0.37, 0.63]), np.array([-0.43, 0.57]))
    B = sample(lambda X, Y, Z: (Y, Z, np.sin((X - origin + 0.4) * np.pi / 4)), *g)
    with pytest.raises(ValueError, match="not uniform"):
        run(*B, *g, periodic_axes=(0,))
    r = run(*B, *g, periodic_axes=(0,), periods={0: 8.0})
    np.testing.assert_allclose(r["pos"][:, 0] - origin, [3.67508, 7.50953], atol=1e-5)


def test_two_nodes_per_period():
    b = np.random.default_rng(8).normal(size=(3, 2, 6, 6))
    assert_same_as_tiled(b, [np.arange(float(n)) for n in (2, 6, 6)], (0,))


def test_the_seam_does_not_change_the_input():
    B, x = random_solenoidal(n=16, seed=1)
    before = [b.copy() for b in B]
    r = run(*B, x, x, x, periodic_axes=(0, 1, 2))
    assert r["total_charge"] == 0
    for a, b in zip(B, before, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rejects_a_last_layer_that_repeats_the_first_one(dtype):
    # sin(2 pi) is not exactly 0.
    x = np.linspace(0, 2 * np.pi, 257)
    y = np.linspace(-1, 1, 6) + 0.03
    X, Y, Z = np.meshgrid(x, y, y, indexing="ij")
    B = [b.astype(dtype) for b in (np.sin(X), Y, -(1 + np.cos(X)) * Z)]
    with pytest.raises(ValueError, match="repeats the first"):
        run(*B, x, y, y, periodic_axes=(0,))
    r = run(*(b[:-1] for b in B), x[:-1], y, y, periodic_axes=(0,))
    assert r["settings"]["period_cells"] == (256, 0, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("offset", [0.5, 0.5000001, 0.50001, 0.501, 1.5])
@pytest.mark.parametrize("periods", [None, {0: 2 * np.pi}])
def test_accepts_a_field_symmetric_about_the_seam(dtype, offset, periods):
    # The nodes are distinct, but the first and last layers are (almost) equal.
    x = (np.arange(16) + offset) * 2 * np.pi / 16
    g = (x, np.array([-0.37, 0.63]), np.array([-0.43, 0.57]))
    B = sample(lambda X, Y, Z: (Y, Z, np.cos(X) - 0.25), *g, dtype=dtype)
    r = run(*B, *g, periodic_axes=(0,), periods=periods)
    assert sorted(r["null_charge"]) == [-1, 1]
    assert r["is_verified"].all()
    assert r["settings"]["periods"][0] == pytest.approx(2 * np.pi)


@pytest.mark.parametrize("n", [16, 512, 4096])
def test_uniform_axis_in_single_precision(n):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False, dtype=np.float32)
    g = (x, np.array([-0.37, 0.63]), np.array([-0.43, 0.57]))
    B = sample(lambda X, Y, Z: (Y, Z, np.cos(X) - 0.25), *g, dtype=np.float32)
    r = run(*B, *g, periodic_axes=(0,))
    assert len(r["pos"]) == 2
    assert r["settings"]["periods"][0] == pytest.approx(2 * np.pi, rel=1e-6)


def test_weak_periodic_component_on_a_strong_uniform_field():
    # Neighbouring layers are almost equal compared with the uniform component.
    n = 256
    x = np.arange(n) * 2 * np.pi / n
    y = np.linspace(-1, 1, 6)
    X, Y, _ = np.meshgrid(x, y, y, indexing="ij")
    B = [1e-3 * np.sin(X), 1e-3 * Y, 100 + 0 * X]
    r = run(*B, x, y, y, periodic_axes=(0,))
    assert r["settings"]["period_cells"] == (n, 0, 0)


def test_warns_if_the_axis_is_only_a_part_of_the_period():
    B, x = random_solenoidal(n=48, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(*B, x, x, x, periodic_axes=(0, 1, 2))
    y = np.linspace(-1, 1, 20) + 0.01
    X, Y, Z = np.meshgrid(y, y, y, indexing="ij")
    with pytest.warns(RuntimeWarning, match="not periodic"):
        run(X, Y, -2 * Z, y, y, y, periodic_axes=(0,))


def test_rejects_bad_axes_and_periods():
    B, x = random_solenoidal(n=16, seed=1)
    with pytest.raises(ValueError, match="periodic_axes"):
        run(*B, x, x, x, periodic_axes=(3,))
    with pytest.raises(ValueError, match="periods"):
        run(*B, x, x, x, periodic_axes=(0,), periods={1: 16.0})
    with pytest.raises(ValueError, match="exceed"):
        run(*B, x, x, x, periodic_axes=(0,), periods={0: 12.0})
    with pytest.raises(ValueError, match="finite"):
        run(*B, x, x, x, periodic_axes=(0,), periods={0: np.inf})
    with pytest.raises(TypeError):
        run(*B, x, x, x, periodic_axes=(0.9,))
