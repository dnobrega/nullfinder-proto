"""Second Jacobian from finite differences at the nodes (jacobian_check)."""

import numpy as np
import pytest
from conftest import pair_field, run, sample

import nullfinder_proto as nf
from benchmarks.olshevsky2020_field import (
    create_grid,
    match_exact,
    olshevsky2020_field,
)

Q = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [-2.0, 2.0, -1.0]]) / 3


def potential(X, Y, Z):
    """Potential field with a B null at the origin, quadratic and cubic terms."""
    u, v, w = np.einsum("ji,j...->i...", Q, np.stack([X, Y, Z]))
    B = np.stack([u + u * v, v + (u**2 - v**2) / 2, -2 * w])
    cubic = np.stack([u**3 - 3 * u * w**2, 0 * v, w**3 - 3 * u**2 * w])
    return np.einsum("ij,j...->i...", Q, B + 3 * cubic)


def test_off_by_default():
    x = np.linspace(-1, 1, 12) + 0.0137
    B = sample(pair_field, x, x, x)
    a, b = run(*B, x, x, x), run(*B, x, x, x, jacobian_check=True)
    assert set(b) - set(a) == {
        "jacobian_fd",
        "null_type_fd",
        "current_ratio_fd",
        "type_stable",
    }
    for key in ("pos", "jacobian", "null_type", "current_ratio"):
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("order", ["C", "F"])
def test_exact_for_quadratic_fields_on_stretched_grids(order):
    # Also next to the boundaries, with one-sided differences.
    rng = np.random.default_rng(2)
    for n in (3, 5):
        g = [np.cumsum(rng.uniform(0.5, 1.5, n)) for _ in range(3)]
        g = [c - c[0] - 0.4 * (c[1] - c[0]) for c in g]
        g[2] = -g[2]

        def field(X, Y, Z):
            return X + X * Y, Y + (X**2 - Y**2) / 2, -2 * Z + 0.3 * X * Z

        r = run(*sample(field, *g, order=order), *g, jacobian_check=True)
        assert len(r["pos"]) > 0
        for p, J in zip(r["pos"], r["jacobian_fd"], strict=True):
            X, Y, Z = p
            exact = [[1 + Y, X, 0], [X, 1 - Y, 0], [0.3 * Z, 0, -2 + 0.3 * X]]
            # Linear J: its trilinear interpolation is exact too.
            np.testing.assert_allclose(J, exact, atol=1e-12)


def test_spurious_current_of_a_potential_null_vanishes_faster():
    ratio = []
    for h in (0.1, 0.05, 0.025):
        g = [(np.arange(8.0) - 3 - s) * h for s in (0.21, 0.37, 0.13)]
        r = run(*sample(potential, *g), *g, jacobian_check=True)
        assert len(r["pos"]) == 1
        ratio.append([r["current_ratio"][0], r["current_ratio_fd"][0]])
    ratio = np.array(ratio)
    # First order against second order.
    np.testing.assert_allclose(ratio[:-1, 0] / ratio[1:, 0], 2, rtol=0.1)
    np.testing.assert_allclose(ratio[:-1, 1] / ratio[1:, 1], 4, rtol=0.1)


def test_types_of_the_benchmark_field():
    x = create_grid(64)
    B = olshevsky2020_field(x, x, x, dtype=np.float32)
    r = run(*B, x, x, x, jacobian_check=True)

    def correct(types):
        names = [nf.null_type_name(t) for t in types]
        return match_exact(r["pos"], names, h=x[1] - x[0])[1]

    assert correct(r["null_type"]) == 11
    assert correct(r["null_type_fd"]) == 14
    assert (~r["type_stable"]).sum() == 3
    assert nf.topology_report(r, verbose=False)["n_type_unstable"] == 3


def test_no_nulls_and_tiny_grids():
    for n in (2, 4):
        x = np.arange(float(n))
        r = run(*[np.ones((n, n, n))] * 3, x, x, x, jacobian_check=True)
        assert r["jacobian_fd"].shape == (0, 3, 3)
        assert r["type_stable"].shape == (0,)
    x = np.array([-0.5, 0.5])
    r = run(*sample(lambda X, Y, Z: (X, Y, -2 * Z), x, x, x), x, x, x, jacobian_check=1)
    np.testing.assert_allclose(r["jacobian_fd"][0], np.diag([1, 1, -2]), atol=1e-12)


def test_needs_classification():
    x = np.arange(4.0)
    with pytest.raises(ValueError, match="classify"):
        run(*[np.ones((4, 4, 4))] * 3, x, x, x, jacobian_check=True, classify=False)
