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
        "jacobian_fd_diff",
        "null_type_fd",
        "curlB_vec_fd",
        "current_ratio_fd",
        "current_ratio_err",
        "fan_margin",
        "type_stable",
        "spine_vec_fd",
        "fan_normal_fd",
        "current_spine_angle_deg_fd",
        "fan_tilt_deg_fd",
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
    # Every wrong trilinear type is flagged, and a few right ones.
    stable = r["type_stable"]
    assert correct(np.where(stable, r["null_type"], 0)) == stable.sum() == 8
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_type_unstable"] == 6
    parts = ("n_type_differ", "n_type_unknown", "n_type_near_limit")
    assert sum(rep[k] for k in parts) == 6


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


def harmonic(X, Y, Z, eps=1e-4):
    """Curl- and divergence-free; radial B null at the origin, almost isotropic fan.

    Each Jacobian adds a rotation of order h**2 to the fan, enough to make it
    spiral while h**2 > eps, and both agree on the wrong type.
    """
    return (
        (1 + eps) * X + 3 * X * X * Y - Y**3,
        (1 - eps) * Y + X**3 - 3 * X * Y * Y,
        -2 * Z,
    )


@pytest.mark.parametrize("h", [0.1, 0.05, 0.025, 0.0125])
def test_false_spiral_on_which_both_jacobians_agree_is_flagged(h):
    g = [(np.arange(6) - 2.5) * h] * 3
    r = run(*sample(harmonic, *g), *g, jacobian_check=True)
    assert r["null_charge"].tolist() == [-1]
    assert not r["type_stable"][0]
    assert abs(r["fan_margin"][0]) < 0.5 * r["jacobian_fd_diff"][0]


def test_radial_fan_resolved_by_the_grid_is_stable():
    for h in (0.00625, 0.003125):
        g = [(np.arange(6) - 2.5) * h] * 3
        r = run(*sample(harmonic, *g), *g, jacobian_check=True)
        assert r["type_stable"][0]
        assert r["null_type"][0] == nf.NULL_TYPE_B
        assert r["fan_margin"][0] > 0


@pytest.mark.parametrize("eps", [1e-11, 1e-3])
def test_type_at_the_limit_is_not_stable(eps):
    # Fan eigenvalues 1 +- i eps: real to the tolerance of the first case.
    r = linear(np.array([[1.0, eps, 0], [-eps, 1, 0], [0, 0, -2]]))
    assert r["fan_margin"][0] < 0
    assert r["type_stable"][0] == (eps > 1e-10)
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_type_near_limit"] == (eps < 1e-10)


def test_fan_margin_of_linear_fields():
    rng = np.random.default_rng(3)
    x = np.array([-0.5, 0.5])
    for a in (0.2, 0.5, 0.8):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        J = Q @ np.array([[1.5, -a, 0], [a, 0.5, 0], [0, 0, -2]]) @ Q.T
        r = run(
            *sample(
                lambda X, Y, Z, J=J: np.einsum("ij,j...->i...", J, [X, Y, Z]), *[x] * 3
            ),
            *[x] * 3,
            jacobian_check=True,
        )
        exact = (0.5 - a) / np.linalg.norm(J)
        np.testing.assert_allclose(r["fan_margin"][0], exact, atol=1e-12)
        np.testing.assert_allclose(r["jacobian_fd_diff"][0], 0, atol=1e-12)


def test_current_error_compares_vectors():
    # The spurious current of the two Jacobians has opposite sign here, so the
    # difference of their magnitudes would hide it.
    g = [(np.arange(6) - 2.5) * 0.05] * 3
    r = run(*sample(harmonic, *g), *g, jacobian_check=True)
    c, c_fd = r["curlB_vec"][0], r["curlB_vec_fd"][0]
    assert c[2] * c_fd[2] < 0
    norm = np.linalg.norm(r["jacobian"][0])
    np.testing.assert_allclose(
        r["current_ratio_err"][0], np.linalg.norm(c - c_fd) / norm
    )
    assert (
        r["current_ratio_err"][0]
        > r["current_ratio"][0] + r["current_ratio_fd"][0] - 1e-15
    )


def test_unknown_types_are_counted_apart(capsys):
    x = np.array([-0.5, 0.5])
    J = np.diag([1.0, 1e-10, -1 - 1e-10])
    r = run(
        *sample(lambda X, Y, Z: (X, 1e-10 * Y, (-1 - 1e-10) * Z), *[x] * 3),
        *[x] * 3,
        jacobian_check=True,
    )
    rep = nf.topology_report(r)
    assert np.allclose(r["jacobian"][0], J)
    assert rep["n_type_unknown"] == rep["n_type_unstable"] == 1
    assert rep["n_type_differ"] == 0
    assert "unknown: 1" in capsys.readouterr().out


def axial_current(w, n):
    """Solenoidal, periodic in x and y, curl B = (0, 0, w (cos x + cos y)).

    Upper null at (0, 0, ln 1.6): vertical spine, horizontal fan, curl B =
    (0, 0, 2 w).  Lower null at (0, pi, ln 0.4): no current.
    """
    h = 2 * np.pi / n
    x = (np.arange(n) - 0.37) * h
    y = (np.arange(n) - 0.61) * h
    z = np.linspace(-2.4, 2.4, n) + 0.013

    def field(X, Y, Z):
        e = np.exp(-Z)
        return (
            -e * np.sin(X) - w * np.sin(Y),
            -0.6 * e * np.sin(Y) + w * np.sin(X),
            1 - e * (np.cos(X) + 0.6 * np.cos(Y)),
        )

    B = sample(field, x, y, z)
    r = run(*B, x, y, z, periodic_axes=(0, 1), jacobian_check=True)
    assert len(r["pos"]) == 2
    return r, np.argmax(r["pos"][:, 2])


@pytest.mark.parametrize("n", [24, 48])
def test_direction_of_a_weak_current(n):
    r, i = axial_current(0.01, n)
    assert r["current_spine_angle_deg"][i] > 30  # exact: 0
    assert r["current_ratio"][i] <= 2 * r["current_ratio_err"][i]
    assert r["current_spine_angle_deg_fd"][i] < 0.01
    np.testing.assert_allclose(r["curlB_vec_fd"][i], [0, 0, 0.02], atol=1e-3)
    np.testing.assert_allclose(abs(r["spine_vec_fd"][i, 2]), 1, atol=1e-5)


def test_strong_current_direction_agrees():
    r, i = axial_current(0.25, 48)
    assert r["current_ratio"][i] > 2 * r["current_ratio_err"][i]
    assert r["current_spine_angle_deg"][i] < 5
    assert r["current_spine_angle_deg_fd"][i] < 0.01


def linear(J):
    x = np.array([-0.5, 0.5])

    def field(X, Y, Z):
        return np.einsum("ij,j...->i...", J, [X, Y, Z])

    return run(*sample(field, *[x] * 3), *[x] * 3, jacobian_check=True)


def test_fan_tilt():
    # Spine: eigenvector of the eigenvalue of isolated sign; fan normal: left
    # eigenvector of that eigenvalue.
    rng = np.random.default_rng(1)
    for J, tilt in (
        (np.diag([1.0, 1.5, -2.5]), None),
        (np.array([[4.0, 0, 0], [0, 0.25, 0], [6, 6, -4.25]]), None),
        (np.array([[1.0, 0, 0], [0, 1, 0], [0.5, 0, -2]]), 9.462322),
    ):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        r = linear(Q @ J @ Q.T)
        w, v = np.linalg.eig(J)
        lw, lv = np.linalg.eig(J.T)
        k = np.flatnonzero(np.sign(w.real) != np.sign(np.sign(w.real).sum()))[0]
        s, n = v[:, k].real, lv[:, np.argmin(abs(lw - w[k]))].real
        exact = np.degrees(
            np.arccos(abs(s @ n) / np.linalg.norm(s) / np.linalg.norm(n))
        )
        np.testing.assert_allclose(r["fan_tilt_deg"][0], exact, atol=1e-6)
        np.testing.assert_allclose(r["fan_tilt_deg_fd"][0], exact, atol=1e-6)
        if tilt is not None:
            np.testing.assert_allclose(exact, tilt, atol=1e-6)
    np.testing.assert_allclose(linear(np.diag([1.0, 1.5, -2.5]))["fan_tilt_deg"], 0)


def test_current_perpendicular_to_the_spine_can_leave_the_fan():
    r = linear(np.array([[4.0, 0, 0], [0, 0.25, 0], [6, 6, -4.25]]))
    np.testing.assert_allclose(r["current_spine_angle_deg"], 90.0, atol=1e-10)
    c, n = r["curlB_vec"][0], r["fan_normal"][0]
    elevation = np.degrees(np.arcsin(abs(c @ n) / np.linalg.norm(c)))
    np.testing.assert_allclose(elevation, 13.631092598, atol=1e-7)


def test_axial_current_can_be_radial():
    r = linear(np.array([[-0.625, -0.01, 0], [0.01, -0.375, 0], [0, 0, 1]]))
    assert r["null_type"][0] == nf.NULL_TYPE_A
    np.testing.assert_allclose(r["current_spine_angle_deg"], 0.0, atol=1e-10)


def test_type_that_contradicts_the_charge_is_not_stable():
    # Not solenoidal: three positive eigenvalues, so no type and charge +1.
    # Without the trace the spectrum is the one of a B null, of charge -1.
    x = np.linspace(-1, 1, 8)
    b = sample(lambda X, Y, Z: (X, 3 * Y, 4 * Z), x, x, x)
    r = run(*b, x, x, x, jacobian_check=True, classify_traceless=True)
    assert r["null_type"][0] == r["null_type_fd"][0] == nf.NULL_TYPE_B
    assert r["null_charge"][0] == 1
    assert not r["type_stable"][0]
    rep = nf.topology_report(r, verbose=False)
    assert rep["n_type_unstable"] == rep["n_type_differ"] == 1


def test_current_perpendicular_to_the_spine_can_lie_in_a_tilted_fan():
    r = linear(np.array([[4.0, 0, 0], [0, 0.25, 0], [6, 0, -4.25]]))
    np.testing.assert_allclose(r["current_spine_angle_deg"], 90.0, atol=1e-10)
    assert r["fan_tilt_deg"][0] > 30
    c, n = r["curlB_vec"][0], r["fan_normal"][0]
    np.testing.assert_allclose(c @ n / np.linalg.norm(c), 0.0, atol=1e-12)
