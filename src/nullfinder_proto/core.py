"""
Robust magnetic null finder for rectilinear 3D grids.

Pipeline
--------
1. Field components ``bx, by, bz`` with shape ``(nx, ny, nz)``, accessed as
   ``arr[i, j, k]``.  Any memory layout is accepted without copying; the
   candidate scan picks the loop order that matches the layout.
2. Sign-change candidate cells: all three components change sign (or vanish)
   over the 8 cell vertices.  This is a necessary condition for a root of the
   trilinear interpolant, because a multilinear function attains its extremes
   at the cell vertices.  The scan is a single, vectorised pass over the grid
   that records candidates in a bit mask (1 bit per cell).
3. Exact exclusion by Bernstein subdivision: the 8 vertex values of a
   trilinear cell are its Bernstein coefficients, so the field over any
   sub-box lies in the convex hull of the sub-box vertex values.  Candidate
   cells are recursively bisected and the sign-change test is re-applied; if
   no sub-box survives, the cell provably has no root and Newton is skipped.
4. Multi-start Newton refinement of the trilinear field inside each
   surviving cell, from a fixed 27-point pattern, with a residual-decreasing
   line search.  It finds nearly every root quickly.
5. Verification by subdivision: each surviving cell is bisected until every
   sub-box is shown to hold no root (Bernstein or Krawczyk test) or exactly
   one (Krawczyk test).  A root found this way that Newton missed is
   computed inside its sub-box.  The tests use ordinary floating-point
   arithmetic, without directed rounding, so this is a numerical
   verification, not a formal proof.  Sub-boxes still undecided at
   ``certify_depth`` are
   counted (``n_cells_uncertified``); they occur only near degenerate nulls
   and near-coincident pairs.  Several distinct roots per cell are retained
   up to ``max_roots_per_cell``; roots beyond that storage limit are
   discarded with a warning.
6. Same-charge duplicate roots (the same null seen from neighbouring cells or
   from different starts) are merged with a local grid-scale tolerance.
7. Diagnostics: topological charge ``sign(det J)``, an adaptive Poincare index
   per null cell, eigen-classification (A, B, As, Bs), spine/fan geometry,
   current and divergence diagnostics, and opposite-charge pair resolution
   measured in grid cells.

Conventions
-----------
* ``x, y, z`` are 1D, finite and strictly monotonic (increasing or decreasing).
* All three field components must be sampled at the same grid nodes
  ``(x[i], y[j], z[k])``; the caller is responsible for ensuring this.
* The Jacobian is ``J[a, b] = dB_a / dx_b`` of the trilinear interpolant of the
  containing cell, in field units per coordinate unit.  Newton, the Jacobian,
  the classification and the spine/fan geometry all use this same local
  representation, so they are mutually consistent.
* All numerical tolerances are relative by default, so results are invariant
  under ``B -> c B`` and under a change of length unit.

References
----------
* Lau, Y.-T. & Finn, J. M. 1990, ApJ 350, 672 (A/B null types).
* Parnell, C. E., Smith, J. M., Neukirch, T. & Priest, E. R. 1996,
  Phys. Plasmas 3, 759 (linear null classification).
* Haynes, A. L. & Parnell, C. E. 2007, Phys. Plasmas 14, 082107 (trilinear null
  finding).
"""

import math
import operator
import time
import warnings

import numba
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

__all__ = [
    "NULL_TYPE_A",
    "NULL_TYPE_AS",
    "NULL_TYPE_B",
    "NULL_TYPE_BS",
    "NULL_TYPE_UNKNOWN",
    "POINCARE_DEGENERATE",
    "POINCARE_NOT_COMPUTED",
    "RESOLUTION_DEGENERATE",
    "RESOLUTION_ISOLATED",
    "RESOLUTION_MARGINAL",
    "RESOLUTION_RESOLVED",
    "RESOLUTION_UNRESOLVED",
    "find_magnetic_nulls",
    "null_type_name",
    "resolution_flag_name",
    "topology_report",
]

# ============================================================
# Public constants
# ============================================================

# Null types (Lau & Finn 1990).  A/As: fan eigenvalues with negative real part
# (field lines approach the null in the fan, leave along the spine);
# B/Bs: the opposite.  With det J = lambda_spine * |lambda_fan|^2 this gives
# charge +1 for A/As and -1 for B/Bs.
NULL_TYPE_UNKNOWN = 0
NULL_TYPE_A = 1  # radial/improper; fan converging, spine diverging
NULL_TYPE_B = 2  # radial/improper; fan diverging, spine converging
NULL_TYPE_AS = 3  # spiral; fan converging
NULL_TYPE_BS = 4  # spiral; fan diverging

# Poincare diagnostic: -1, 0, +1 (or larger in magnitude for several nulls in
# one cell) are computed indices; 99 means |B| = 0 exactly at a sampled
# surface point; -99 means the diagnostic was not computed.
POINCARE_DEGENERATE = 99
POINCARE_NOT_COMPUTED = -99

# A null closer than this to a cell face (in cell units) counts as lying on it.
FACE_Q_TOL = 1.0e-9

# Opposite-charge pair resolution flags.
RESOLUTION_RESOLVED = 0
RESOLUTION_MARGINAL = 1
RESOLUTION_UNRESOLVED = 2
RESOLUTION_ISOLATED = 3  # no opposite-charge null in the detected set
RESOLUTION_DEGENERATE = 4  # null charge is 0 (singular Jacobian)

WORK_DTYPE = np.float64
INDEX_DTYPE = np.int64
NUMBA_CACHE = True
FASTMATH = False

# Number of Newton starting points tried per candidate cell (see _start_q).
NEWTON_STARTS_PER_CANDIDATE = 27

_NULL_TYPE_NAMES = {
    NULL_TYPE_UNKNOWN: "unknown",
    NULL_TYPE_A: "A",
    NULL_TYPE_B: "B",
    NULL_TYPE_AS: "As",
    NULL_TYPE_BS: "Bs",
}

_RESOLUTION_NAMES = {
    RESOLUTION_RESOLVED: "resolved",
    RESOLUTION_MARGINAL: "marginal",
    RESOLUTION_UNRESOLVED: "unresolved",
    RESOLUTION_ISOLATED: "isolated",
    RESOLUTION_DEGENERATE: "degenerate",
}


def null_type_name(code):
    """Readable name of a ``NULL_TYPE_*`` code."""
    return _NULL_TYPE_NAMES.get(int(code), "unknown")


def resolution_flag_name(code):
    """Readable name of a ``RESOLUTION_*`` code."""
    return _RESOLUTION_NAMES.get(int(code), "unknown")


# ============================================================
# Input preparation
# ============================================================


def _parse_bool(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must be True or False.")


def _resolve_field_dtype(dtypes, field_dtype):
    """Common floating dtype for the three components (native byte order)."""
    if field_dtype is not None:
        dt = np.dtype(field_dtype)
        if not np.issubdtype(dt, np.floating):
            raise ValueError("field_dtype must be a floating dtype.")
    else:
        dt = np.result_type(*dtypes)
        if not np.issubdtype(dt, np.floating):
            dt = np.dtype(np.float64)
        elif dt == np.dtype(np.float16):
            dt = np.dtype(np.float32)
        if len({np.dtype(d).newbyteorder("=") for d in dtypes}) > 1:
            warnings.warn(
                "bx, by, bz have mixed dtypes "
                f"{tuple(str(d) for d in dtypes)}; converting all three to {dt}. "
                "Pass field_dtype explicitly to control this conversion.",
                RuntimeWarning,
                stacklevel=3,
            )
    return np.dtype(dt).newbyteorder("=")


def _prepare_field_array(a, name, dtype):
    """Cast to ``dtype`` (native byte order) only if needed; keep the layout."""
    a = np.asarray(a)
    if a.ndim != 3:
        raise ValueError(f"{name} must be a 3D array with shape (nx, ny, nz).")
    if a.dtype != dtype:
        a = a.astype(dtype, order="K")
    return a


def _prepare_coord_array(c, name):
    c = np.asarray(c)
    if c.ndim != 1:
        raise ValueError(f"{name} must be a 1D coordinate array.")
    c = np.ascontiguousarray(c, dtype=WORK_DTYPE)
    if c.size < 2:
        raise ValueError(f"{name} must contain at least two nodes.")
    d = np.diff(c)
    if (not np.all(np.isfinite(c))) or not (np.all(d > 0.0) or np.all(d < 0.0)):
        raise ValueError(f"{name} must be finite and strictly monotonic.")
    return c


def _is_c_layout(a):
    return bool(a.flags["C_CONTIGUOUS"] and not a.flags["F_CONTIGUOUS"])


# ============================================================
# 1. Low-level utilities
# ============================================================


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _solve_3x3_scalars(A, b, det_tol_abs, det_tol_rel):
    """Solve A x = b for a 3x3 A by Cramer's rule. Returns ok, x0, x1, x2, det.

    The determinant threshold is ``max(det_tol_abs, det_tol_rel*||A||_F^3)``;
    the relative part is invariant under rescaling of A.
    """
    a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
    a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
    a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]

    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )

    anorm = np.sqrt(
        a00 * a00
        + a01 * a01
        + a02 * a02
        + a10 * a10
        + a11 * a11
        + a12 * a12
        + a20 * a20
        + a21 * a21
        + a22 * a22
    )
    det_tol_eff = max(det_tol_abs, det_tol_rel * anorm * anorm * anorm)

    if not (np.abs(det) > det_tol_eff):
        return False, 0.0, 0.0, 0.0, det

    b0, b1, b2 = b[0], b[1], b[2]

    detx = (
        b0 * (a11 * a22 - a12 * a21)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a21 - a11 * b2)
    )
    dety = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * b2 - b1 * a20)
    )
    detz = (
        a00 * (a11 * b2 - b1 * a21)
        - a01 * (a10 * b2 - b1 * a20)
        + b0 * (a10 * a21 - a11 * a20)
    )

    return True, detx / det, dety / det, detz / det, det


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _start_q(start_idx):
    """Normalised starting point (q0, q1, q2) for a start index in [0, 27).

    0      : cell centre
    1..8   : points q in {0.25, 0.75}^3
    9..26  : remaining points of the 3x3x3 grid q in {0.25, 0.5, 0.75}^3
    """
    if start_idx == 0:
        return 0.5, 0.5, 0.5

    if start_idx <= 8:
        m = start_idx - 1
        qx = 0.25 if (m & 1) == 0 else 0.75
        qy = 0.25 if (m & 2) == 0 else 0.75
        qz = 0.25 if (m & 4) == 0 else 0.75
        return qx, qy, qz

    target = start_idx - 9
    count = 0
    for iz in range(3):
        for iy in range(3):
            for ix in range(3):
                if ix == 1 and iy == 1 and iz == 1:
                    continue  # centre (index 0)
                if ix != 1 and iy != 1 and iz != 1:
                    continue  # corners (indices 1..8)
                if count == target:
                    return 0.25 + 0.25 * ix, 0.25 + 0.25 * iy, 0.25 + 0.25 * iz
                count += 1

    return 0.5, 0.5, 0.5  # not reached for start_idx < 27


# ============================================================
# 2. Trilinear interpolation
# ============================================================


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH, inline="always")
def _trilinear_scalar(a, i, j, k, qx, qy, qz):
    """Trilinear value of one component at normalised cell coordinates q."""
    x0 = 1.0 - qx
    y0 = 1.0 - qy
    z0 = 1.0 - qz
    lower = (a[i, j, k] * x0 + a[i + 1, j, k] * qx) * y0 + (
        a[i, j + 1, k] * x0 + a[i + 1, j + 1, k] * qx
    ) * qy
    upper = (a[i, j, k + 1] * x0 + a[i + 1, j, k + 1] * qx) * y0 + (
        a[i, j + 1, k + 1] * x0 + a[i + 1, j + 1, k + 1] * qx
    ) * qy
    return lower * z0 + upper * qz


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _trilinear_value_and_jac_cell(bx, by, bz, i, j, k, qx, qy, qz, B, Jq):
    """Trilinear B and its Jacobian dB/dq at normalised cell coordinates q.

    B  : output (3,)
    Jq : output (3, 3), Jq[a, b] = dB_a / dq_b

    Vertex names are c<dz><dy><dx>: c001 is the vertex (i+1, j, k),
    c010 is (i, j+1, k) and c100 is (i, j, k+1).
    """
    x0, x1 = 1.0 - qx, qx
    y0, y1 = 1.0 - qy, qy
    z0, z1 = 1.0 - qz, qz

    for comp in range(3):
        if comp == 0:
            arr = bx
        elif comp == 1:
            arr = by
        else:
            arr = bz

        c000 = arr[i, j, k]
        c001 = arr[i + 1, j, k]
        c010 = arr[i, j + 1, k]
        c011 = arr[i + 1, j + 1, k]
        c100 = arr[i, j, k + 1]
        c101 = arr[i + 1, j, k + 1]
        c110 = arr[i, j + 1, k + 1]
        c111 = arr[i + 1, j + 1, k + 1]

        B[comp] = (
            c000 * x0 * y0 * z0
            + c001 * x1 * y0 * z0
            + c010 * x0 * y1 * z0
            + c011 * x1 * y1 * z0
            + c100 * x0 * y0 * z1
            + c101 * x1 * y0 * z1
            + c110 * x0 * y1 * z1
            + c111 * x1 * y1 * z1
        )

        Jq[comp, 0] = (
            -c000 * y0 * z0
            + c001 * y0 * z0
            - c010 * y1 * z0
            + c011 * y1 * z0
            - c100 * y0 * z1
            + c101 * y0 * z1
            - c110 * y1 * z1
            + c111 * y1 * z1
        )
        Jq[comp, 1] = (
            -c000 * x0 * z0
            - c001 * x1 * z0
            + c010 * x0 * z0
            + c011 * x1 * z0
            - c100 * x0 * z1
            - c101 * x1 * z1
            + c110 * x0 * z1
            + c111 * x1 * z1
        )
        Jq[comp, 2] = (
            -c000 * x0 * y0
            - c001 * x1 * y0
            - c010 * x0 * y1
            - c011 * x1 * y1
            + c100 * x0 * y0
            + c101 * x1 * y0
            + c110 * x0 * y1
            + c111 * x1 * y1
        )


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _cell_bscale(bx, by, bz, i, j, k):
    """Maximum |B| over the eight cell vertices."""
    bmax = 0.0
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                # float64: the squares of float32 values can under/overflow.
                b0 = np.float64(bx[i + dx, j + dy, k + dz])
                b1 = np.float64(by[i + dx, j + dy, k + dz])
                b2 = np.float64(bz[i + dx, j + dy, k + dz])
                bmax = max(bmax, np.sqrt(b0 * b0 + b1 * b1 + b2 * b2))
    return bmax


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _cell_is_finite(bx, by, bz, i, j, k):
    """True if all 24 vertex values of the cell are finite."""
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                if not (
                    np.isfinite(bx[i + dx, j + dy, k + dz])
                    and np.isfinite(by[i + dx, j + dy, k + dz])
                    and np.isfinite(bz[i + dx, j + dy, k + dz])
                ):
                    return False
    return True


# ============================================================
# 3. Candidate cells
# ============================================================


# The scan is a single pass over the grid that sets one bit per candidate cell
# in a mask (1 bit per cell, e.g. 134 MB for 1024^3), followed by a cheap pass
# over the mask that lists the candidates.  Along the contiguous axis, the
# min/max of each component over the 2x2 block of nodes in the other two
# directions is computed once per node and shared by the two cells that use it;
# these contiguous row loops allow the compiler to optimise memory access.
# by and bz are only read for rows in which some cell passes the bx test.
# Cells touching non-finite vertices are not included in the candidate list.

_POPCOUNT8 = np.array([bin(v).count("1") for v in range(256)], dtype=np.int64)


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH, inline="always")
def _min4(a, b, c, d):
    return min(min(a, b), min(c, d))


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH, inline="always")
def _max4(a, b, c, d):
    return max(max(a, b), max(c, d))


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _mark_candidates_f(bx, by, bz, mask):
    """Fortran layout: parallel over z layers k, rows along x.

    Sets bit ``j*(nx-1) + i`` of ``mask[k]`` for every candidate cell (i, j, k).
    """
    nx, ny, nz = bx.shape
    for k in prange(nz - 1):
        mn = np.empty((3, nx))
        mx = np.empty((3, nx))
        okx = np.empty(nx - 1, dtype=np.bool_)
        for j in range(ny - 1):
            for i in range(nx):
                a, b = bx[i, j, k], bx[i, j + 1, k]
                c, d = bx[i, j, k + 1], bx[i, j + 1, k + 1]
                mn[0, i] = _min4(a, b, c, d)
                mx[0, i] = _max4(a, b, c, d)
            anyx = False
            for i in range(nx - 1):
                okx[i] = (
                    min(mn[0, i], mn[0, i + 1]) <= 0.0 <= max(mx[0, i], mx[0, i + 1])
                )
                anyx |= okx[i]
            if not anyx:
                continue
            for i in range(nx):
                a, b = by[i, j, k], by[i, j + 1, k]
                c, d = by[i, j, k + 1], by[i, j + 1, k + 1]
                mn[1, i] = _min4(a, b, c, d)
                mx[1, i] = _max4(a, b, c, d)
                a, b = bz[i, j, k], bz[i, j + 1, k]
                c, d = bz[i, j, k + 1], bz[i, j + 1, k + 1]
                mn[2, i] = _min4(a, b, c, d)
                mx[2, i] = _max4(a, b, c, d)
            base = j * (nx - 1)
            for i in range(nx - 1):
                if (
                    okx[i]
                    and min(mn[1, i], mn[1, i + 1])
                    <= 0.0
                    <= max(mx[1, i], mx[1, i + 1])
                    and min(mn[2, i], mn[2, i + 1])
                    <= 0.0
                    <= max(mx[2, i], mx[2, i + 1])
                    and _cell_is_finite(bx, by, bz, i, j, k)
                ):
                    bit = base + i
                    mask[k, bit >> 3] |= np.uint8(1 << (bit & 7))


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _mark_candidates_c(bx, by, bz, mask):
    """C layout: parallel over x layers i, rows along z.

    Sets bit ``j*(nz-1) + k`` of ``mask[i]`` for every candidate cell (i, j, k).
    """
    nx, ny, nz = bx.shape
    for i in prange(nx - 1):
        mn = np.empty((3, nz))
        mx = np.empty((3, nz))
        okx = np.empty(nz - 1, dtype=np.bool_)
        for j in range(ny - 1):
            for k in range(nz):
                a, b = bx[i, j, k], bx[i + 1, j, k]
                c, d = bx[i, j + 1, k], bx[i + 1, j + 1, k]
                mn[0, k] = _min4(a, b, c, d)
                mx[0, k] = _max4(a, b, c, d)
            anyx = False
            for k in range(nz - 1):
                okx[k] = (
                    min(mn[0, k], mn[0, k + 1]) <= 0.0 <= max(mx[0, k], mx[0, k + 1])
                )
                anyx |= okx[k]
            if not anyx:
                continue
            for k in range(nz):
                a, b = by[i, j, k], by[i + 1, j, k]
                c, d = by[i, j + 1, k], by[i + 1, j + 1, k]
                mn[1, k] = _min4(a, b, c, d)
                mx[1, k] = _max4(a, b, c, d)
                a, b = bz[i, j, k], bz[i + 1, j, k]
                c, d = bz[i, j + 1, k], bz[i + 1, j + 1, k]
                mn[2, k] = _min4(a, b, c, d)
                mx[2, k] = _max4(a, b, c, d)
            base = j * (nz - 1)
            for k in range(nz - 1):
                if (
                    okx[k]
                    and min(mn[1, k], mn[1, k + 1])
                    <= 0.0
                    <= max(mx[1, k], mx[1, k + 1])
                    and min(mn[2, k], mn[2, k + 1])
                    <= 0.0
                    <= max(mx[2, k], mx[2, k + 1])
                    and _cell_is_finite(bx, by, bz, i, j, k)
                ):
                    bit = base + k
                    mask[i, bit >> 3] |= np.uint8(1 << (bit & 7))


@njit(parallel=True, cache=NUMBA_CACHE)
def _mask_counts(mask):
    counts = np.zeros(mask.shape[0], dtype=np.int64)
    for o in prange(mask.shape[0]):
        c = 0
        for w in range(mask.shape[1]):
            c += _POPCOUNT8[mask[o, w]]
        counts[o] = c
    return counts


@njit(parallel=True, cache=NUMBA_CACHE)
def _mask_to_cells(mask, n_inner, offsets, out, c_layout):
    """List the cells marked in ``mask`` (see _mark_candidates_f/_c)."""
    for o in prange(mask.shape[0]):
        pos = offsets[o]
        for w in range(mask.shape[1]):
            v = mask[o, w]
            if v == 0:
                continue
            for bit in range(8):
                if (v >> bit) & 1:
                    b = w * 8 + bit
                    inner = b % n_inner
                    j = b // n_inner
                    if c_layout:
                        out[pos, 0] = o
                        out[pos, 2] = inner
                    else:
                        out[pos, 0] = inner
                        out[pos, 2] = o
                    out[pos, 1] = j
                    pos += 1


def _get_candidate_cells(bx, by, bz):
    """Return sign-change candidate cells and their count per z layer.

    A cell is a candidate when all 24 field values at its 8 vertices are
    finite and each component changes sign (or vanishes) over the vertices.
    The mask uses approximately one bit per cell; output order is independent
    of the arrays' memory layout.

    Returns
    -------
    candidates : ndarray, shape (Nc, 3), int64
        Lower-corner indices (i, j, k), ordered by k, then j, then i,
        independently of the memory layout of the input.
    counts : ndarray, shape (nz-1,), int64
        Number of candidates per z layer.
    """
    nx, ny, nz = bx.shape
    c_layout = _is_c_layout(bx)
    if c_layout:
        n_outer, n_inner, kernel = nx - 1, nz - 1, _mark_candidates_c
    else:
        n_outer, n_inner, kernel = nz - 1, nx - 1, _mark_candidates_f
    mask = np.zeros((n_outer, (n_inner * (ny - 1) + 7) // 8), dtype=np.uint8)
    kernel(bx, by, bz, mask)
    per_outer = _mask_counts(mask)
    offsets = np.zeros_like(per_outer)
    if per_outer.size > 1:
        offsets[1:] = np.cumsum(per_outer[:-1])
    candidates = np.empty((int(per_outer.sum()), 3), dtype=INDEX_DTYPE)
    _mask_to_cells(mask, n_inner, offsets, candidates, c_layout)
    if c_layout:
        order = np.lexsort((candidates[:, 0], candidates[:, 1], candidates[:, 2]))
        candidates = candidates[order]
        counts = np.bincount(candidates[:, 2], minlength=nz - 1).astype(np.int64)
    else:
        counts = per_outer
    return candidates, counts


# ============================================================
# 4. Exact exclusion by Bernstein subdivision
# ============================================================


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _subbox_component_may_vanish(a, i, j, k, q0, q1, q2, h, eps):
    lo = np.inf
    hi = -np.inf
    for c in range(8):
        v = _trilinear_scalar(
            a,
            i,
            j,
            k,
            q0 + h * (c & 1),
            q1 + h * ((c >> 1) & 1),
            q2 + h * ((c >> 2) & 1),
        )
        lo = min(lo, v)
        hi = max(hi, v)
    return lo <= eps and hi >= -eps


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _cell_may_contain_root(bx, by, bz, i, j, k, max_depth, eps):
    """False only if no point of the cell can have |B_c| <= eps for every c.

    Depth-first bisection with an explicit stack (Numba caching does not
    support recursive functions reliably).  Each stack entry is a sub-box
    (q0, q1, q2, h, depth) with lower corner q and edge length h.
    """
    cap = 7 * max_depth + 8
    stack = np.empty((cap, 5), dtype=WORK_DTYPE)
    stack[0, 0] = 0.0
    stack[0, 1] = 0.0
    stack[0, 2] = 0.0
    stack[0, 3] = 1.0
    stack[0, 4] = 0.0
    top = 1
    while top > 0:
        top -= 1
        q0 = stack[top, 0]
        q1 = stack[top, 1]
        q2 = stack[top, 2]
        h = stack[top, 3]
        depth = int(stack[top, 4])
        if not _subbox_component_may_vanish(bx, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(by, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(bz, i, j, k, q0, q1, q2, h, eps):
            continue
        if depth >= max_depth:
            return True
        hh = 0.5 * h
        for c in range(8):
            stack[top, 0] = q0 + hh * (c & 1)
            stack[top, 1] = q1 + hh * ((c >> 1) & 1)
            stack[top, 2] = q2 + hh * ((c >> 2) & 1)
            stack[top, 3] = hh
            stack[top, 4] = depth + 1
            top += 1
    return False


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _exclusion_filter(bx, by, bz, candidates, depth, b_tol_abs, b_tol_rel):
    """Boolean mask of candidates that may contain a root.

    The margin eps equals the Newton acceptance tolerance of the cell, so a
    cell is excluded only if no point in it could be accepted as a null.
    """
    n = candidates.shape[0]
    keep = np.zeros(n, dtype=np.bool_)
    for m in prange(n):
        i = candidates[m, 0]
        j = candidates[m, 1]
        k = candidates[m, 2]
        eps = b_tol_abs + b_tol_rel * _cell_bscale(bx, by, bz, i, j, k)
        keep[m] = _cell_may_contain_root(bx, by, bz, i, j, k, depth, eps)
    return keep


# ============================================================
# 5. Newton refinement
# ============================================================


# Rounding error of the interpolated field, relative to the field of the cell,
# allowed for in the position of a root on the boundary of the cell.
FIELD_ROUNDING = 64.0 * np.finfo(np.float64).eps


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _clamp_root_to_cell(q0, q1, q2, B, Jq, bscale):
    """Last Newton step of a root, and check that it is in the closed cell.

    Returns inside, q0, q1, q2.  Rounding of the field displaces a root by up to
    ``FIELD_ROUNDING * bscale * ||Jq^-1||``, so that a null on a face can be
    found slightly outside from both cells: it is moved to the face.  A root
    farther away is not in this cell.  B and Jq are the field and its Jacobian
    at q.
    """
    inside = min(q0, q1, q2) >= 0.0 and max(q0, q1, q2) <= 1.0
    if inside and B[0] ** 2 + B[1] ** 2 + B[2] ** 2 <= (FIELD_ROUNDING * bscale) ** 2:
        return True, q0, q1, q2
    ok, d0, d1, d2, det = _solve_3x3_scalars(Jq, B, 0.0, 0.0)
    if ok:
        # Newton stops at the tolerance of |B|, which can be on the other side of
        # a face: one more step, to rounding.
        q0, q1, q2 = q0 - d0, q1 - d1, q2 - d2
        if min(q0, q1, q2) >= 0.0 and max(q0, q1, q2) <= 1.0:
            return True, q0, q1, q2
        adj2 = 0.0
        for r in range(3):
            r1, r2 = (r + 1) % 3, (r + 2) % 3
            for c in range(3):
                c1, c2 = (c + 1) % 3, (c + 2) % 3
                adj2 += (Jq[r1, c1] * Jq[r2, c2] - Jq[r1, c2] * Jq[r2, c1]) ** 2
        error = FIELD_ROUNDING * (1.0 + bscale * np.sqrt(adj2) / np.abs(det))
        if min(q0, q1, q2) < -error or max(q0, q1, q2) > 1.0 + error:
            return False, q0, q1, q2
    return True, min(1.0, max(0.0, q0)), min(1.0, max(0.0, q1)), min(1.0, max(0.0, q2))


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _refine_null_in_cell_from_start(
    bx,
    by,
    bz,
    x,
    y,
    z,
    i,
    j,
    k,
    q0_start,
    q1_start,
    q2_start,
    max_iter,
    b_tol_eff,
    bscale,
    q_tol,
    det_tol_abs,
    det_tol_rel,
    B,
    Jq,
    Jphys,
    Btrial,
    Jtrial,
):
    """Newton refinement from one start with a residual-decreasing line search.

    Returns ok, x, y, z, qx, qy, qz, |B|.  On success Jphys holds dB/dx.
    """
    q0 = q0_start
    q1 = q1_start
    q2 = q2_start
    success = False
    bnorm = 1.0e99
    rhs = np.empty(3, dtype=WORK_DTYPE)

    for it in range(max_iter + 1):
        _trilinear_value_and_jac_cell(bx, by, bz, i, j, k, q0, q1, q2, B, Jq)
        bnorm = np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2])

        if bnorm <= b_tol_eff:
            success = True
            break
        if it == max_iter:
            break

        rhs[0] = -B[0]
        rhs[1] = -B[1]
        rhs[2] = -B[2]
        ok, dq0, dq1, dq2, _det = _solve_3x3_scalars(Jq, rhs, det_tol_abs, det_tol_rel)
        if not ok:
            break

        # Damped step: accept only if it stays in the (tolerated) cell box and
        # strictly reduces |B|.  The Newton direction is a descent direction
        # of |B|^2, so a small enough damping normally succeeds.
        damp = 1.0
        accepted = False
        for _d in range(10):
            qnew0 = q0 + damp * dq0
            qnew1 = q1 + damp * dq1
            qnew2 = q2 + damp * dq2
            if (
                -q_tol <= qnew0 <= 1.0 + q_tol
                and -q_tol <= qnew1 <= 1.0 + q_tol
                and -q_tol <= qnew2 <= 1.0 + q_tol
            ):
                _trilinear_value_and_jac_cell(
                    bx, by, bz, i, j, k, qnew0, qnew1, qnew2, Btrial, Jtrial
                )
                btrial = np.sqrt(
                    Btrial[0] * Btrial[0]
                    + Btrial[1] * Btrial[1]
                    + Btrial[2] * Btrial[2]
                )
                if btrial < bnorm:
                    q0, q1, q2 = qnew0, qnew1, qnew2
                    accepted = True
                    break
            damp *= 0.5

        if not accepted:
            break

    if not success:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, bnorm

    # Report the root inside the closed cell and re-check it there.
    inside, qx, qy, qz = _clamp_root_to_cell(q0, q1, q2, B, Jq, bscale)
    if not inside:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, bnorm
    _trilinear_value_and_jac_cell(bx, by, bz, i, j, k, qx, qy, qz, B, Jq)
    bnorm = np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2])
    if bnorm > b_tol_eff:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, bnorm

    dx = x[i + 1] - x[i]
    dy = y[j + 1] - y[j]
    dz = z[k + 1] - z[k]
    for comp in range(3):
        Jphys[comp, 0] = Jq[comp, 0] / dx
        Jphys[comp, 1] = Jq[comp, 1] / dy
        Jphys[comp, 2] = Jq[comp, 2] / dz

    return True, x[i] + qx * dx, y[j] + qy * dy, z[k] + qz * dz, qx, qy, qz, bnorm


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _root_is_new_in_cell(base, nroots, qx, qy, qz, null_q, tol):
    for r in range(nroots):
        idx = base + r
        dq0 = qx - null_q[idx, 0]
        dq1 = qy - null_q[idx, 1]
        dq2 = qz - null_q[idx, 2]
        if np.sqrt(dq0 * dq0 + dq1 * dq1 + dq2 * dq2) <= tol:
            return False
    return True


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _surviving_leaf_centres(bx, by, bz, i, j, k, max_depth, eps, out):
    """Centres of the depth-``max_depth`` sub-boxes that pass the exclusion test.

    Every root of the cell lies in one of these leaves, so they are good extra
    Newton starts, in particular for roots close to a cell face that the fixed
    27-point pattern may not reach.  Writes at most ``out.shape[0]`` centres
    into ``out`` and returns how many were written.
    """
    cap = 7 * max_depth + 8
    stack = np.empty((cap, 5), dtype=WORK_DTYPE)
    stack[0, 0] = 0.0
    stack[0, 1] = 0.0
    stack[0, 2] = 0.0
    stack[0, 3] = 1.0
    stack[0, 4] = 0.0
    top = 1
    nout = 0
    while top > 0 and nout < out.shape[0]:
        top -= 1
        q0 = stack[top, 0]
        q1 = stack[top, 1]
        q2 = stack[top, 2]
        h = stack[top, 3]
        depth = int(stack[top, 4])
        if not _subbox_component_may_vanish(bx, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(by, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(bz, i, j, k, q0, q1, q2, h, eps):
            continue
        if depth >= max_depth:
            out[nout, 0] = q0 + 0.5 * h
            out[nout, 1] = q1 + 0.5 * h
            out[nout, 2] = q2 + 0.5 * h
            nout += 1
            continue
        hh = 0.5 * h
        for c in range(8):
            stack[top, 0] = q0 + hh * (c & 1)
            stack[top, 1] = q1 + hh * ((c >> 1) & 1)
            stack[top, 2] = q2 + hh * ((c >> 2) & 1)
            stack[top, 3] = hh
            stack[top, 4] = depth + 1
            top += 1
    return nout


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _newton_free(bx, by, bz, i, j, k, q0, q1, q2, eps, max_iter, B, Jq):
    """Plain Newton on the cell polynomial, not restricted to the cell.

    Used inside a box where the Krawczyk test has shown a unique root, so no
    safeguards are needed.  Returns ok, q0, q1, q2.
    """
    for _ in range(max_iter + 1):
        _trilinear_value_and_jac_cell(bx, by, bz, i, j, k, q0, q1, q2, B, Jq)
        if np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) <= eps:
            return True, q0, q1, q2
        B[0] = -B[0]
        B[1] = -B[1]
        B[2] = -B[2]
        ok, d0, d1, d2, _det = _solve_3x3_scalars(Jq, B, 0.0, 0.0)
        if not ok:
            return False, q0, q1, q2
        q0 += d0
        q1 += d1
        q2 += d2
    return False, q0, q1, q2


# |det J| <= this * ||J||_F^3 makes the Krawczyk test inconclusive.
KRAWCZYK_DET_TOL_REL = 1.0e-14


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _krawczyk(bx, by, bz, i, j, k, c0, c1, c2, w0, w1, w2, B, Jq, Ainv):
    """Krawczyk test on the box of centre c and half-widths w (cell q units).

    Returns 0 if the box holds no root, 1 if it holds exactly one, and 2 if
    the test is inconclusive.  The Krawczyk operator is
    K = p + (I - A J(box)) (box - c) with p = c - A B(c), A = J(c)^-1; K
    inside the box implies a unique root, K disjoint from it implies none.
    The entries of A J(q) are multilinear in q, so their extremes over the
    box are attained at its corners and the enclosure is exact in exact
    arithmetic.  Here it is evaluated in ordinary floating point, without
    directed rounding.
    """
    _trilinear_value_and_jac_cell(bx, by, bz, i, j, k, c0, c1, c2, B, Jq)
    a00, a01, a02 = Jq[0, 0], Jq[0, 1], Jq[0, 2]
    a10, a11, a12 = Jq[1, 0], Jq[1, 1], Jq[1, 2]
    a20, a21, a22 = Jq[2, 0], Jq[2, 1], Jq[2, 2]
    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    fro2 = (
        a00 * a00
        + a01 * a01
        + a02 * a02
        + a10 * a10
        + a11 * a11
        + a12 * a12
        + a20 * a20
        + a21 * a21
        + a22 * a22
    )
    # A determinant at rounding level has no reliable sign or inverse, and the
    # test could then "prove" that a line null does not exist.
    if not (np.abs(det) > KRAWCZYK_DET_TOL_REL * fro2 * np.sqrt(fro2)):
        return 2
    if not np.isfinite(det):
        return 2
    inv = 1.0 / det
    Ainv[0, 0] = (a11 * a22 - a12 * a21) * inv
    Ainv[0, 1] = (a02 * a21 - a01 * a22) * inv
    Ainv[0, 2] = (a01 * a12 - a02 * a11) * inv
    Ainv[1, 0] = (a12 * a20 - a10 * a22) * inv
    Ainv[1, 1] = (a00 * a22 - a02 * a20) * inv
    Ainv[1, 2] = (a02 * a10 - a00 * a12) * inv
    Ainv[2, 0] = (a10 * a21 - a11 * a20) * inv
    Ainv[2, 1] = (a01 * a20 - a00 * a21) * inv
    Ainv[2, 2] = (a00 * a11 - a01 * a10) * inv
    p0 = c0 - (Ainv[0, 0] * B[0] + Ainv[0, 1] * B[1] + Ainv[0, 2] * B[2])
    p1 = c1 - (Ainv[1, 0] * B[0] + Ainv[1, 1] * B[1] + Ainv[1, 2] * B[2])
    p2 = c2 - (Ainv[2, 0] * B[0] + Ainv[2, 1] * B[1] + Ainv[2, 2] * B[2])

    # Largest |I - A J| entry over the 8 corners, weighted by the half-widths.
    m00 = m01 = m02 = m10 = m11 = m12 = m20 = m21 = m22 = 0.0
    for c in range(8):
        _trilinear_value_and_jac_cell(
            bx,
            by,
            bz,
            i,
            j,
            k,
            c0 + w0 * (2 * (c & 1) - 1),
            c1 + w1 * (2 * ((c >> 1) & 1) - 1),
            c2 + w2 * (2 * ((c >> 2) & 1) - 1),
            B,
            Jq,
        )
        for r in range(3):
            e0 = Ainv[r, 0] * Jq[0, 0] + Ainv[r, 1] * Jq[1, 0] + Ainv[r, 2] * Jq[2, 0]
            e1 = Ainv[r, 0] * Jq[0, 1] + Ainv[r, 1] * Jq[1, 1] + Ainv[r, 2] * Jq[2, 1]
            e2 = Ainv[r, 0] * Jq[0, 2] + Ainv[r, 1] * Jq[1, 2] + Ainv[r, 2] * Jq[2, 2]
            if r == 0:
                m00 = max(m00, abs(1.0 - e0))
                m01 = max(m01, abs(e1))
                m02 = max(m02, abs(e2))
            elif r == 1:
                m10 = max(m10, abs(e0))
                m11 = max(m11, abs(1.0 - e1))
                m12 = max(m12, abs(e2))
            else:
                m20 = max(m20, abs(e0))
                m21 = max(m21, abs(e1))
                m22 = max(m22, abs(1.0 - e2))
    r0 = m00 * w0 + m01 * w1 + m02 * w2
    r1 = m10 * w0 + m11 * w1 + m12 * w2
    r2 = m20 * w0 + m21 * w1 + m22 * w2
    if not (np.isfinite(r0) and np.isfinite(r1) and np.isfinite(r2)):
        return 2

    if (
        p0 - r0 > c0 + w0
        or p0 + r0 < c0 - w0
        or p1 - r1 > c1 + w1
        or p1 + r1 < c1 - w1
        or p2 - r2 > c2 + w2
        or p2 + r2 < c2 - w2
    ):
        return 0
    if (
        p0 - r0 > c0 - w0
        and p0 + r0 < c0 + w0
        and p1 - r1 > c1 - w1
        and p1 + r1 < c1 + w1
        and p2 - r2 > c2 - w2
        and p2 + r2 < c2 + w2
    ):
        return 1
    return 2


# Sub-boxes are tested inflated by this fraction of their edge on each side,
# so that a root on a shared face is interior to the tested box.
CERTIFY_INFLATION = 1.0 / 16.0

# Sub-boxes visited per cell before the verification gives up and counts the
# cell as uncertified.  Smooth fields need up to a few hundred and white
# noise up to about 2000; line and sheet nulls reach this limit, and so can
# three nulls closer than about 0.003 cells at a large certify_depth.
CERTIFY_MAX_BOXES = 5_000


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _certify_cell(
    bx,
    by,
    bz,
    i,
    j,
    k,
    max_depth,
    eps,
    bscale,
    max_iter,
    null_q,
    base,
    nroots,
    new_q,
    B,
    Jq,
    Ainv,
):
    """Account for every root of the cell by subdivision.

    Each sub-box is (a) excluded by the Bernstein test, (b) excluded by the
    Krawczyk test, (c) shown by the Krawczyk test to hold exactly one root,
    which is then either already known or found by Newton, or (d) split.
    Sub-boxes still inconclusive at ``max_depth`` are counted as unresolved;
    they occur near degenerate nulls and near-coincident pairs.

    Known roots are ``null_q[base:base+nroots]``.  New roots (cell q units) are
    written to ``new_q``.
    Returns (number of new roots, number of unresolved sub-boxes).
    """
    cap = 7 * max_depth + 8
    stack = np.empty((cap, 5), dtype=WORK_DTYPE)
    stack[0, 0] = 0.0
    stack[0, 1] = 0.0
    stack[0, 2] = 0.0
    stack[0, 3] = 1.0
    stack[0, 4] = 0.0
    top = 1
    nnew = 0
    unresolved = 0
    nboxes = 0
    while top > 0:
        nboxes += 1
        if nboxes > CERTIFY_MAX_BOXES:
            return nnew, unresolved + top
        top -= 1
        q0 = stack[top, 0]
        q1 = stack[top, 1]
        q2 = stack[top, 2]
        h = stack[top, 3]
        depth = int(stack[top, 4])
        if not _subbox_component_may_vanish(bx, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(by, i, j, k, q0, q1, q2, h, eps):
            continue
        if not _subbox_component_may_vanish(bz, i, j, k, q0, q1, q2, h, eps):
            continue

        c0 = q0 + 0.5 * h
        c1 = q1 + 0.5 * h
        c2 = q2 + 0.5 * h
        w = h * (0.5 + CERTIFY_INFLATION)
        verdict = _krawczyk(bx, by, bz, i, j, k, c0, c1, c2, w, w, w, B, Jq, Ainv)
        if verdict == 0:
            continue
        if verdict == 2:
            # A box next to a known root is often undecided at every depth:
            # the root sits just outside it (or on its edge), so K overlaps
            # the box.  Test instead a box centred on the root that covers
            # this one: if it has a unique root, that is the known one, and
            # this box holds no other.  Centred on the root, the test only
            # needs ||I - A J|| < 1 instead of a margin to the box faces.
            for r in range(nroots + nnew):
                if r < nroots:
                    d0 = null_q[base + r, 0]
                    d1 = null_q[base + r, 1]
                    d2 = null_q[base + r, 2]
                else:
                    d0 = new_q[r - nroots, 0]
                    d1 = new_q[r - nroots, 1]
                    d2 = new_q[r - nroots, 2]
                if abs(d0 - c0) > 2 * w or abs(d1 - c1) > 2 * w or abs(d2 - c2) > 2 * w:
                    continue
                f = 1.0 + CERTIFY_INFLATION
                hull = _krawczyk(
                    bx,
                    by,
                    bz,
                    i,
                    j,
                    k,
                    d0,
                    d1,
                    d2,
                    f * (abs(c0 - d0) + w),
                    f * (abs(c1 - d1) + w),
                    f * (abs(c2 - d2) + w),
                    B,
                    Jq,
                    Ainv,
                )
                if hull == 1:
                    verdict = 0
                    break
            if verdict == 0:
                continue
        if verdict == 1:
            # The unique root of the inflated box: known already?
            known = False
            for r in range(nroots + nnew):
                if r < nroots:
                    d0 = null_q[base + r, 0]
                    d1 = null_q[base + r, 1]
                    d2 = null_q[base + r, 2]
                else:
                    d0 = new_q[r - nroots, 0]
                    d1 = new_q[r - nroots, 1]
                    d2 = new_q[r - nroots, 2]
                if abs(d0 - c0) <= w and abs(d1 - c1) <= w and abs(d2 - c2) <= w:
                    known = True
                    break
            if known:
                continue
            ok, r0, r1, r2 = _newton_free(
                bx, by, bz, i, j, k, c0, c1, c2, eps, max_iter, B, Jq
            )
            if ok and abs(r0 - c0) <= w and abs(r1 - c1) <= w and abs(r2 - c2) <= w:
                # Keep it only if it lies in this (closed) cell; a root in the
                # inflation margin outside the cell belongs to a neighbour.
                inside, r0, r1, r2 = _clamp_root_to_cell(r0, r1, r2, B, Jq, bscale)
                if inside and nnew < new_q.shape[0]:
                    new_q[nnew, 0] = r0
                    new_q[nnew, 1] = r1
                    new_q[nnew, 2] = r2
                    nnew += 1
                continue
            # Newton failed despite the proof (rounding): fall through, split.
        if depth >= max_depth:
            unresolved += 1
            continue
        hh = 0.5 * h
        for c in range(8):
            stack[top, 0] = q0 + hh * (c & 1)
            stack[top, 1] = q1 + hh * ((c >> 1) & 1)
            stack[top, 2] = q2 + hh * ((c >> 2) & 1)
            stack[top, 3] = hh
            stack[top, 4] = depth + 1
            top += 1
    return nnew, unresolved


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _refine_candidates(
    bx,
    by,
    bz,
    x,
    y,
    z,
    candidates,
    max_iter,
    b_tol_abs,
    b_tol_rel,
    q_tol,
    det_tol_abs,
    det_tol_rel,
    seed_depth,
    max_seeds,
    certify_depth,
    max_roots_per_cell,
    root_duplicate_q_tol,
):
    """Multi-start Newton in every candidate cell.

    Starts: the fixed 27-point pattern, then (if ``seed_depth > 0``) the
    centres of up to ``max_seeds`` surviving sub-boxes of the exclusion test.
    If ``certify_depth > 0``, ``_certify_cell`` then accounts for every root
    of the cell and adds those the starts missed.

    Output storage is n_candidates * max_roots_per_cell slots; slot
    ``m*max_roots_per_cell + r`` holds root r of candidate m.
    """
    n = candidates.shape[0]
    nslots = n * max_roots_per_cell

    found_mask = np.zeros(nslots, dtype=np.bool_)
    null_pos = np.full((nslots, 3), np.nan, dtype=WORK_DTYPE)
    null_q = np.full((nslots, 3), np.nan, dtype=WORK_DTYPE)
    bnorms = np.full(nslots, np.nan, dtype=WORK_DTYPE)
    jacs = np.full((nslots, 3, 3), np.nan, dtype=WORK_DTYPE)
    cand_nroots = np.zeros(n, dtype=np.int32)
    cand_attempts = np.zeros(n, dtype=np.int32)
    cand_overflow = np.zeros(n, dtype=np.bool_)
    cand_unresolved = np.zeros(n, dtype=np.int32)
    cand_zero = np.zeros(n, dtype=np.bool_)

    for m in prange(n):
        i = candidates[m, 0]
        j = candidates[m, 1]
        k = candidates[m, 2]
        base = m * max_roots_per_cell
        # Cells with a NaN/Inf vertex are skipped: an infinite vertex would make
        # the relative tolerance infinite and accept any point.  The field is not
        # validated globally, so this check only costs 24 reads per refined cell.
        if not _cell_is_finite(bx, by, bz, i, j, k):
            continue
        bscale = _cell_bscale(bx, by, bz, i, j, k)
        if bscale == 0.0:
            # B = 0 in the whole cell: every point is a root and subdivision
            # would never end.
            cand_zero[m] = True
            continue
        b_tol_eff = b_tol_abs + b_tol_rel * bscale

        B = np.empty(3, dtype=WORK_DTYPE)
        Jq = np.empty((3, 3), dtype=WORK_DTYPE)
        Jp = np.empty((3, 3), dtype=WORK_DTYPE)
        Bt = np.empty(3, dtype=WORK_DTYPE)
        Jt = np.empty((3, 3), dtype=WORK_DTYPE)

        starts = np.empty(
            (NEWTON_STARTS_PER_CANDIDATE + max_seeds, 3), dtype=WORK_DTYPE
        )
        for s in range(NEWTON_STARTS_PER_CANDIDATE):
            q0, q1, q2 = _start_q(s)
            starts[s, 0] = q0
            starts[s, 1] = q1
            starts[s, 2] = q2
        nstarts = NEWTON_STARTS_PER_CANDIDATE
        if seed_depth > 0 and max_seeds > 0:
            nstarts += _surviving_leaf_centres(
                bx,
                by,
                bz,
                i,
                j,
                k,
                seed_depth,
                b_tol_eff,
                starts[NEWTON_STARTS_PER_CANDIDATE:],
            )
        cand_attempts[m] = nstarts

        nroots = 0
        for s in range(nstarts):
            ok, xn, yn, zn, qx, qy, qz, bn = _refine_null_in_cell_from_start(
                bx,
                by,
                bz,
                x,
                y,
                z,
                i,
                j,
                k,
                starts[s, 0],
                starts[s, 1],
                starts[s, 2],
                max_iter,
                b_tol_eff,
                bscale,
                q_tol,
                det_tol_abs,
                det_tol_rel,
                B,
                Jq,
                Jp,
                Bt,
                Jt,
            )
            if not ok:
                continue
            if not _root_is_new_in_cell(
                base, nroots, qx, qy, qz, null_q, root_duplicate_q_tol
            ):
                continue
            if nroots >= max_roots_per_cell:
                cand_overflow[m] = True
                continue
            slot = base + nroots
            found_mask[slot] = True
            null_pos[slot, 0] = xn
            null_pos[slot, 1] = yn
            null_pos[slot, 2] = zn
            null_q[slot, 0] = qx
            null_q[slot, 1] = qy
            null_q[slot, 2] = qz
            bnorms[slot] = bn
            for a in range(3):
                for b in range(3):
                    jacs[slot, a, b] = Jp[a, b]
            nroots += 1

        if certify_depth > 0:
            Ainv = np.empty((3, 3), dtype=WORK_DTYPE)
            # One extra slot, so that a root beyond the cap is seen as overflow.
            new_q = np.empty((max_roots_per_cell + 1, 3), dtype=WORK_DTYPE)
            nnew, cand_unresolved[m] = _certify_cell(
                bx,
                by,
                bz,
                i,
                j,
                k,
                certify_depth,
                b_tol_eff,
                bscale,
                max_iter,
                null_q,
                base,
                nroots,
                new_q,
                B,
                Jq,
                Ainv,
            )
            for s in range(nnew):
                # Already a root: this only computes the physical Jacobian.
                ok, xn, yn, zn, qx, qy, qz, bn = _refine_null_in_cell_from_start(
                    bx,
                    by,
                    bz,
                    x,
                    y,
                    z,
                    i,
                    j,
                    k,
                    new_q[s, 0],
                    new_q[s, 1],
                    new_q[s, 2],
                    max_iter,
                    b_tol_eff,
                    bscale,
                    q_tol,
                    det_tol_abs,
                    det_tol_rel,
                    B,
                    Jq,
                    Jp,
                    Bt,
                    Jt,
                )
                # The verification proved this root distinct from the known
                # ones: if it cannot be stored as such, the cell is not
                # verified.
                if not ok or not _root_is_new_in_cell(
                    base, nroots, qx, qy, qz, null_q, root_duplicate_q_tol
                ):
                    cand_unresolved[m] += 1
                    continue
                if nroots >= max_roots_per_cell:
                    cand_overflow[m] = True
                    continue
                slot = base + nroots
                found_mask[slot] = True
                null_pos[slot, 0] = xn
                null_pos[slot, 1] = yn
                null_pos[slot, 2] = zn
                null_q[slot, 0] = qx
                null_q[slot, 1] = qy
                null_q[slot, 2] = qz
                bnorms[slot] = bn
                for a in range(3):
                    for b in range(3):
                        jacs[slot, a, b] = Jp[a, b]
                nroots += 1
        cand_nroots[m] = nroots

    return (
        found_mask,
        null_pos,
        null_q,
        bnorms,
        jacs,
        cand_nroots,
        cand_attempts,
        cand_overflow,
        cand_unresolved,
        cand_zero,
    )


def _choose_parallel(refine_parallel, n_tasks, threshold):
    if isinstance(refine_parallel, str):
        m = refine_parallel.lower().strip()
        if m == "auto":
            return n_tasks >= threshold
        if m in ("true", "parallel", "yes", "1"):
            return True
        if m in ("false", "serial", "no", "0"):
            return False
        raise ValueError('refine_parallel must be True, False, or "auto".')
    return bool(refine_parallel)


def _refine_in_chunks(
    bx, by, bz, x, y, z, candidates, chunk_size, parallel, kernel_args
):
    """Run the Newton kernel chunk by chunk and keep only the found roots.

    Peak temporary memory is about ``1.2 kB * chunk_size * max_roots_per_cell/8``
    instead of growing with the total number of candidates.
    """
    certify_depth, max_roots_per_cell = kernel_args[-3:-1]
    n = len(candidates)
    pos, q, bnorm, jac, cell, verified = [], [], [], [], [], []
    n_with_root = 0
    n_attempts = 0
    n_overflow = 0
    n_uncertified = 0
    n_zero = 0
    nthreads = numba.get_num_threads()
    try:
        if not parallel:
            numba.set_num_threads(1)
        for start in range(0, n, chunk_size):
            chunk = np.ascontiguousarray(candidates[start : start + chunk_size])
            fm, p, qq, bn, jj, nroots, attempts, over, unres, zero = _refine_candidates(
                bx, by, bz, x, y, z, chunk, *kernel_args
            )
            pos.append(p[fm])
            q.append(qq[fm])
            bnorm.append(bn[fm])
            jac.append(jj[fm])
            cell.append(np.repeat(chunk, max_roots_per_cell, axis=0)[fm])
            complete = (unres == 0) & ~over & (certify_depth > 0)
            verified.append(np.repeat(complete, max_roots_per_cell)[fm])
            n_with_root += int(np.count_nonzero(nroots))
            n_attempts += int(attempts.sum())
            n_overflow += int(np.count_nonzero(over))
            n_uncertified += int(np.count_nonzero(unres))
            n_zero += int(np.count_nonzero(zero))
    finally:
        numba.set_num_threads(nthreads)

    if pos:
        return (
            np.concatenate(pos),
            np.concatenate(cell).astype(INDEX_DTYPE, copy=False),
            np.concatenate(q),
            np.concatenate(bnorm),
            np.concatenate(jac),
            np.concatenate(verified),
            n_with_root,
            n_attempts,
            n_overflow,
            n_uncertified,
            n_zero,
        )
    return (
        np.empty((0, 3)),
        np.empty((0, 3), dtype=INDEX_DTYPE),
        np.empty((0, 3)),
        np.empty(0),
        np.empty((0, 3, 3)),
        np.empty(0, dtype=bool),
        0,
        0,
        0,
        0,
        0,
    )


def _refine_blocks(blocks, cells, chunk_size, parallel, kernel_args):
    """``_refine_in_chunks`` for each block, with the cell indices of the grid.

    Also returns the block where each root was found.
    """
    parts = [
        _refine_in_chunks(*block[:6], c, chunk_size, parallel, kernel_args)
        for block, c in zip(blocks, cells, strict=True)
        if len(c) or block is blocks[0]
    ]
    used = [m for m, c in enumerate(cells) if len(c) or m == 0]
    source = np.repeat(used, [len(part[0]) for part in parts])
    if len(parts) == 1:
        return *parts[0], source
    arrays = [
        np.concatenate(v) for v in zip(*(part[:6] for part in parts), strict=True)
    ]
    arrays[1] = arrays[1] + np.array([block[6] for block in blocks])[source]
    totals = [sum(v) for v in zip(*(part[6:] for part in parts), strict=True)]
    return *arrays, *totals, source


# ============================================================
# 6. Duplicate removal
# ============================================================


def _local_h_for_cells(cell, x, y, z):
    """min(|dx|, |dy|, |dz|) of each cell given by its lower-corner indices."""
    cell = np.asarray(cell)
    if len(cell) == 0:
        return np.empty(0, dtype=float)
    dx = np.abs(np.diff(x))
    dy = np.abs(np.diff(y))
    dz = np.abs(np.diff(z))
    return np.minimum(np.minimum(dx[cell[:, 0]], dy[cell[:, 1]]), dz[cell[:, 2]])


def _det3_batch(jac):
    """det(J) for a batch with shape (N, 3, 3)."""
    jac = np.asarray(jac, dtype=float)
    if jac.ndim != 3 or jac.shape[0] == 0:
        return np.empty(0, dtype=float)
    return np.linalg.det(jac)


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _jacobian_conditioning(jac, cell, x, y, z):
    """Conditioning of Jq = dB/dq, the Jacobian per grid cell.

    Returns ``rcond = |det Jq| / (||Jq||_F ||adj Jq||_F)``, between 1/3 and 1
    times the ratio of the smallest to the largest singular value, and
    ``inv_norm = ||Jq^-1||_F``, so that a residual |B| corresponds to a position
    error of up to about ``inv_norm * |B|`` cells.
    """
    n = jac.shape[0]
    rcond = np.zeros(n)
    inv_norm = np.full(n, np.inf)
    for m in range(n):
        i, j, k = cell[m, 0], cell[m, 1], cell[m, 2]
        hx, hy, hz = x[i + 1] - x[i], y[j + 1] - y[j], z[k + 1] - z[k]
        a0, a1, a2 = jac[m, 0, 0] * hx, jac[m, 1, 0] * hx, jac[m, 2, 0] * hx
        b0, b1, b2 = jac[m, 0, 1] * hy, jac[m, 1, 1] * hy, jac[m, 2, 1] * hy
        c0, c1, c2 = jac[m, 0, 2] * hz, jac[m, 1, 2] * hz, jac[m, 2, 2] * hz
        # The rows of the adjugate are cross products of the columns.
        u0, u1, u2 = b1 * c2 - b2 * c1, b2 * c0 - b0 * c2, b0 * c1 - b1 * c0
        v0, v1, v2 = c1 * a2 - c2 * a1, c2 * a0 - c0 * a2, c0 * a1 - c1 * a0
        w0, w1, w2 = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        fro2 = a0 * a0 + a1 * a1 + a2 * a2 + b0 * b0 + b1 * b1 + b2 * b2
        fro2 += c0 * c0 + c1 * c1 + c2 * c2
        adj2 = u0 * u0 + u1 * u1 + u2 * u2 + v0 * v0 + v1 * v1 + v2 * v2
        adj2 += w0 * w0 + w1 * w1 + w2 * w2
        det = np.abs(a0 * u0 + a1 * u1 + a2 * u2)
        if det > 0.0:
            inv_norm[m] = np.sqrt(adj2) / det
            rcond[m] = 1.0 / (np.sqrt(fro2) * inv_norm[m])
    return rcond, inv_norm


def _periodic_tree(points, period, subset=slice(None)):
    """cKDTree of ``points`` with the minimum-image metric on periodic axes.

    ``period`` has one entry per axis, 0 for a non-periodic one; coordinates
    along periodic axes must start at 0.  Returns the tree, built from
    ``points[subset]``, and all points as it needs them for queries.
    """
    if not np.any(period):
        return cKDTree(points[subset]), points
    wrapped = points.copy()
    for ax in np.flatnonzero(period):
        wrapped[:, ax] %= period[ax]
        wrapped[wrapped[:, ax] >= period[ax], ax] = 0.0  # rounding of x % L
    return cKDTree(wrapped[subset], boxsize=period), wrapped


def _minimum_image(delta, period):
    """Separation vectors ``delta`` (N, 3) to the nearest periodic image."""
    if not np.any(period):
        return delta
    delta = delta.copy()
    for ax in np.flatnonzero(period):
        delta[:, ax] -= period[ax] * np.round(delta[:, ax] / period[ax])
    return delta


def _period_length(c, ax, periods):
    """Signed period of axis ``ax``, with nodes ``c``."""
    extent = c[-1] - c[0]
    if ax in periods:
        length = abs(float(periods[ax]))
        if not abs(extent) < length < np.inf:
            raise ValueError(
                f"the period of axis {ax} must be finite and exceed its extent."
            )
        # Same sign as the axis direction, so the extended axis stays monotonic.
        return length * np.sign(extent)
    step = extent / (c.size - 1)
    # Loose enough for coordinates stored in single precision.
    if not np.allclose(np.diff(c), step, rtol=1.0e-3, atol=0.0):
        raise ValueError(
            f"axis {ax} is not uniform; pass its period length in `periods`."
        )
    return c.size * step


def _check_seam(comps, ax, periods):
    """Compare the change of the field across the seam with that between nodes.

    Detects the two usual mistakes: a last node layer that repeats the first one
    and data that cover only a part of the period.  It reads a sparse sample of
    four layers, so it costs nothing.

    The first and last layers are also equal in a valid grid if the field is
    symmetric about the seam.  Then the second layer equals the last but one as
    well, and there is no error.  Nor is there if the period is given: it is
    larger than the extent of the nodes, so none is repeated.
    """
    sel = tuple(
        slice(None, None, max(1, n // 16))
        for i, n in enumerate(comps[0].shape)
        if i != ax
    )
    seam = inner = mirror = 0.0
    for a in comps:
        layers = np.moveaxis(a, ax, 0)
        first, second, before, last = (
            layers[m][sel].astype(float) for m in (0, 1, -2, -1)
        )
        seam += np.sum((first - last) ** 2)
        mirror += np.sum((second - before) ** 2)
        inner += max(np.sum((second - first) ** 2), np.sum((last - before) ** 2))
    repeated = seam < 1.0e-6 * mirror and mirror > 1.0e-6 * inner
    if repeated and ax not in periods:
        raise ValueError(
            f"periodic_axes: the last node layer of axis {ax} repeats the first "
            "one; remove it from the field and the coordinates.  If all the nodes "
            "are distinct, give the period in `periods`."
        )
    if seam > 100.0 * inner:
        warnings.warn(
            f"periodic_axes: the field jumps between the last and the first node "
            f"layers of axis {ax}, more than 10 times the difference between "
            "neighbouring layers.  If the data cover only a part of the period, "
            "the axis is not periodic and the nulls between both layers are "
            "spurious.",
            RuntimeWarning,
            stacklevel=4,
        )


def _parse_periodic_axes(periodic_axes, periods, comps, coords):
    """Validate the periodic axes.

    Returns the axes, the period lengths and numbers of cells (0 for the other
    axes) and the coordinates, with the image of the first node appended to those
    of the periodic axes.
    """
    axes = tuple(sorted({operator.index(a) for a in periodic_axes}))
    if any(a not in (0, 1, 2) for a in axes):
        raise ValueError("periodic_axes must contain only 0, 1 or 2.")
    periods = dict(periods or {})
    if not set(periods) <= set(axes):
        raise ValueError("periods has axes that are not in periodic_axes.")
    length = np.zeros(3)
    cells = np.zeros(3, dtype=int)
    coords = list(coords)
    for ax in axes:
        _check_seam(comps, ax, periods)
        c = coords[ax]
        signed = _period_length(c, ax, periods)
        coords[ax] = np.append(c, c[0] + signed)
        length[ax] = abs(signed)
        cells[ax] = c.size
    return axes, length, cells, coords


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _gather(a, out, ix, iy, iz, c_layout):
    """out[i, j, k] = a[ix[i], iy[j], iz[k]], in the memory order of ``a``."""
    if c_layout:
        for i in prange(ix.size):
            for j in range(iy.size):
                for k in range(iz.size):
                    out[i, j, k] = a[ix[i], iy[j], iz[k]]
    else:
        for k in prange(iz.size):
            for j in range(iy.size):
                for i in range(ix.size):
                    out[i, j, k] = a[ix[i], iy[j], iz[k]]


def _seam_blocks(comps, coords, axes):
    """Blocks of one cell of thickness that close the periodic axes.

    For each axis, the block holds its last and first node layers.  With the
    cells of the original grid, the blocks cover each cell of the period once:
    the block of an axis includes the seam cells of the later axes, but not
    those of the earlier ones.  Only these layers are copied.

    ``coords`` are the extended coordinates.  Yields the three components, the
    coordinates of the block and the offset of its cell indices.
    """
    c_layout = _is_c_layout(comps[0])
    shape = comps[0].shape
    for ax in axes:
        nodes, sub, offset = [], [], np.zeros(3, dtype=INDEX_DTYPE)
        for b, n in enumerate(shape):
            if b == ax:
                idx = np.array([n - 1, n])
                offset[b] = n - 1
            else:
                idx = np.arange(n + (b in axes and b > ax))
            sub.append(coords[b][idx])
            nodes.append(idx % n)
        block = []
        for a in comps:
            out = np.empty(
                [v.size for v in nodes], dtype=a.dtype, order="C" if c_layout else "F"
            )
            _gather(a, out, *nodes, c_layout)
            block.append(out)
        yield (*block, *sub, offset)


# Two roots are the same null if they are closer than the larger of these two:
# a floor for roots clamped to the cell, and a multiple of the position error
# estimated from their residuals (both in cell units).
SAME_ROOT_Q_FLOOR = 4.0e-6
SAME_ROOT_ERROR_FACTOR = 4.0


def _remove_duplicate_nulls(
    pos,
    cell,
    q,
    bnorm,
    charge,
    rcond,
    inv_norm,
    x,
    y,
    z,
    tol_abs,
    tol_factor,
    period,
    period_cells,
):
    """Indices of the nulls to keep after merging repeated roots.

    Two roots are linked when their charges match, their distance is at most
    ``tol_factor * min(h_a, h_b)`` and they coincide to within the error of
    their positions, so that distinct roots are kept however close.  If
    ``tol_abs`` is given, it replaces the last two conditions.  Opposite-charge
    roots are never merged.  In each connected component the root with the
    smallest residual is kept; among equal residuals, the one with the best
    conditioned Jacobian, so that the choice does not depend on axis direction.
    Distances are to the nearest image along axes with a nonzero ``period``.
    """
    n = len(pos)
    everything = np.arange(n)
    if n <= 1:
        return everything

    hlocal = _local_h_for_cells(cell, x, y, z)
    if tol_abs is None:
        search_radius = float(tol_factor) * float(np.max(hlocal))
    else:
        search_radius = float(tol_abs)
    if not np.isfinite(search_radius) or search_radius <= 0.0:
        return everything

    if np.any(period):
        tree, _ = _periodic_tree(np.abs(pos - np.array([x[0], y[0], z[0]])), period)
    else:
        tree = cKDTree(pos)
    pairs = tree.query_pairs(search_radius, output_type="ndarray")
    if len(pairs) == 0:
        return everything

    a, b = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(_minimum_image(pos[a] - pos[b], period), axis=1)
    link = charge[a] == charge[b]
    if tol_abs is None:
        link &= d <= float(tol_factor) * np.minimum(hlocal[a], hlocal[b])
        d_cells = np.linalg.norm(
            _minimum_image((cell[a] + q[a]) - (cell[b] + q[b]), period_cells), axis=1
        )
        with np.errstate(invalid="ignore"):
            err = np.where(bnorm > 0.0, bnorm * inv_norm, 0.0)
        err[rcond == 0.0] = np.inf
        link &= d_cells <= np.maximum(
            SAME_ROOT_Q_FLOOR, SAME_ROOT_ERROR_FACTOR * (err[a] + err[b])
        )
    else:
        link &= d <= float(tol_abs)
    if not np.any(link):
        return everything

    parent = np.arange(n)

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for u, v in zip(a[link], b[link], strict=True):
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[rv] = ru

    roots = np.array([find(u) for u in range(n)])
    # Best member first within each component.
    order = np.lexsort((-rcond, bnorm, roots))
    first = np.ones(n, dtype=bool)
    first[1:] = roots[order][1:] != roots[order][:-1]
    return np.sort(order[first])


# ============================================================
# 7. Poincare index (adaptive)
# ============================================================


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _solid_angle_triangle(v0, v1, v2):
    """Signed solid angle of a unit-vector triangle seen from the origin
    (Van Oosterom & Strackee 1983).  Positive for counter-clockwise order seen
    from outside the sphere."""
    cx = v1[1] * v2[2] - v1[2] * v2[1]
    cy = v1[2] * v2[0] - v1[0] * v2[2]
    cz = v1[0] * v2[1] - v1[1] * v2[0]
    t = v0[0] * cx + v0[1] * cy + v0[2] * cz
    denom = (
        1.0
        + v0[0] * v1[0]
        + v0[1] * v1[1]
        + v0[2] * v1[2]
        + v1[0] * v2[0]
        + v1[1] * v2[1]
        + v1[2] * v2[2]
        + v2[0] * v0[0]
        + v2[1] * v0[1]
        + v2[2] * v0[2]
    )
    if denom == 0.0:
        if t > 0.0:
            return np.pi
        if t < 0.0:
            return -np.pi
        return 0.0
    return 2.0 * np.arctan2(t, denom)


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _face_unit_b(bx, by, bz, i, j, k, ax, side, u, v):
    """B/|B| at face point (u, v) of the face normal to axis ``ax``.

    Face parametrisation (u, v): ax=0 -> (y, z), ax=1 -> (z, x), ax=2 -> (x, y),
    so that (u, v) counter-clockwise corresponds to the +ax normal.
    Returns the unit vector and a flag that is True if |B| == 0.
    """
    s = float(side)
    if ax == 0:
        qx, qy, qz = s, u, v
    elif ax == 1:
        qx, qy, qz = v, s, u
    else:
        qx, qy, qz = u, v, s
    b0 = _trilinear_scalar(bx, i, j, k, qx, qy, qz)
    b1 = _trilinear_scalar(by, i, j, k, qx, qy, qz)
    b2 = _trilinear_scalar(bz, i, j, k, qx, qy, qz)
    nrm = np.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
    if nrm == 0.0:
        return (0.0, 0.0, 0.0), True
    return (b0 / nrm, b1 / nrm, b2 / nrm), False


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _push_quad(stack, top, u0, v0, u1, v1, A, Bc, C, D, depth):
    stack[top, 0] = u0
    stack[top, 1] = v0
    stack[top, 2] = u1
    stack[top, 3] = v1
    for c in range(3):
        stack[top, 4 + c] = A[c]
        stack[top, 7 + c] = Bc[c]
        stack[top, 10 + c] = C[c]
        stack[top, 13 + c] = D[c]
    stack[top, 16] = depth
    return top + 1


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _face_solid_angle(bx, by, bz, i, j, k, ax, side, max_depth, cos_tol):
    """Solid angle swept by B/|B| over one cell face, oriented by the +ax normal.

    The face is split into quads with corners A(u0,v0), B(u1,v0), C(u1,v1),
    D(u0,v1); a quad is bisected while any two corner directions differ by
    more than acos(cos_tol), down to ``max_depth``.  Explicit stack instead of
    recursion (Numba caching does not support recursive functions reliably).
    Returns (omega, degenerate), degenerate meaning |B| == 0 at a sample.
    """
    A, dA = _face_unit_b(bx, by, bz, i, j, k, ax, side, 0.0, 0.0)
    Bc, dB = _face_unit_b(bx, by, bz, i, j, k, ax, side, 1.0, 0.0)
    C, dC = _face_unit_b(bx, by, bz, i, j, k, ax, side, 1.0, 1.0)
    D, dD = _face_unit_b(bx, by, bz, i, j, k, ax, side, 0.0, 1.0)
    if dA or dB or dC or dD:
        return 0.0, True

    stack = np.empty((3 * max_depth + 5, 17), dtype=WORK_DTYPE)
    top = _push_quad(stack, 0, 0.0, 0.0, 1.0, 1.0, A, Bc, C, D, 0.0)
    omega = 0.0
    while top > 0:
        top -= 1
        u0 = stack[top, 0]
        v0 = stack[top, 1]
        u1 = stack[top, 2]
        v1 = stack[top, 3]
        A = (stack[top, 4], stack[top, 5], stack[top, 6])
        Bc = (stack[top, 7], stack[top, 8], stack[top, 9])
        C = (stack[top, 10], stack[top, 11], stack[top, 12])
        D = (stack[top, 13], stack[top, 14], stack[top, 15])
        depth = int(stack[top, 16])

        dmin = min(
            min(min(_dot3(A, Bc), _dot3(Bc, C)), min(_dot3(C, D), _dot3(D, A))),
            min(_dot3(A, C), _dot3(Bc, D)),
        )
        if depth >= max_depth or dmin >= cos_tol:
            omega += _solid_angle_triangle(A, Bc, C) + _solid_angle_triangle(A, C, D)
            continue

        um = 0.5 * (u0 + u1)
        vm = 0.5 * (v0 + v1)
        E, dE = _face_unit_b(bx, by, bz, i, j, k, ax, side, um, v0)
        F, dF = _face_unit_b(bx, by, bz, i, j, k, ax, side, u1, vm)
        G, dG = _face_unit_b(bx, by, bz, i, j, k, ax, side, um, v1)
        H, dH = _face_unit_b(bx, by, bz, i, j, k, ax, side, u0, vm)
        M, dM = _face_unit_b(bx, by, bz, i, j, k, ax, side, um, vm)
        if dE or dF or dG or dH or dM:
            return 0.0, True
        d1 = depth + 1.0
        top = _push_quad(stack, top, u0, v0, um, vm, A, E, M, H, d1)
        top = _push_quad(stack, top, um, v0, u1, vm, E, Bc, F, M, d1)
        top = _push_quad(stack, top, um, vm, u1, v1, M, F, C, G, d1)
        top = _push_quad(stack, top, u0, vm, um, v1, H, M, G, D, d1)
    return omega, False


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _poincare_index_cell(bx, by, bz, x, y, z, i, j, k, max_depth, cos_tol):
    """Degree of B/|B| over the cell surface, in physical orientation.

    Each face is refined adaptively until neighbouring sample directions
    differ by less than acos(cos_tol) (or ``max_depth`` is reached).  The
    result is multiplied by sign(dx*dy*dz) so that it equals sign(det J) of
    the physical Jacobian also for decreasing coordinate axes.
    """
    omega = 0.0
    for ax in range(3):
        for side in range(2):
            w, dg = _face_solid_angle(bx, by, bz, i, j, k, ax, side, max_depth, cos_tol)
            if dg:
                return POINCARE_DEGENERATE
            if side == 1:
                omega += w
            else:
                omega -= w

    orient = (x[i + 1] - x[i]) * (y[j + 1] - y[j]) * (z[k + 1] - z[k])
    index = int(np.round(omega / (4.0 * np.pi)))
    if orient < 0.0:
        index = -index
    return index


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _compute_poincare_for_cells(bx, by, bz, x, y, z, cells, max_depth, cos_tol):
    n = cells.shape[0]
    pidx = np.zeros(n, dtype=np.int32)
    for m in prange(n):
        pidx[m] = _poincare_index_cell(
            bx,
            by,
            bz,
            x,
            y,
            z,
            cells[m, 0],
            cells[m, 1],
            cells[m, 2],
            max_depth,
            cos_tol,
        )
    return pidx


def _cell_groups(cell):
    """First null of each cell and the cell row of each null.

    Roots of one cell are contiguous in the output of the search.
    """
    first = np.ones(len(cell), dtype=bool)
    first[1:] = np.any(cell[1:] != cell[:-1], axis=1)
    return np.flatnonzero(first), np.cumsum(first) - 1


def _poincare_per_null(blocks, source, cell, first, inv, max_depth, cos_tol):
    """Poincare index of the cell of each null, computed once per cell."""
    pidx = np.empty(len(first), dtype=np.int32)
    for m in np.unique(source):
        sel = source[first] == m
        cells = np.ascontiguousarray(cell[first][sel] - blocks[m][6])
        pidx[sel] = _compute_poincare_for_cells(
            *blocks[m][:6], cells, max_depth, cos_tol
        )
    return pidx[inv]


def _degree_check(cells, inv, p_cell, sign_detJ, null_cell, q, period_cells):
    """Per occupied cell: is its Poincare index comparable, and the charge sum.

    ``inv`` maps each null to its row of ``cells``.  The index is not
    comparable if B = 0 on the cell surface (a null of the list lies on it, or
    the index is the sentinel 99), if it was not computed, or if a null of the
    cell has det J = 0.
    """
    q_cell = np.bincount(inv, weights=sign_detJ, minlength=len(cells)).astype(int)
    valid = (p_cell != POINCARE_DEGENERATE) & (p_cell != POINCARE_NOT_COMPUTED)
    valid[inv[sign_detJ == 0]] = False
    valid &= ~_cells_touching_face_nulls(cells, null_cell, q, period_cells)
    return valid, q_cell


# ============================================================
# 8. Classification and current/divergence diagnostics
# ============================================================


def _unit_rows(v):
    n = np.linalg.norm(v, axis=1)
    out = np.full_like(v, np.nan)
    ok = np.isfinite(n) & (n > 0.0)
    out[ok] = v[ok] / n[ok, None]
    return out


# Eigenvalues are real, or of definite sign, only to this fraction of the largest.
EIGEN_REL_TOL = 1.0e-10


def _type_matches_charge(null_type, charge):
    """True where the charge is the one of the type: +1 for A/As, -1 for B/Bs.

    With ``classify_traceless`` the type comes from another matrix than the
    charge, and a large divergence can make them contradict each other.
    """
    t = np.asarray(null_type)
    expected = np.where((t == NULL_TYPE_A) | (t == NULL_TYPE_AS), 1, -1)
    return (t != NULL_TYPE_UNKNOWN) & (charge == expected)


def _empty_classification(N):
    return {
        "null_type": np.full(N, NULL_TYPE_UNKNOWN, dtype=np.int8),
        "eigenvalues": np.full((N, 3), np.nan + 0.0j, dtype=complex),
        "spine_vec": np.full((N, 3), np.nan),
        "fan_normal": np.full((N, 3), np.nan),
        "div_residual": np.full(N, np.nan),
        "div_warning": np.zeros(N, dtype=bool),
        "current_ratio": np.full(N, np.nan),
        "curlB_vec": np.full((N, 3), np.nan),
        "j_parallel": np.full(N, np.nan),
        "j_perp": np.full(N, np.nan),
        "j_parallel_ratio": np.full(N, np.nan),
        "j_perp_ratio": np.full(N, np.nan),
        "current_spine_angle_deg": np.full(N, np.nan),
        "is_potential": np.zeros(N, dtype=bool),
        "fan_is_perpendicular": np.zeros(N, dtype=bool),
        "fan_tilt_deg": np.full(N, np.nan),
    }


def _classify_nulls(
    jacs,
    current_tol=1.0e-8,
    div_tol_rel=0.1,
    classify_traceless=False,
    only_divergence=False,
):
    """Classify nulls from the physical Jacobian J = dB_i/dx_j (vectorised).

    A null is classified when its eigenvalues have a clear 2+1 structure: two
    fan eigenvalues (a real pair, or a complex-conjugate pair for spiral
    nulls) whose real parts share one sign, and a real spine eigenvalue of the
    opposite sign.  Anything else (e.g. all real parts of one sign because of
    a large divergence, or a zero eigenvalue) is NULL_TYPE_UNKNOWN.

    Eigenvectors have arbitrary sign, so ``spine_vec`` and ``fan_normal``
    define axes, not oriented directions.  Non-finite Jacobians stay unknown.
    With ``only_divergence`` nothing but the divergence diagnostics is computed.
    """
    J = np.asarray(jacs, dtype=float)
    N = len(J)
    out = _empty_classification(N)
    if N == 0:
        return out

    fin = np.where(np.isfinite(J).all(axis=(1, 2)))[0]
    if fin.size == 0:
        return out
    Jf = J[fin]

    frob = np.linalg.norm(Jf, axis=(1, 2))
    trace = np.trace(Jf, axis1=1, axis2=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["div_residual"][fin] = np.where(frob > 0.0, np.abs(trace) / frob, np.nan)
    dr = out["div_residual"]
    out["div_warning"][:] = np.isfinite(dr) & (dr > div_tol_rel)
    if only_divergence:
        return out

    curl = np.stack(
        [
            Jf[:, 2, 1] - Jf[:, 1, 2],
            Jf[:, 0, 2] - Jf[:, 2, 0],
            Jf[:, 1, 0] - Jf[:, 0, 1],
        ],
        axis=1,
    )
    cn = np.linalg.norm(curl, axis=1)
    out["curlB_vec"][fin] = curl
    with np.errstate(divide="ignore", invalid="ignore"):
        out["current_ratio"][fin] = np.where(frob > 0.0, cn / frob, np.nan)
    cr = out["current_ratio"]
    out["is_potential"][:] = np.isfinite(cr) & (cr <= current_tol)

    Jc = Jf - (trace[:, None, None] / 3.0) * np.eye(3) if classify_traceless else Jf

    # Eigen-decomposition (batched; per-matrix fallback if LAPACK fails).
    nf_ = len(fin)
    ev = np.full((nf_, 3), np.nan + 0.0j)
    vec = np.full((nf_, 3, 3), np.nan + 0.0j)
    lev = np.full((nf_, 3), np.nan + 0.0j)
    lvec = np.full((nf_, 3, 3), np.nan + 0.0j)
    ok = np.zeros(nf_, dtype=bool)
    try:
        ev[:], vec[:] = np.linalg.eig(Jc)
        lev[:], lvec[:] = np.linalg.eig(np.swapaxes(Jc, 1, 2))
        ok[:] = True
    except np.linalg.LinAlgError:
        for m in range(nf_):
            try:
                ev[m], vec[m] = np.linalg.eig(Jc[m])
                lev[m], lvec[m] = np.linalg.eig(Jc[m].T)
                ok[m] = True
            except np.linalg.LinAlgError:
                pass
    out["eigenvalues"][fin] = ev

    re = ev.real
    im = ev.imag
    scale = np.max(np.abs(ev), axis=1)
    tol = EIGEN_REL_TOL * np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0e-300)
    cmask = np.abs(im) > tol[:, None]
    ncomplex = cmask.sum(axis=1)

    spine_idx = np.full(nf_, -1)
    fan_idx = np.full(nf_, -1)
    spiral = ok & (ncomplex == 2)
    spine_idx[spiral] = np.argmin(cmask[spiral], axis=1)
    fan_idx[spiral] = np.argmax(cmask[spiral], axis=1)

    signs = np.where(re > tol[:, None], 1, np.where(re < -tol[:, None], -1, 0))
    ssum = signs.sum(axis=1)
    real_ok = ok & (ncomplex == 0) & np.all(signs != 0, axis=1) & (np.abs(ssum) == 1)
    spine_idx[real_ok] = np.argmax(signs[real_ok] == -ssum[real_ok, None], axis=1)
    fan_idx[real_ok] = np.argmax(signs[real_ok] == ssum[real_ok, None], axis=1)

    rows = np.where(spine_idx >= 0)[0]
    fan_re = re[rows, fan_idx[rows]]
    spine_re = re[rows, spine_idx[rows]]
    t = tol[rows]
    converging = (fan_re < -t) & (spine_re > t)
    diverging = (fan_re > t) & (spine_re < -t)
    good = converging | diverging
    rows, converging, diverging = rows[good], converging[good], diverging[good]
    sp = spiral[rows]

    ntype = np.full(nf_, NULL_TYPE_UNKNOWN, dtype=np.int8)
    ntype[rows[converging & ~sp]] = NULL_TYPE_A
    ntype[rows[converging & sp]] = NULL_TYPE_AS
    ntype[rows[diverging & ~sp]] = NULL_TYPE_B
    ntype[rows[diverging & sp]] = NULL_TYPE_BS
    out["null_type"][fin] = ntype

    if rows.size:
        sidx = spine_idx[rows]
        spine = _unit_rows(np.real(vec[rows, :, sidx]))
        lam = ev[rows, sidx]
        match = np.argmin(np.abs(lev[rows] - lam[:, None]), axis=1)
        fan_n = _unit_rows(np.real(lvec[rows, :, match]))
        g = fin[rows]
        out["spine_vec"][g] = spine
        out["fan_normal"][g] = fan_n

        c = curl[rows]
        c_n = cn[rows]
        jp = np.einsum("ij,ij->i", c, spine)
        jperp = np.linalg.norm(c - jp[:, None] * spine, axis=1)
        has_j = c_n > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            out["j_parallel"][g] = jp
            out["j_perp"][g] = jperp
            out["j_parallel_ratio"][g] = np.where(has_j, np.abs(jp) / c_n, np.nan)
            out["j_perp_ratio"][g] = np.where(has_j, jperp / c_n, np.nan)
            out["current_spine_angle_deg"][g] = np.where(
                has_j, np.degrees(np.arctan2(jperp, np.abs(jp))), np.nan
            )
        # Potential nulls have a symmetric J, so the fan is perpendicular to
        # the spine; otherwise the fan is perpendicular when the current is
        # aligned with the spine.
        perp = out["is_potential"][g] | (
            has_j & (out["j_perp_ratio"][g] <= current_tol)
        )
        out["fan_is_perpendicular"][g] = perp
        # Angle between the spine and the fan normal: 0 for a fan
        # perpendicular to the spine.  Axes, so the sign does not matter.
        out["fan_tilt_deg"][g] = np.degrees(
            np.arctan2(
                np.linalg.norm(np.cross(spine, fan_n), axis=1),
                np.abs(np.einsum("ij,ij->i", spine, fan_n)),
            )
        )

    return out


@njit(cache=NUMBA_CACHE, fastmath=FASTMATH)
def _derivative_weights(c, i, q, periodic, idx, w):
    """Nodes ``idx`` and weights ``w`` of d/dc at ``c[i] + q * (c[i+1] - c[i])``.

    Linear interpolation of the second-order differences at nodes i and i + 1:
    central ones, or one-sided ones at the ends of a non-periodic axis.
    """
    n = c.size
    length = c[n - 1] - c[0]
    for m in range(4):
        idx[m] = i - 1 + m
        w[m] = 0.0
    if n == 2 and not periodic:
        idx[0], idx[3] = 0, 1
        w[1], w[2] = -1.0 / length, 1.0 / length
        return
    h = c[i + 1] - c[i]
    has_left, has_right = i > 0, i + 2 < n
    if has_left:
        hl = c[i] - c[i - 1]
    else:
        idx[0] = n - 2 if periodic else 0
        hl = c[n - 1] - c[n - 2]
    if has_right:
        hr = c[i + 2] - c[i + 1]
    else:
        idx[3] = 1 if periodic else n - 1
        hr = c[1] - c[0]

    s = 1.0 - q
    if has_left or periodic:
        w[0] -= s * h / (hl * (hl + h))
        w[1] += s * (h - hl) / (hl * h)
        w[2] += s * hl / (h * (hl + h))
    else:
        w[1] -= s * (2.0 * h + hr) / (h * (h + hr))
        w[2] += s * (h + hr) / (h * hr)
        w[3] -= s * h / (hr * (h + hr))
    if has_right or periodic:
        w[1] -= q * hr / (h * (h + hr))
        w[2] += q * (hr - h) / (h * hr)
        w[3] += q * h / (hr * (h + hr))
    else:
        w[2] += q * (2.0 * h + hl) / (h * (h + hl))
        w[1] -= q * (h + hl) / (h * hl)
        w[0] += q * h / (hl * (h + hl))


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=FASTMATH)
def _finite_difference_jacobian(bx, by, bz, x, y, z, cell, q, periodic):
    """J = dB_i/dx_j at each null from finite differences at the nodes.

    Differences at the eight vertices of the cell, interpolated trilinearly to
    the null.  The error is of second order in the grid spacing, against first
    order for the derivatives of the trilinear interpolant.  The coordinates of
    a periodic axis include the image of the first node; the field need not.
    """
    n = cell.shape[0]
    n0, n1, n2 = bx.shape
    jac = np.empty((n, 3, 3), dtype=WORK_DTYPE)
    for m in prange(n):
        idx = np.empty((3, 4), dtype=np.int64)
        w = np.empty((3, 4), dtype=WORK_DTYPE)
        _derivative_weights(x, cell[m, 0], q[m, 0], periodic[0], idx[0], w[0])
        _derivative_weights(y, cell[m, 1], q[m, 1], periodic[1], idx[1], w[1])
        _derivative_weights(z, cell[m, 2], q[m, 2], periodic[2], idx[2], w[2])
        for ax in range(3):
            s0, s1, s2 = 0.0, 0.0, 0.0
            o1, o2 = (ax + 1) % 3, (ax + 2) % 3
            for a in range(4):
                for b in range(2):
                    for c in range(2):
                        wt = w[ax, a]
                        wt *= q[m, o1] if b else 1.0 - q[m, o1]
                        wt *= q[m, o2] if c else 1.0 - q[m, o2]
                        if wt == 0.0:
                            continue
                        nb, nc = cell[m, o1] + b, cell[m, o2] + c
                        if ax == 0:
                            i, j, k = idx[0, a], nb, nc
                        elif ax == 1:
                            i, j, k = nc, idx[1, a], nb
                        else:
                            i, j, k = nb, nc, idx[2, a]
                        # The image of the first node of a periodic axis.
                        i, j, k = i % n0, j % n1, k % n2
                        s0 += wt * bx[i, j, k]
                        s1 += wt * by[i, j, k]
                        s2 += wt * bz[i, j, k]
            jac[m, 0, ax], jac[m, 1, ax], jac[m, 2, ax] = s0, s1, s2
    return jac


# The type counts as stable only if the fan is farther from the radial/spiral
# limit than this fraction of the difference between the two Jacobians, and than
# the tolerance of the eigenvalues.
TYPE_MARGIN_FACTOR = 0.5


def _fan_margin(jac, fan_normal):
    """Signed distance of the fan from the radial/spiral limit, over ||J||_F.

    In an orthonormal basis of the invariant plane of the fan (normal to
    ``fan_normal``), J restricted to it is M = [[p, u], [v, t]], with fan
    eigenvalues (p + t) / 2 +- sqrt(s**2 - a**2), s = |((p - t) / 2,
    (u + v) / 2)| and a = (v - u) / 2.  Returns (s - |a|) / ||J||_F: positive
    for a radial fan, negative for a spiral one, NaN without a fan.  It changes
    by at most about ||dJ||_F / ||J||_F under a perturbation dJ.
    """
    n = np.asarray(fan_normal, dtype=float)
    out = np.full(len(n), np.nan)
    ok = np.all(np.isfinite(n), axis=1)
    if not ok.any():
        return out
    n, J = n[ok], np.asarray(jac, dtype=float)[ok]
    helper = np.zeros_like(n)
    helper[np.arange(len(n)), np.argmin(np.abs(n), axis=1)] = 1.0
    e1 = _unit_rows(np.cross(n, helper))
    e2 = np.cross(n, e1)
    Je1, Je2 = np.einsum("nij,nj->ni", J, e1), np.einsum("nij,nj->ni", J, e2)
    p, t = np.einsum("ni,ni->n", e1, Je1), np.einsum("ni,ni->n", e2, Je2)
    u, v = np.einsum("ni,ni->n", e1, Je2), np.einsum("ni,ni->n", e2, Je1)
    s_ = np.hypot(0.5 * (p - t), 0.5 * (u + v))
    out[ok] = (s_ - np.abs(0.5 * (v - u))) / np.linalg.norm(J, axis=(1, 2))
    return out


# ============================================================
# 9. Opposite-charge resolution diagnostics
# ============================================================


def _add_resolution_diagnostics(
    res,
    x,
    y,
    z,
    resolved_threshold=1.0,
    marginal_threshold=0.5,
    period=(0.0, 0.0, 0.0),
    period_cells=(0, 0, 0),
):
    """Nearest opposite-charge null of each null, with distances in grid cells.

    Distances are measured in fractional index space, ``cell + q``, so a
    separation of 1.0 means one grid cell regardless of how anisotropic or
    stretched the grid is.  Physical distances are reported as well.  Both are
    distances to the nearest image along axes with a nonzero period.

    Flags (per null and per pair):
      resolved   : d_cells >= resolved_threshold
      marginal   : marginal_threshold <= d_cells < resolved_threshold
      unresolved : d_cells < marginal_threshold
      isolated   : no opposite-charge null in the detected set
      degenerate : the null itself has charge 0 (singular Jacobian)
    """
    pos = np.asarray(res["pos"], dtype=float).reshape(-1, 3)
    cell = np.asarray(res["cell"]).reshape(-1, 3)
    q = np.asarray(res["q"], dtype=float).reshape(-1, 3)
    N = len(pos)
    charge = np.asarray(res["null_charge"], dtype=int)

    frac = cell.astype(float) + q
    nearest = np.full(N, -1, dtype=INDEX_DTYPE)
    d_cells = np.full(N, np.inf)
    for c in (1, -1):
        src = np.where(charge == c)[0]
        tgt = np.where(charge == -c)[0]
        if src.size and tgt.size:
            tree, wrapped = _periodic_tree(frac, period_cells, tgt)
            d, m = tree.query(wrapped[src], k=1)
            nearest[src] = tgt[m]
            d_cells[src] = d
    has = nearest >= 0
    d_phys = np.full(N, np.inf)
    d_phys[has] = np.linalg.norm(
        _minimum_image(pos[has] - pos[nearest[has]], period), axis=1
    )

    def flags_for(d):
        return np.where(
            d < marginal_threshold,
            RESOLUTION_UNRESOLVED,
            np.where(d < resolved_threshold, RESOLUTION_MARGINAL, RESOLUTION_RESOLVED),
        )

    flag = np.full(N, RESOLUTION_ISOLATED, dtype=np.int8)
    flag[has] = flags_for(d_cells[has])
    flag[charge == 0] = RESOLUTION_DEGENERATE

    # Unique nearest-opposite pairs (not a one-to-one matching).
    if np.any(has):
        idx = np.where(has)[0]
        pr = np.unique(np.sort(np.stack([idx, nearest[idx]], axis=1), axis=1), axis=0)
    else:
        pr = np.empty((0, 2), dtype=INDEX_DTYPE)
    pr = pr.astype(INDEX_DTYPE)
    pd_cells = (
        np.linalg.norm(
            _minimum_image(frac[pr[:, 0]] - frac[pr[:, 1]], period_cells), axis=1
        )
        if len(pr)
        else np.empty(0)
    )
    pd_phys = (
        np.linalg.norm(_minimum_image(pos[pr[:, 0]] - pos[pr[:, 1]], period), axis=1)
        if len(pr)
        else np.empty(0)
    )
    pflag = (
        flags_for(pd_cells).astype(np.int8) if len(pr) else np.empty(0, dtype=np.int8)
    )

    pairs = [
        {
            "i": int(a),
            "j": int(b),
            "charge_i": int(charge[a]),
            "charge_j": int(charge[b]),
            "distance": float(dp),
            "distance_cells": float(dc),
            "resolution_flag": int(f),
            "resolution_name": resolution_flag_name(f),
        }
        for (a, b), dp, dc, f in zip(pr, pd_phys, pd_cells, pflag, strict=True)
    ]

    n_pair_unres = int(np.sum(pflag == RESOLUTION_UNRESOLVED))
    n_pair_marg = int(np.sum(pflag == RESOLUTION_MARGINAL))
    if N == 0:
        snapshot = "no_nulls"
    elif len(pr) == 0:
        snapshot = "isolated"
    elif n_pair_unres:
        snapshot = "unresolved"
    elif n_pair_marg:
        snapshot = "marginal"
    else:
        snapshot = "resolved"

    finite = d_cells[np.isfinite(d_cells)]
    res.update(
        {
            "hlocal_min": _local_h_for_cells(cell, x, y, z),
            "nearest_opposite_index": nearest,
            "nearest_opposite_distance": d_phys,
            "nearest_opposite_distance_cells": d_cells,
            "resolution_flag": flag,
            "resolution_name": np.array(
                [resolution_flag_name(f) for f in flag], dtype="<U10"
            ),
            "opposite_pairs": pairs,
            "opposite_pair_index": pr,
            "opposite_pair_distance_cells": pd_cells,
            "n_resolved": int(np.sum(flag == RESOLUTION_RESOLVED)),
            "n_marginal": int(np.sum(flag == RESOLUTION_MARGINAL)),
            "n_unresolved": int(np.sum(flag == RESOLUTION_UNRESOLVED)),
            "n_isolated": int(np.sum(flag == RESOLUTION_ISOLATED)),
            "n_degenerate": int(np.sum(flag == RESOLUTION_DEGENERATE)),
            "n_opposite_pairs": len(pr),
            "n_pair_resolved": int(np.sum(pflag == RESOLUTION_RESOLVED)),
            "n_pair_marginal": n_pair_marg,
            "n_pair_unresolved": n_pair_unres,
            "min_opposite_distance_cells": float(finite.min())
            if finite.size
            else np.inf,
            "snapshot_resolution": snapshot,
            "resolution_thresholds": {
                "resolved_threshold": float(resolved_threshold),
                "marginal_threshold": float(marginal_threshold),
            },
        }
    )
    return res


# ============================================================
# 10. Reports and helpers
# ============================================================


def _count_values(arr):
    arr = np.asarray(arr)
    if arr.size == 0:
        return {}
    vals, counts = np.unique(arr, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts, strict=True)}


def _cells_touching_face_nulls(cells, null_cell, q, period_cells=(0, 0, 0)):
    """True for each row of ``cells`` with a null of the list on its surface.

    The null may be listed under a neighbour that shares the face, edge or node.
    """
    null_cell, q = np.asarray(null_cell), np.asarray(q)
    step = (q >= 1.0 - FACE_Q_TOL).astype(int) - (q <= FACE_Q_TOL).astype(int)
    on = step.any(axis=1)
    if not on.any():
        return np.zeros(len(cells), dtype=bool)
    base, step = null_cell[on], step[on]
    touched = np.concatenate(
        [base + step * np.array(m) for m in np.ndindex(2, 2, 2)], axis=0
    )
    for ax in np.flatnonzero(period_cells):
        touched[:, ax] %= period_cells[ax]
    touched = np.unique(touched, axis=0)
    both, inverse = np.unique(
        np.concatenate([touched, cells]), axis=0, return_inverse=True
    )
    hit = np.zeros(len(both), dtype=bool)
    inverse = inverse.ravel()
    hit[inverse[: len(touched)]] = True
    return hit[inverse[len(touched) :]]


def topology_report(
    res,
    expected_charge=None,
    use="detJ",
    verbose=True,
    show_resolution=True,
    show_null_table=False,
    max_rows=50,
    show_pairs=False,
    max_pairs=50,
):
    """Return (and optionally print) a compact topology/resolution summary.

    Parameters
    ----------
    res : dict
        Output of :func:`find_magnetic_nulls`.
    expected_charge : int, optional
        If given, compare it with the measured total charge (``charge_ok``).
        Use it only with an independent prediction: 0 for a fully periodic
        domain, but not for an open volume, whose charge need not vanish.
    use : {"detJ", "poincare"}
        Which charge measure ``expected_charge`` is compared with.  The
        Poincare sum is a cell-level diagnostic, not an exact verification.
    verbose : bool
        Print the summary and the tables requested below.  With False the
        function only returns the dictionary.
    show_resolution : bool
        Print the pair-resolution block, if ``res`` has these diagnostics.
    show_null_table : bool
        Print one row per null: index, charge, type from the trilinear
        Jacobian and, if available, nearest opposite-charge null, distance to
        it in cells and resolution.
    max_rows : int
        Maximum number of rows of that table, in the order of ``res``.
    show_pairs : bool
        Print the unique links between nearest opposite-charge nulls.
    max_pairs : int
        Maximum number of links printed, in the order of ``res``, not the
        closest ones.

    Returns
    -------
    dict
        The Poincare index belongs to a cell, so ``poincare_counts`` (all
        occupied cells), ``sum_poincare_regular`` and ``poincare_agreement``
        (comparable cells) count each cell once; agreement means that the
        index equals the summed charge of the nulls in the cell.  Of the
        ``n_cells`` occupied cells, ``n_cells_poincare_valid`` are comparable:
        those with a null on the cell surface or with det J = 0 are not.
        With ``use="poincare"``, ``charge_ok`` is None unless every occupied
        cell is comparable.  ``n_cells_unverified`` counts the occupied cells
        with a null that is not ``is_verified``, for any reason; the reasons
        are counted apart, and may overlap: ``n_cells_uncertified`` (boxes
        undecided by the verification, or a proven root that could not be
        stored; also in cells left without nulls),
        ``n_cells_root_overflow`` and ``n_cells_poincare_disagree`` (called
        ``n_cells_degree_mismatch`` in ``res``).

        If ``res`` was computed with ``jacobian_check=True``, the
        ``n_type_unstable`` nulls that are not ``type_stable`` are split into
        ``n_type_unknown`` (unknown for either Jacobian), ``n_type_differ``
        (the types or charges of the two Jacobians differ, or the charge is
        not the one of the type) and ``n_type_near_limit`` (they agree, but
        the fan is too close to the radial/spiral limit).

        ``poincare_agreement`` is NaN if no cell is comparable, and is missing
        if the index was not computed (``poincare_computed`` False).

        ``n_nulls``, ``n_singular``, ``null_type_counts`` and
        ``sign_detJ_counts`` count all the nulls of ``res``, and
        ``sum_sign_detJ`` is their total charge.  ``detJ``, ``sign_detJ`` and
        ``poincare`` have one value per null.  ``n_cells_zero_field`` and the
        resolution keys (``snapshot_resolution``,
        ``min_opposite_distance_cells`` and the counts of nulls and pairs) are
        those of ``res``.  ``charge_source_note`` accompanies ``charge_ok`` with
        ``use="poincare"``.
    """
    use_l = str(use).lower()
    if use_l not in ("detj", "poincare"):
        raise ValueError('use must be "detJ" or "poincare".')

    if expected_charge is not None:
        if int(expected_charge) != expected_charge:
            raise ValueError("expected_charge must be an integer.")
        expected_charge = int(expected_charge)

    n = len(res.get("pos", []))
    detJ = np.asarray(res.get("detJ", np.empty(0)), dtype=float)
    if detJ.shape != (n,):
        detJ = _det3_batch(res["jacobian"])
    singular = np.asarray(res.get("is_singular", detJ == 0.0), dtype=bool)
    sign_detJ = np.sign(detJ).astype(int)
    p = np.asarray(res.get("poincare", np.full(n, POINCARE_NOT_COMPUTED)), dtype=int)
    if p.shape != (n,):
        p = np.full(n, POINCARE_NOT_COMPUTED, dtype=int)
    poincare_computed = bool(p.size) and not np.all(p == POINCARE_NOT_COMPUTED)

    # The Poincare index belongs to the cell, not to each of its nulls.
    if n:
        cells, first, inv = np.unique(
            np.asarray(res["cell"]), axis=0, return_index=True, return_inverse=True
        )
        inv = inv.ravel()
    else:
        first = inv = np.empty(0, dtype=INDEX_DTYPE)
    n_cells = len(first)
    p_cell = p[first]
    if n:
        period_cells = res.get("settings", {}).get("period_cells", (0, 0, 0))
        valid, q_cell = _degree_check(
            cells, inv, p_cell, sign_detJ, res["cell"], res["q"], period_cells
        )
    else:
        valid = q_cell = np.zeros(0, dtype=int)
        valid = valid.astype(bool)
    n_valid = int(np.count_nonzero(valid))
    agree = p_cell[valid] == q_cell[valid]

    n_unverified = 0
    if n and "is_verified" in res:
        bad = ~np.asarray(res["is_verified"], dtype=bool)
        n_unverified = len(np.unique(np.asarray(res["cell"])[bad], axis=0))

    out = {
        "n_nulls": n,
        "n_singular": int(np.count_nonzero(singular)),
        "detJ": detJ,
        "sign_detJ": sign_detJ,
        "sign_detJ_counts": _count_values(sign_detJ),
        "sum_sign_detJ": int(sign_detJ.sum()),
        "poincare": p,
        "poincare_counts": _count_values(p_cell),
        "poincare_computed": poincare_computed,
        "sum_poincare_regular": int(p_cell[valid].sum()),
        "n_cells": n_cells,
        "n_cells_poincare_valid": n_valid,
        "n_cells_poincare_disagree": int(np.count_nonzero(~agree)),
        "n_cells_uncertified": int(res.get("n_cells_uncertified", 0)),
        "n_cells_unverified": n_unverified,
        "n_cells_root_overflow": int(res.get("n_cells_root_overflow", 0)),
        "n_cells_zero_field": int(res.get("n_cells_zero_field", 0)),
        "null_type_counts": {
            null_type_name(k): v
            for k, v in _count_values(res.get("null_type", [])).items()
        },
    }
    if "type_stable" in res:
        unstable = ~np.asarray(res["type_stable"], dtype=bool)
        t, t_fd = np.asarray(res["null_type"]), np.asarray(res["null_type_fd"])
        unknown = (t == NULL_TYPE_UNKNOWN) | (t_fd == NULL_TYPE_UNKNOWN)
        charge_fd = np.sign(_det3_batch(res["jacobian_fd"])).astype(int)
        differ = ~unknown & (
            (t != t_fd) | (charge_fd != sign_detJ) | ~_type_matches_charge(t, sign_detJ)
        )
        out["n_type_unstable"] = int(np.count_nonzero(unstable))
        out["n_type_unknown"] = int(np.count_nonzero(unknown))
        out["n_type_differ"] = int(np.count_nonzero(differ))
        out["n_type_near_limit"] = int(np.count_nonzero(unstable & ~unknown & ~differ))
    if poincare_computed:
        out["poincare_agreement"] = float(np.mean(agree)) if n_valid else np.nan

    if expected_charge is not None:
        out["expected_charge"] = expected_charge
        if use_l == "poincare":
            out["charge_source_note"] = (
                "Poincare sum is a cell-level diagnostic, not an exact verification."
            )
            out["charge_ok"] = (
                (out["sum_poincare_regular"] == expected_charge)
                if poincare_computed and n_valid == n_cells
                else None
            )
        else:
            out["charge_ok"] = out["sum_sign_detJ"] == expected_charge

    res_keys = (
        "snapshot_resolution",
        "min_opposite_distance_cells",
        "n_resolved",
        "n_marginal",
        "n_unresolved",
        "n_isolated",
        "n_degenerate",
        "n_opposite_pairs",
        "n_pair_resolved",
        "n_pair_marginal",
        "n_pair_unresolved",
    )
    has_res = "snapshot_resolution" in res
    if has_res:
        out.update({key: res[key] for key in res_keys})

    if verbose:
        print(f"N nulls: {n}")
        print("topology:")
        print(f"  sign(detJ) counts: {out['sign_detJ_counts']}")
        print(f"  total charge:      {out['sum_sign_detJ']}")
        print(f"  null types:        {out['null_type_counts']}")
        if "n_type_unstable" in out:
            print(
                f"  type not stable:   {out['n_type_unstable']} of {n} "
                f"(types differ: {out['n_type_differ']}, unknown: "
                f"{out['n_type_unknown']}, near the radial/spiral limit: "
                f"{out['n_type_near_limit']})"
            )
        if poincare_computed:
            print(f"  Poincare counts:   {out['poincare_counts']} (per cell)")
            print(f"  Poincare sum:      {out['sum_poincare_regular']}")
            if n_valid:
                print(
                    "  Poincare agreement: "
                    f"{out['poincare_agreement']:.1%} "
                    f"({n_valid} of {n_cells} cells comparable)"
                )
            else:
                print("  Poincare agreement: n/a (no comparable cells)")
        else:
            print("  Poincare: not computed")
        if expected_charge is not None:
            print(f"  expected charge:  {expected_charge} (OK: {out['charge_ok']})")
        print("completeness:")
        unverified = out["n_cells_unverified"]
        if res.get("settings", {}).get("certify_depth") == 0:
            unverified = "all (certify_depth=0)"
        print(f"  occupied cells not verified: {unverified}")
        print(f"  cells with incomplete certification: {out['n_cells_uncertified']}")
        print(f"  cells with roots discarded: {out['n_cells_root_overflow']}")
        if poincare_computed:
            print(f"  cells whose index differs:  {out['n_cells_poincare_disagree']}")
        print(f"  cells with B = 0, skipped:  {out['n_cells_zero_field']}")
        print(f"  near-singular nulls:        {out['n_singular']}")
        if show_resolution and has_res:
            print("pair resolution:")
            print(f"  status:             {res['snapshot_resolution']}")
            print(
                "  min opposite d:     "
                f"{res['min_opposite_distance_cells']:.5f} grid cells"
            )
            print(
                f"  nearest-opposite links: {res['n_opposite_pairs']} unique "
                f"(resolved={res['n_pair_resolved']}, "
                f"marginal={res['n_pair_marginal']}, "
                f"unresolved={res['n_pair_unresolved']})"
            )
            print(
                f"  per-null counts: resolved={res['n_resolved']}, "
                f"marginal={res['n_marginal']}, "
                f"unresolved={res['n_unresolved']}, "
                f"isolated={res['n_isolated']}, "
                f"degenerate={res['n_degenerate']}"
            )
        if show_null_table and n > 0:
            nshow = min(int(max_rows), n)
            print(f"\nnull table: showing {nshow}/{n}")
            head = "   n | charge | type   "
            if has_res:
                head += " | nearest opp | d [cells] | resolution"
            print(head)
            for i in range(nshow):
                tname = null_type_name(res["null_type"][i])
                row = f"{i:4d} | {sign_detJ[i]:+6d} | {tname:7s}"
                if has_res:
                    m = int(res["nearest_opposite_index"][i])
                    d = res["nearest_opposite_distance_cells"][i]
                    mstr = "-" if m < 0 else str(m)
                    dstr = "inf" if not np.isfinite(d) else f"{d:9.3f}"
                    row += f" | {mstr:>11s} | {dstr:>9s} | {res['resolution_name'][i]}"
                print(row)
            if nshow < n:
                print(f"... {n - nshow} additional nulls not shown")
        pairs = res.get("opposite_pairs", [])
        if show_pairs and pairs:
            nshow = min(int(max_pairs), len(pairs))
            print(f"\nnearest opposite-charge pairs: showing {nshow}/{len(pairs)}")
            for pr in pairs[:nshow]:
                print(
                    f"  {pr['i']}-{pr['j']}: "
                    f"charges {pr['charge_i']:+d}/{pr['charge_j']:+d}, "
                    f"d = {pr['distance_cells']:.3f} cells, {pr['resolution_name']}"
                )
            if nshow < len(pairs):
                print(f"... {len(pairs) - nshow} additional pairs not shown")
    return out


# ============================================================
# 11. Public API
# ============================================================


def find_magnetic_nulls(
    bx,
    by,
    bz,
    x,
    y,
    z,
    *,
    max_iter=30,
    b_tol=0.0,
    b_tol_rel=1.0e-12,
    q_tol=1.0e-6,
    det_tol=0.0,
    det_tol_rel=1.0e-14,
    exclusion_depth=5,
    max_seed_starts=0,
    certify_depth=12,
    poincare_diag=True,
    poincare_max_depth=6,
    poincare_max_angle_deg=45.0,
    remove_duplicates=True,
    duplicate_tol=None,
    duplicate_tol_factor=1.0e-3,
    classify=True,
    current_tol=1.0e-8,
    div_tol_rel=0.1,
    classify_traceless=False,
    singular_tol=1.0e-6,
    jacobian_check=False,
    periodic_axes=(),
    periods=None,
    field_dtype=None,
    max_roots_per_cell=8,
    root_duplicate_q_tol=1.0e-6,
    refine_parallel="auto",
    parallel_threshold=500,
    chunk_size=200_000,
    add_resolution_diagnostics=True,
    resolution_resolved_threshold=1.0,
    resolution_marginal_threshold=0.5,
    verbose=True,
):
    """
    Locate and classify the magnetic nulls of a field sampled on a rectilinear grid.

    Parameters
    ----------
    bx, by, bz : ndarray, shape (nx, ny, nz)
        Field components sampled at the same grid nodes. Any memory layout
        and floating dtype is accepted without copying; components are only cast if
        their dtypes differ or ``field_dtype`` asks for it.
    x, y, z : 1D ndarray
        Node coordinates, sizes nx, ny, nz; finite and strictly monotonic
        (increasing or decreasing).
    max_iter : int
        Maximum Newton iterations per starting point.
    b_tol, b_tol_rel : float
        Newton acceptance: ``|B| <= b_tol + b_tol_rel * Bscale``, where Bscale
        is the largest vertex |B| of the cell.  ``b_tol`` is absolute (field
        units) and 0 by default, which keeps the result scale invariant.
    q_tol : float
        Margin around the normalised cell box [0, 1]^3 allowed during Newton.
        A root is kept only if it lies in the cell to within rounding.
    det_tol, det_tol_rel : float
        Singular-Jacobian thresholds for the Newton step:
        ``|det| > max(det_tol, det_tol_rel * ||Jq||_F^3)``.  ``det_tol`` is
        absolute and 0 by default.
    exclusion_depth : int
        Bisection depth of the exact Bernstein exclusion test applied to the
        sign-change candidates before Newton (0 disables it).  Excluded cells
        provably contain no point with |B| below the acceptance tolerance.
        The same bisection also seeds Newton (see ``max_seed_starts``).
    max_seed_starts : int
        Besides the fixed 27-point start pattern, Newton is also started from
        the centres of up to this many sub-boxes of depth ``exclusion_depth``
        that survive the exclusion test (default 0).  With verification on,
        these extra starts only change speed; without it (``certify_depth=0``)
        they recover roots near cell faces that the fixed pattern can miss.
    certify_depth : int
        Verification depth.  After the Newton starts, every refined cell is
        subdivided until each sub-box is shown to hold no root (Bernstein or
        Krawczyk test) or exactly one (Krawczyk test), in floating-point
        arithmetic without directed rounding.  A root found this way that no
        start found is then computed with Newton inside its sub-box, so the
        starts only affect speed, not which nulls are found.  Sub-boxes
        still undecided
        at this depth (edge ``2**-certify_depth`` cells) are counted in
        ``n_cells_uncertified``; they occur only near degenerate nulls and
        near-coincident pairs (closer than about 0.01 cells in tests at the
        default depth), whose nulls Newton usually still finds.  Near line
        (sheet) nulls the work per cell would grow as ``2**certify_depth``
        (``4**certify_depth``), so it is capped at a fixed number of sub-boxes
        that ordinary cells do not reach; capped cells are also counted in
        ``n_cells_uncertified``.  0 disables it.
    poincare_diag : bool
        Compute the Poincare index of each null cell as a diagnostic.
    poincare_max_depth : int
        Maximum adaptive refinement depth per cell face (4**depth quads).
    poincare_max_angle_deg : float
        A face quad is refined while any two of its corner field directions
        differ by more than this angle.
    remove_duplicates : bool
        Merge same-charge roots of the same null (from neighbouring cells or
        different starts).
    duplicate_tol : float or None
        Absolute merge distance (coordinate units).  If None, roots are merged
        when they coincide to within the error of their positions, and never
        beyond ``duplicate_tol_factor * min(h_a, h_b)``, with h the smallest
        local grid spacing of each root's cell.
    duplicate_tol_factor : float
        Local merge-distance factor used when ``duplicate_tol`` is None.
    classify : bool
        Compute eigenvalues, null type, spine/fan geometry and current
        diagnostics.  Divergence diagnostics are computed in any case.
    current_tol : float
        Relative threshold for ``is_potential`` and ``fan_is_perpendicular``.
    div_tol_rel : float
        ``div_warning`` threshold on ``|tr J| / ||J||_F``.  Note that the
        trilinear interpolant is not pointwise solenoidal even for discretely
        solenoidal data; values of a few 1e-2 are normal in resolved
        turbulence-like fields.
    classify_traceless : bool
        Classify with ``J - tr(J) I / 3``.  Charge and current diagnostics
        always use the raw J.
    singular_tol : float
        A null is flagged in ``is_singular`` when the smallest singular value
        of its Jacobian, per grid cell, is below about this fraction of the
        largest.  The flag changes nothing else.  Line and sheet nulls of
        float32 data appear, because of rounding, as isolated nulls with ratios
        near 1e-8, whose charge and type mean nothing; the smallest ratio among
        3e5 nulls of a random field was 5e-4.
    jacobian_check : bool
        Also compute the Jacobian of each null from finite differences at the
        nodes around it, and compare the null types (see Returns).  Off by
        default.  It costs a few reads per null, not a pass over the data.
    periodic_axes : iterable of int
        Periodic axes (0 = x, 1 = y, 2 = z).  Default: none.  The cells between
        the last and the first node of these axes are also searched, a null on
        the seam is listed once, and distances between nulls are to the nearest
        image.  The last node must not repeat the first one, and the data must
        cover the whole period.
    periods : dict, optional
        ``{axis: L}`` period lengths.  Required for non-uniform periodic axes;
        for uniform ones, n times the node spacing by default.  An axis is
        uniform if its spacing is constant to 0.1 %.
    field_dtype : numpy dtype or None
        Force the working field dtype.  None keeps the common input dtype
        (float32 stays float32).  Newton always works in float64.
    max_roots_per_cell : int
        Maximum number of distinct roots retained in one candidate cell
        (default 8). This is a storage limit, not a physical assumption.
        If extra distinct roots are detected, they are discarded, a
        ``RuntimeWarning`` is issued, and ``n_cells_root_overflow`` counts
        the affected cells. Reaching a user-set cap does not by itself imply
        a degenerate magnetic null.
    root_duplicate_q_tol : float
        Distance in normalised cell coordinates below which roots found from
        different starts in one cell are the same root.
    refine_parallel : bool or "auto"
        Multithreaded Newton refinement.  "auto" uses threads when
        ``n_newton_start_slots >= parallel_threshold``.
    parallel_threshold : int
        Threshold for "auto".
    chunk_size : int
        Candidates refined per batch.  Temporary memory is about
        ``153 bytes * chunk_size * max_roots_per_cell``.
    add_resolution_diagnostics : bool
        Add nearest opposite-charge diagnostics (see Returns).
    resolution_resolved_threshold, resolution_marginal_threshold : float
        Thresholds in grid cells (see Returns).
    verbose : bool
        Print a compact summary.

    Returns
    -------
    dict
        Per-null arrays have length N (unique nulls).  The key set depends
        only on ``add_resolution_diagnostics`` and ``jacobian_check``, never on
        whether candidates or nulls were found.

        Location
            ``pos`` (N, 3) float: null positions (x, y, z).
            ``cell`` (N, 3) int64: lower-corner indices (i, j, k) of the cell.
            ``q`` (N, 3) float: normalised position in the cell, in [0, 1]^3;
            ``pos[:, 0] = x[i] + q[:, 0] * (x[i+1] - x[i])`` etc.  In a seam cell
            of a periodic axis with n nodes, i = n - 1 and x[i+1] is
            ``x[0] + L``, so ``pos`` can lie between ``x[-1]`` and ``x[0] + L``.
            ``bnorm`` (N,) float: |B| of the interpolant at ``pos``.

        Jacobian and charge
            ``jacobian`` (N, 3, 3): ``J[a, b] = dB_a/dx_b`` of the cell
            interpolant.  For a null exactly on a cell face, edge or node the
            interpolant is only continuous, so J is the one-sided Jacobian of
            the cell that was kept.
            ``detJ`` (N,) float: det J.
            ``null_charge`` (N,) int: its sign, 0 only if det J is exactly 0.
            ``is_singular`` (N,) bool: J is nearly singular, so that rounding or
            interpolation errors can change the charge and the type (see
            ``singular_tol``).  ``n_singular`` counts them.
            ``is_verified`` (N,) bool: every root of the cell of this null is
            accounted for.  False if the cell counts in ``n_cells_uncertified``,
            ``n_cells_root_overflow`` or ``n_cells_degree_mismatch`` (its
            Poincare index differs from the summed charge of its nulls), or if
            ``certify_depth`` is 0.
            ``total_charge`` int: sum of ``null_charge``.  For a fully
            periodic domain with all isolated nulls included, the expected
            sum is zero.  For an open volume the sum need not vanish; when B
            does not vanish on the boundary, it equals the boundary degree.
            ``poincare`` (N,) int32: numerical approximation to the
            topological degree on the containing cell surface, in physical
            orientation.  It should agree with ``null_charge`` for a single
            isolated non-degenerate null, provided the surface integral is
            adequately resolved and B is nonzero on the cell boundary.  A
            close opposite-charge pair may have net index zero;
            ``POINCARE_DEGENERATE`` (99) indicates |B| = 0 at a sampled
            surface point; ``POINCARE_NOT_COMPUTED`` (-99) if disabled.

        Classification (from J, or J - tr(J)I/3 if ``classify_traceless``)
            ``null_type`` (N,) int8: ``NULL_TYPE_*`` (0 unknown, 1 A, 2 B,
            3 As, 4 Bs); see :func:`null_type_name`.  A/As: converging fan,
            charge +1; B/Bs: diverging fan, charge -1.  With
            ``classify_traceless`` and a large divergence the type can
            contradict the charge, which always comes from the raw J.
            ``eigenvalues`` (N, 3) complex, LAPACK order.
            ``spine_vec``, ``fan_normal`` (N, 3): unit axes (arbitrary sign),
            NaN when unclassified.  ``fan_normal`` is the left eigenvector of
            the spine eigenvalue.

        Second Jacobian (only if ``jacobian_check``)
            ``jacobian_fd`` (N, 3, 3): J from second-order finite differences
            at the nodes, interpolated to ``pos``.  The derivatives of the
            trilinear interpolant (``jacobian``) have a first-order error, so in
            a resolved smooth field ``jacobian_fd`` is the more accurate one.
            ``null_type_fd``, ``curlB_vec_fd``, ``current_ratio_fd``: as
            ``null_type``, ``curlB_vec`` and ``current_ratio``, from
            ``jacobian_fd``.
            ``current_ratio_err`` (N,): |curlB_vec - curlB_vec_fd| / ||J||_F, of
            the size of the error of ``current_ratio`` (not a bound).
            ``jacobian_fd_diff`` (N,): ||J - J_fd||_F / ||J||_F.
            ``spine_vec_fd``, ``fan_normal_fd``, ``current_spine_angle_deg_fd``,
            ``fan_tilt_deg_fd``: as without ``_fd``, from ``jacobian_fd``.  In a
            smooth field their error is of second order in the grid spacing.
            ``fan_margin`` (N,): distance of the fan from the radial/spiral
            limit, over ||J||_F; positive for a radial fan, negative for a
            spiral one, NaN without a fan.
            ``type_stable`` (N,) bool: both Jacobians give the same known type
            and the same charge, this is the charge of that type (+1 for A/As,
            -1 for B/Bs), and for both the fan is farther from the
            radial/spiral limit than ``0.5 * jacobian_fd_diff`` (and than 1e-10,
            the tolerance of the eigenvalues).  Where False,
            the grid does not determine the type.  True is agreement of two
            estimates from the same samples, not a proof: both can share an
            error of order h**2, e.g. near a cell edge, so that a nearly
            isotropic fan can be classified as spiral by both.  For nulls
            closer than one cell to a null of opposite charge (see
            ``resolution_name``) True does not guarantee the type either.

        Current and divergence (raw J; curl B, not divided by mu0)
            ``div_residual`` = |tr J| / ||J||_F; ``div_warning`` =
            ``div_residual > div_tol_rel``.
            ``curlB_vec`` (N, 3); ``current_ratio`` = |curl B| / ||J||_F;
            ``is_potential`` = ``current_ratio <= current_tol``.
            ``j_parallel`` (arbitrary sign; use abs), ``j_perp``: components
            of curl B along and across the spine; ``j_parallel_ratio``,
            ``j_perp_ratio``: same divided by |curl B|;
            ``current_spine_angle_deg``: acute angle between curl B and the
            spine axis, 0 (current along the spine) to 90 (current
            perpendicular to the spine) degrees.  If the fan is tilted, a
            current at 90 degrees can lie in the fan plane or out of it; its
            angle to that plane is
            ``arcsin(|curlB_vec . fan_normal| / |curlB_vec|)``.  Axial current
            does not make a null spiral.  The trilinear curl has a first-order
            error, so the angle is meaningless where
            ``current_ratio <= 2 * current_ratio_err``.  There
            ``current_spine_angle_deg_fd`` can be wrong too, unless the current
            is resolved.
            ``fan_tilt_deg``: angle between the spine and the fan normal, 0 for
            a fan perpendicular to the spine.
            ``fan_is_perpendicular``: True for potential nulls or when
            ``j_perp_ratio <= current_tol``; False when unclassified.  With the
            default ``current_tol`` it is False for practically any sampled
            field; ``fan_tilt_deg`` is the continuous measure.

        Resolution (if ``add_resolution_diagnostics``)
            ``nearest_opposite_index`` (N,) int (-1 if none),
            ``nearest_opposite_distance`` (N,) physical distance,
            ``nearest_opposite_distance_cells`` (N,): distance in fractional
            index space (cell + q), i.e. in grid cells along each axis.
            ``resolution_flag`` (N,) int8 and ``resolution_name`` (N,) str:
            resolved (>= resolved_threshold cells), marginal
            (>= marginal_threshold), unresolved, isolated (no opposite charge
            present) or degenerate (charge 0).
            ``opposite_pairs``: list of dicts for the unique nearest-opposite
            pairs (not a one-to-one matching); also as arrays
            ``opposite_pair_index`` (P, 2) and ``opposite_pair_distance_cells``.
            Counts ``n_resolved``, ``n_marginal``, ``n_unresolved``,
            ``n_isolated``, ``n_degenerate`` (per null) and
            ``n_opposite_pairs``, ``n_pair_resolved``, ``n_pair_marginal``,
            ``n_pair_unresolved``; ``min_opposite_distance_cells``;
            ``snapshot_resolution`` (worst pair: unresolved > marginal >
            resolved; "isolated" without pairs; "no_nulls" if N == 0);
            ``hlocal_min`` (N,): min(dx, dy, dz) of each null cell;
            ``resolution_thresholds``.

        Bookkeeping
            ``candidates`` (Nc, 3) int64 sign-change cells; ``counts`` per z
            layer; ``n_candidates``; ``n_candidates_excluded`` (removed by the
            exclusion test); ``n_candidates_refined``;
            ``n_candidates_with_success``, ``n_candidates_failed`` (refined
            cells with and without roots); ``n_newton_attempts``;
            ``n_roots_before_dedup``; ``n_duplicates_removed``;
            ``n_cells_root_overflow``; ``n_cells_uncertified`` (cells with
            sub-boxes undecided at ``certify_depth``);
            ``n_cells_zero_field`` (cells with B = 0 at all vertices, skipped
            and included in ``n_candidates_failed``);
            ``n_cells_degree_mismatch`` (cells whose Poincare index, where
            comparable, differs from the summed charge of their nulls);
            ``timing`` (seconds per stage);
            ``settings`` (parameters actually used).

    Notes
    -----
    * Degenerate nulls (line or sheet nulls, det J = 0, e.g. 2.5D fields) are
      not located: Newton cannot converge to a non-isolated root.  Isolated
      points of them can still be returned, when a start falls on the line or
      rounding makes the root isolated; they are flagged in ``is_singular``.
    * Field values are not validated, so that the routine never pays for an
      extra pass over the data.  Candidate cells with a NaN or infinite
      vertex are skipped before Newton, so non-finite values never produce a
      null, but nulls in the affected cells are silently missed; check the
      input beforehand if it may contain such values.
    """
    t_start = time.perf_counter()
    poincare_diag = _parse_bool(poincare_diag, "poincare_diag")
    remove_duplicates = _parse_bool(remove_duplicates, "remove_duplicates")
    classify = _parse_bool(classify, "classify")
    classify_traceless = _parse_bool(classify_traceless, "classify_traceless")
    jacobian_check = _parse_bool(jacobian_check, "jacobian_check")
    if jacobian_check and not classify:
        raise ValueError("jacobian_check compares null types: it needs classify=True.")
    add_resolution_diagnostics = _parse_bool(
        add_resolution_diagnostics, "add_resolution_diagnostics"
    )
    max_roots_per_cell = operator.index(max_roots_per_cell)
    if max_roots_per_cell < 1:
        raise ValueError("max_roots_per_cell must be >= 1.")
    exclusion_depth = operator.index(exclusion_depth)
    if exclusion_depth < 0:
        raise ValueError("exclusion_depth must be >= 0.")
    max_seed_starts = operator.index(max_seed_starts)
    if max_seed_starts < 0:
        raise ValueError("max_seed_starts must be >= 0.")
    certify_depth = operator.index(certify_depth)
    if not 0 <= certify_depth <= 40:
        raise ValueError("certify_depth must be between 0 and 40.")
    chunk_size = operator.index(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1.")
    poincare_max_depth = operator.index(poincare_max_depth)
    if poincare_max_depth < 0:
        raise ValueError("poincare_max_depth must be >= 0.")
    for name, val in (
        ("b_tol", b_tol),
        ("b_tol_rel", b_tol_rel),
        ("det_tol", det_tol),
        ("det_tol_rel", det_tol_rel),
        ("q_tol", q_tol),
        ("duplicate_tol_factor", duplicate_tol_factor),
        ("root_duplicate_q_tol", root_duplicate_q_tol),
        ("singular_tol", singular_tol),
        ("current_tol", current_tol),
        ("div_tol_rel", div_tol_rel),
        ("resolution_marginal_threshold", resolution_marginal_threshold),
        ("resolution_resolved_threshold", resolution_resolved_threshold),
    ):
        if not (np.isfinite(val) and val >= 0.0):
            raise ValueError(f"{name} must be finite and >= 0.")
    if b_tol == 0.0 and b_tol_rel == 0.0:
        raise ValueError("b_tol and b_tol_rel cannot both be 0.")
    if resolution_marginal_threshold > resolution_resolved_threshold:
        raise ValueError(
            "resolution_marginal_threshold must be <= resolution_resolved_threshold."
        )

    raw = [np.asarray(a) for a in (bx, by, bz)]
    input_dtypes = tuple(a.dtype for a in raw)
    dtype = _resolve_field_dtype(input_dtypes, field_dtype)
    bx, by, bz = (
        _prepare_field_array(a, n, dtype)
        for a, n in zip(raw, ("bx", "by", "bz"), strict=True)
    )
    x = _prepare_coord_array(x, "x")
    y = _prepare_coord_array(y, "y")
    z = _prepare_coord_array(z, "z")
    if bx.shape != by.shape or bx.shape != bz.shape:
        raise ValueError("bx, by, bz must have the same shape (nx, ny, nz).")
    nx, ny, nz = bx.shape
    if (x.size, y.size, z.size) != (nx, ny, nz):
        raise ValueError(
            f"Coordinate sizes must match bx.shape={bx.shape}: "
            f"x.size={x.size}, y.size={y.size}, z.size={z.size}."
        )
    periodic_axes, period, period_cells, extended = _parse_periodic_axes(
        periodic_axes, periods, (bx, by, bz), (x, y, z)
    )
    # The grid, plus a thin block with the seam cells of each periodic axis.
    blocks = [(bx, by, bz, x, y, z, np.zeros(3, dtype=INDEX_DTYPE))]
    blocks += _seam_blocks((bx, by, bz), extended, periodic_axes)
    x, y, z = extended
    t_prep = time.perf_counter() - t_start

    # --- candidates and exclusion ------------------------------------------
    t0 = time.perf_counter()
    found = [_get_candidate_cells(*block[:3]) for block in blocks]
    candidates, counts = found[0]
    if len(blocks) > 1:
        candidates = np.concatenate(
            [c + block[6] for (c, _), block in zip(found, blocks, strict=True)]
        )
        candidates = candidates[np.lexsort(candidates.T)]
        counts = np.bincount(candidates[:, 2], minlength=z.size - 1)
    t_candidates = time.perf_counter() - t0

    t0 = time.perf_counter()
    refine_cells = [c for c, _ in found]
    if exclusion_depth > 0:
        for m, block in enumerate(blocks):
            if len(refine_cells[m]):
                keep = _exclusion_filter(
                    *block[:3],
                    refine_cells[m],
                    exclusion_depth,
                    float(b_tol),
                    float(b_tol_rel),
                )
                refine_cells[m] = np.ascontiguousarray(refine_cells[m][keep])
    n_refined = sum(len(c) for c in refine_cells)
    t_exclusion = time.perf_counter() - t0

    # --- Newton ------------------------------------------------------------
    n_start_slots = n_refined * NEWTON_STARTS_PER_CANDIDATE
    do_parallel = _choose_parallel(
        refine_parallel, n_start_slots, int(parallel_threshold)
    )
    kernel_args = (
        int(max_iter),
        float(b_tol),
        float(b_tol_rel),
        float(q_tol),
        float(det_tol),
        float(det_tol_rel),
        exclusion_depth,
        int(max_seed_starts),
        int(certify_depth),
        max_roots_per_cell,
        float(root_duplicate_q_tol),
    )
    t0 = time.perf_counter()
    (
        pos,
        cell,
        q,
        bnorm,
        jac,
        verified,
        n_with_root,
        n_attempts,
        n_overflow,
        n_uncertified,
        n_zero,
        block_of_null,
    ) = _refine_blocks(blocks, refine_cells, chunk_size, do_parallel, kernel_args)
    t_refine = time.perf_counter() - t0
    n_roots_before_dedup = len(pos)
    if n_overflow:
        warnings.warn(
            f"max_roots_per_cell={max_roots_per_cell} was reached in "
            f"{n_overflow} cell(s); further roots were discarded.  They may be "
            "distinct nulls or repeated convergence to one weakly conditioned "
            "null.  Increase max_roots_per_cell to keep them.",
            RuntimeWarning,
            stacklevel=2,
        )

    # --- duplicates --------------------------------------------------------
    t0 = time.perf_counter()
    detJ = _det3_batch(jac)
    null_charge = np.sign(detJ).astype(int)
    rcond, inv_norm = _jacobian_conditioning(jac, cell, x, y, z)
    if remove_duplicates:
        keep = _remove_duplicate_nulls(
            pos,
            cell,
            q,
            bnorm,
            null_charge,
            rcond,
            inv_norm,
            x,
            y,
            z,
            duplicate_tol,
            float(duplicate_tol_factor),
            period,
            period_cells,
        )
        if len(keep) < len(pos):
            pos, cell, q, bnorm, jac = (v[keep] for v in (pos, cell, q, bnorm, jac))
            detJ, null_charge, rcond = (v[keep] for v in (detJ, null_charge, rcond))
            verified, block_of_null = verified[keep], block_of_null[keep]
    n_dup = n_roots_before_dedup - len(pos)
    singular = ~(rcond > float(singular_tol))
    t_dedup = time.perf_counter() - t0

    # --- Poincare ----------------------------------------------------------
    t0 = time.perf_counter()
    first, inv = _cell_groups(cell)
    if poincare_diag and len(cell):
        cos_tol = math.cos(math.radians(float(poincare_max_angle_deg)))
        pidx = _poincare_per_null(
            blocks, block_of_null, cell, first, inv, poincare_max_depth, cos_tol
        )
        # A cell whose index differs from the charge of its nulls has lost a
        # root or holds a spurious one.
        comparable, q_cell = _degree_check(
            cell[first], inv, pidx[first], null_charge, cell, q, period_cells
        )
        mismatch = comparable & (pidx[first] != q_cell)
        verified = verified & ~mismatch[inv]
    else:
        pidx = np.full(len(cell), POINCARE_NOT_COMPUTED, dtype=np.int32)
        mismatch = np.zeros(len(first), dtype=bool)
    t_poincare = time.perf_counter() - t0

    # --- classification ----------------------------------------------------
    t0 = time.perf_counter()
    cdict = _classify_nulls(
        jac,
        current_tol=current_tol,
        div_tol_rel=div_tol_rel,
        classify_traceless=classify_traceless,
        only_divergence=not classify,
    )
    if jacobian_check:
        jac_fd = _finite_difference_jacobian(
            bx, by, bz, x, y, z, np.ascontiguousarray(cell), q, period > 0.0
        )
        fd = _classify_nulls(
            jac_fd,
            current_tol=current_tol,
            div_tol_rel=div_tol_rel,
            classify_traceless=classify_traceless,
        )
        charge_fd = np.sign(_det3_batch(jac_fd))
        stable = (fd["null_type"] == cdict["null_type"]) & (charge_fd == null_charge)
        stable &= _type_matches_charge(cdict["null_type"], null_charge)
        norm = np.linalg.norm(jac, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.linalg.norm(jac - jac_fd, axis=(1, 2)) / norm
            curl_err = np.linalg.norm(cdict["curlB_vec"] - fd["curlB_vec"], axis=1)
            curl_err /= norm
        margin = _fan_margin(jac, cdict["fan_normal"])
        margin_fd = _fan_margin(jac_fd, fd["fan_normal"])
        clear = np.fmin(np.abs(margin), np.abs(margin_fd)) > np.maximum(
            TYPE_MARGIN_FACTOR * diff, EIGEN_REL_TOL
        )
        cdict.update(
            jacobian_fd=jac_fd,
            null_type_fd=fd["null_type"],
            curlB_vec_fd=fd["curlB_vec"],
            spine_vec_fd=fd["spine_vec"],
            fan_normal_fd=fd["fan_normal"],
            current_spine_angle_deg_fd=fd["current_spine_angle_deg"],
            fan_tilt_deg_fd=fd["fan_tilt_deg"],
            current_ratio_fd=fd["current_ratio"],
            current_ratio_err=curl_err,
            jacobian_fd_diff=diff,
            fan_margin=margin,
            type_stable=stable & clear & (cdict["null_type"] != NULL_TYPE_UNKNOWN),
        )
    t_classify = time.perf_counter() - t0

    result = {
        "pos": pos,
        "cell": cell,
        "q": q,
        "bnorm": bnorm,
        "jacobian": jac,
        "detJ": detJ,
        "null_charge": null_charge,
        "is_singular": singular,
        "n_singular": int(np.count_nonzero(singular)),
        "is_verified": verified,
        "total_charge": int(null_charge.sum()),
        "poincare": pidx,
        **cdict,
        "candidates": candidates,
        "counts": counts,
        "n_candidates": len(candidates),
        "n_candidates_excluded": int(len(candidates) - n_refined),
        "n_candidates_refined": n_refined,
        "n_candidates_with_success": int(n_with_root),
        "n_candidates_failed": int(n_refined - n_with_root),
        "n_newton_attempts": int(n_attempts),
        "n_roots_before_dedup": int(n_roots_before_dedup),
        "n_duplicates_removed": int(n_dup),
        "n_cells_root_overflow": int(n_overflow),
        "n_cells_uncertified": int(n_uncertified),
        "n_cells_zero_field": int(n_zero),
        "n_cells_degree_mismatch": int(np.count_nonzero(mismatch)),
    }

    t0 = time.perf_counter()
    if add_resolution_diagnostics:
        _add_resolution_diagnostics(
            result,
            x,
            y,
            z,
            resolved_threshold=float(resolution_resolved_threshold),
            marginal_threshold=float(resolution_marginal_threshold),
            period=period,
            period_cells=period_cells,
        )
    t_resolution = time.perf_counter() - t0

    result["timing"] = {
        "prepare_s": t_prep,
        "candidate_s": t_candidates,
        "exclusion_s": t_exclusion,
        "refine_s": t_refine,
        "dedup_s": t_dedup,
        "poincare_s": t_poincare,
        "classify_s": t_classify,
        "resolution_s": t_resolution,
        "total_s": time.perf_counter() - t_start,
    }
    result["settings"] = {
        "max_iter": int(max_iter),
        "b_tol": float(b_tol),
        "b_tol_rel": float(b_tol_rel),
        "q_tol": float(q_tol),
        "det_tol": float(det_tol),
        "det_tol_rel": float(det_tol_rel),
        "exclusion_depth": exclusion_depth,
        "max_seed_starts": max_seed_starts,
        "certify_depth": certify_depth,
        "poincare_diag": poincare_diag,
        "poincare_max_depth": poincare_max_depth,
        "poincare_max_angle_deg": float(poincare_max_angle_deg),
        "remove_duplicates": bool(remove_duplicates),
        "duplicate_tol": None if duplicate_tol is None else float(duplicate_tol),
        "duplicate_tol_factor": float(duplicate_tol_factor),
        "classify": bool(classify),
        "current_tol": float(current_tol),
        "div_tol_rel": float(div_tol_rel),
        "classify_traceless": bool(classify_traceless),
        "singular_tol": float(singular_tol),
        "jacobian_check": jacobian_check,
        "periodic_axes": periodic_axes,
        "periods": tuple(float(v) for v in period),
        "period_cells": tuple(int(v) for v in period_cells),
        "nstarts": NEWTON_STARTS_PER_CANDIDATE,
        "max_roots_per_cell": max_roots_per_cell,
        "root_duplicate_q_tol": float(root_duplicate_q_tol),
        "field_dtype": str(bx.dtype),
        "field_input_dtypes": tuple(str(d) for d in input_dtypes),
        "field_layout": "C"
        if _is_c_layout(bx)
        else ("F" if bx.flags["F_CONTIGUOUS"] else "strided"),
        "refine_parallel": bool(do_parallel),
        "num_threads": int(numba.get_num_threads()) if do_parallel else 1,
        "chunk_size": chunk_size,
        "n_newton_start_slots": int(n_start_slots),
    }

    if verbose:
        tm = result["timing"]
        print(
            f"[null finder] candidates: {result['n_candidates']} "
            f"(excluded {result['n_candidates_excluded']}, "
            f"refined {result['n_candidates_refined']})"
        )
        print(
            f"[null finder] refine: {'parallel' if do_parallel else 'serial'}, "
            f"cells with roots {n_with_root}, roots {n_roots_before_dedup}, "
            f"duplicates removed {n_dup}"
        )
        if n_uncertified:
            print(
                f"[null finder] {n_uncertified} cell(s) with sub-boxes undecided "
                f"at certify_depth={certify_depth} (degenerate nulls or "
                "near-coincident pairs)"
            )
        if n_zero:
            print(f"[null finder] {n_zero} cell(s) with B = 0 everywhere, skipped")
        if result["n_singular"]:
            print(
                f"[null finder] {result['n_singular']} near-singular null(s) "
                "(see is_singular)"
            )
        if n_overflow:
            print(
                "[null finder] WARNING: max_roots_per_cell reached in "
                f"{n_overflow} cell(s)"
            )
        print(
            f"[null finder] unique nulls: {len(pos)}  "
            f"(total charge {result['total_charge']})"
        )
        print("[null finder] timing [s]:")
        for key, value in tm.items():
            print(f"    {key.removesuffix('_s'):<11} {value:.5f}")
        if add_resolution_diagnostics:
            print(
                f"[null finder] pair resolution: {result['snapshot_resolution']} "
                f"(min d_opp = {result['min_opposite_distance_cells']:.5f} cells, "
                f"pairs resolved/marginal/unresolved = {result['n_pair_resolved']}/"
                f"{result['n_pair_marginal']}/{result['n_pair_unresolved']})"
            )

    return result
