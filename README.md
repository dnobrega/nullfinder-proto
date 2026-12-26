# nullfinder-proto

A parallel Python toolkit to find and classify magnetic null points in MHD simulations on Cartesian (uniform or stretched) grids.

Null points are located as the roots of the trilinear interpolant of the field
in every grid cell. Their Jacobian, type, spine, fan and current are obtained
from the same interpolant, so the results are mutually consistent.

- **Several nulls per cell.** Sign-change candidates, an exclusion test and
  multi-start Newton, followed by a numerical verification that every null of
  each cell has been found. Cells that cannot be verified are counted.
- **Classification.** A, B, As and Bs types, spine axis, fan normal, current and
  divergence.
- **Checks.** Topological charge, Poincaré index, distance to the nearest null of
  opposite charge and, optionally, reliability of the type.
- **Any Cartesian grid.** Uniform or stretched, increasing or decreasing axes,
  periodic or not, C or Fortran order, float32 or float64.
- **Fast.** Numba-parallel: a 1024³ grid takes [less than 0.1 s](benchmarks/README.md)
  with 16 threads in a field with few nulls.

## Installation

Requires Python ≥ 3.10, NumPy, SciPy and Numba:

```bash
pip install git+https://github.com/dnobrega/nullfinder-proto.git
```

Append a tag to the address (`...nullfinder-proto.git@0.3.3`) to install a given
release, for instance in a reproducible analysis.

The first call compiles the kernels (a few seconds); compiled code is cached on
disk afterwards. If the package directory is read-only, set `NUMBA_CACHE_DIR` to
a writable folder.

To modify the package, clone the repository and run `pip install -e ".[dev]"`,
which adds pytest and Ruff.

## Quick start

```python
import numpy as np
from nullfinder_proto import find_magnetic_nulls, topology_report

# Components sampled at the same nodes (x[i], y[j], z[k]), shape (nx, ny, nz)
x = y = z = np.linspace(-1.0, 1.0, 8)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
bx, by, bz = X, 2 * Y, -3 * Z

res = find_magnetic_nulls(bx, by, bz, x, y, z)

res["pos"]  # (N, 3) null positions: here one null, at the origin
res["null_type"]  # 1 = A, 2 = B, 3 = As, 4 = Bs, 0 = unknown: here 2
res["null_charge"]  # +1 / -1: here -1
res["spine_vec"], res["fan_normal"]
res["nearest_opposite_distance_cells"], res["resolution_name"]

report = topology_report(res)
```

Every parameter and every key of the result is described in the docstrings:
`help(find_magnetic_nulls)` and `help(topology_report)`.
[`examples/random_field_demo.py`](examples/random_field_demo.py) is a complete run
on a periodic random field.

## Using it with simulation data

- **Same nodes for the three components.** Centre staggered fields first, and
  give the coordinates of those nodes: 1D, finite and strictly monotonic, in the
  same length unit.
- **Finite values.** The data are not validated, to avoid an extra pass over the
  volume. Cells with NaN or Inf at a vertex are skipped without a warning.
- **Periodic axes.** Name them in `periodic_axes` (0 = x, 1 = y, 2 = z). The cells
  between the last and the first node are then searched too, a null on the seam is
  listed once and distances use the nearest image:

```python
# Periodic in x and y, open in z
x = y = np.linspace(0, 2 * np.pi, 16, endpoint=False)
z = np.linspace(-1, 1, 8)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
bx, by, bz = np.sin(Y + 0.2), Z, np.sin(X + 0.3)

res = find_magnetic_nulls(bx, by, bz, x, y, z, periodic_axes=(0, 1))

res["pos"]  # four nulls, three of them between the last and the first nodes
```

The last node must not repeat the first one; if it does, remove that layer. The data
must cover the whole period: a subdomain is not periodic. For a stretched axis, give
the period: `periods={0: Lx}`.

## Before interpreting the results

1. **The nulls are those of the interpolated field.** Structure below the grid
   scale is not represented. Line and sheet nulls (e.g. 2.5D fields) are not
   located; isolated points of them can appear, flagged in `is_singular`.
2. **Check the completeness counters**, also when no null is found:
   `topology_report` prints them. `is_verified` tells whether every null of the
   cell is accounted for.
3. **The type needs more resolution than the position.** The derivatives of the
   interpolant have a first-order error, which can turn a radial null into a
   spiral one. `jacobian_check=True` compares them with second-order finite
   differences.
4. **So does the current.** The interpolant adds a spurious current: do not
   interpret its direction where `current_ratio <= 2 * current_ratio_err`.
5. **The total charge must be zero only in a fully periodic domain.** In an open
   volume it can have any value.

This selects the nulls whose type can be used, for instance, in statistics (omit
`periodic_axes` if the volume is open):

```python
res = find_magnetic_nulls(
    bx, by, bz, x, y, z, periodic_axes=(0, 1), jacobian_check=True
)
separated = np.isin(res["resolution_name"], ["resolved", "isolated"])
reliable = res["is_verified"] & ~res["is_singular"] & res["type_stable"] & separated
```

The other nulls belong to the interpolated field too, but their type is not
determined, or they may be an effect of the resolution (`unresolved`) or of a
degenerate field (`is_singular`). Count them too when giving fractions of each type.

**[Reading the diagnostics](docs/diagnostics.md)** explains each of these
quantities and how to read `topology_report`.
**[Benchmarks](benchmarks/README.md)** contains the validation against an analytic
field and the performance measurements.

## References

- Lau, Y.-T. & Finn, J. M. 1990, ApJ, 350, 672 — A/B null types.
- Parnell, C. E., Smith, J. M., Neukirch, T. & Priest, E. R. 1996, Phys.
  Plasmas, 3, 759 — classification of linear nulls.
- Haynes, A. L. & Parnell, C. E. 2007, Phys. Plasmas, 14, 082107 — trilinear
  null finding.

## Authors, license and citation

**Author:**

- Daniel Nóbrega-Siverio (Université Paris-Saclay, CEA, AIM; Rosseland Centre for Solar Physics, University of Oslo).

**Contributors:**

- Fernando Moreno-Insertis (Instituto de Astrofísica de Canarias; Universidad de
  La Laguna).
- Claude Opus 5.5 (Anthropic), AI assistant: code review, bug fixes, testing,
  packaging and documentation.
- ChatGPT (OpenAI), AI assistant: algorithm development, numerical optimization,
  code review and documentation.

Released under the [BSD 3-Clause License](LICENSE). If you use nullfinder-proto in
scientific research, please cite the repository: see [`CITATION.cff`](CITATION.cff).

## Acknowledgements

This research has been supported by the European Research Council through the
Synergy Grant number 810218 ("The Whole Sun", ERC-2018-SyG); by the Centre
National d'Etudes Spatiales (CNES) Solar Orbiter project; by the Research
Council of Norway through its Centres of Excellence scheme, project number
262622; and by grant CEX2025-001609-S, awarded to the Instituto de Astrofísica
de Canarias under the Severo Ochoa Centre of Excellence program and funded by
MICIU/AEI/10.13039/501100011033.
