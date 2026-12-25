# nullfinder-proto

A parallel Python toolkit to find and classify magnetic null points in MHD simulations on Cartesian (uniform or stretched) grids.

The field is represented by its trilinear interpolant in every grid cell.
Null points are the roots of that interpolant, located with a multi-start
Newton method, and everything reported about them (Jacobian, eigenvalues,
null type, spine and fan, currents) comes from the same local representation,
so the results are mutually consistent.

**Author:** 
- Daniel Nóbrega-Siverio (Université Paris-Saclay, CEA, AIM; Rosseland Centre for Solar Physics, University of Oslo).

**Contributors:**

- Fernando Moreno-Insertis (Instituto de Astrofísica de Canarias; Universidad de
  La Laguna).
- Claude Opus 5.5 (Anthropic), AI assistant: code review, bug fixes, testing,
  packaging and documentation.
- ChatGPT (OpenAI), AI assistant: algorithm development, numerical optimization,
  code review and documentation.

## Features

- **Verified multi-root search.** Sign-change candidates, an exclusion test
  (Bernstein subdivision), and multi-start Newton, followed by a
  verification step: every surviving cell is subdivided until each sub-box
  is shown to hold no null (Bernstein or Krawczyk test) or exactly one
  (Krawczyk test), and any such null that Newton missed is computed. In a
  verified cell every null of the trilinear interpolant is thus accounted
  for, including several per cell and close pairs. The subdivision is limited
  in depth and in work: the cells left undecided, mostly near degenerate nulls
  and nearly coincident pairs, are counted in `n_cells_uncertified`. The tests
  run in ordinary floating-point arithmetic, without directed rounding, so
  this is a numerical verification rather than a formal proof.
- **Scale invariant.** All tolerances are relative by default: results do not
  depend on the field or length units.
- **Any grid orientation and memory layout.** Increasing or decreasing axes,
  C, Fortran or strided arrays, float32 or float64, without copying.
- **Classification.** A, B, As, Bs types (Lau & Finn 1990), spine axis, fan
  normal, current parallel/perpendicular to the spine and the angle between
  them, potential test, divergence residual.
- **Topology checks.** Topological charge `sign(det J)`, an adaptive Poincaré
  index per null cell, and the distance (in grid cells) from each null to the
  nearest null of opposite charge, flagged as resolved / marginal / unresolved.
- **Fast and memory-bounded.** Numba-parallel kernels, chunked refinement.

## License and citation

nullfinder-proto is released under the **[BSD 3-Clause License](LICENSE)**.

If you use nullfinder-proto in scientific research, please cite the repository. Citation information is available in [`CITATION.cff`](CITATION.cff).
## Installation

Install directly from GitHub:
```bash
pip install git+https://github.com/dnobrega/nullfinder-proto.git
```
Or clone the repository:
```bash
git clone https://github.com/dnobrega/nullfinder-proto.git
cd nullfinder-proto
pip install -e ".[test]"
```

Requires Python ≥ 3.10, NumPy, SciPy and Numba. The first call compiles the
kernels (a few seconds); compiled code is cached on disk afterwards. If the
package directory is read-only, set `NUMBA_CACHE_DIR` to a writable folder.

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

See the docstring of `find_magnetic_nulls` for every parameter and every key
of the result dictionary, and `examples/random_field_demo.py` for a complete,
self-contained run.

## Conventions (please read)

**Co-located data.** The three magnetic-field components `bx`, `by`, and `bz`
must be sampled at the **same grid nodes** `(x[i], y[j], z[k])`.
The caller is responsible for supplying co-located field components and
coordinates consistent with their locations.

**Indexing.** Arrays have shape `(nx, ny, nz)` and are accessed as
`arr[i, j, k]`. Coordinates are 1D, finite and strictly monotonic.

**Jacobian and charge.** `J[a, b] = dB_a/dx_b` of the cell interpolant.
`null_charge = sign(det J)`: A and As nulls have charge +1, B and Bs nulls −1.
Nulls with a nearly singular `J` are flagged in `is_singular`: their charge
and type are not reliable. Keep the others with `~res["is_singular"]`.
For a null lying exactly on a cell face, edge or node the interpolant is only
continuous there, so `J` is the one-sided Jacobian of the cell that was kept.

**Axes, not directions.** `spine_vec` and `fan_normal` are eigenvectors and
have arbitrary sign; so does `j_parallel` (use its absolute value).

**Periodic domains.** Only cells between existing nodes are scanned, so the
seam cells of a periodic axis are skipped. Use `pad_periodic` first:

```python
from nullfinder_proto import pad_periodic

padded = pad_periodic(bx, by, bz, x, y, z, axes=(0, 1))
res = find_magnetic_nulls(*padded, periodic_axes=(0, 1))
```

With `periodic_axes`, a null on the seam plane is listed once and the distances
between nulls are to the nearest periodic image. Omit `pad_periodic` if the last
node layer of those axes already repeats the first one.

**Type reliability (optional).** The derivatives of the trilinear interpolant
have a first-order error, which can turn a radial null into a spiral one or add
a spurious current, even when the nulls are well separated. With
`find_magnetic_nulls(..., jacobian_check=True)` the Jacobian of each null is also
computed from second-order finite differences at the nodes around it
(`jacobian_fd`, `null_type_fd`, `current_ratio_fd`), and `type_stable` tells
whether both give the same type and charge, with the fan clearly away from the
limit between radial and spiral (`fan_margin`).

To select the nulls whose type can be trusted (for a periodic field, use the
padded arrays and `periodic_axes` as above):

```python
res = find_magnetic_nulls(bx, by, bz, x, y, z, jacobian_check=True)
separated = np.isin(res["resolution_name"], ["resolved", "isolated"])
reliable = res["is_verified"] & ~res["is_singular"] & res["type_stable"] & separated
```

## Diagnostics and how to read them

| Key | Meaning |
|---|---|
| `poincare` | Numerical approximation to the topological degree of B/‖B‖ over the cell surface, refined adaptively. For an isolated, non-degenerate null it should agree with `null_charge` if the surface integral is adequately resolved and B does not vanish on the cell boundary. Opposite-charge pairs in a cell can cancel (net degree 0). The sentinel 99 means B = 0 at a sampled surface point. The index belongs to the cell: `topology_report` counts each cell once and compares the index with the summed charge of its nulls, leaving out cells with a null on their surface or with det J = 0. |
| `is_singular` | The smallest singular value of the Jacobian (per grid cell) is below about `singular_tol = 1e-6` times the largest. Typical of line and sheet nulls, which rounding in float32 data turns into apparently regular nulls. The flag changes nothing else. |
| `is_verified` | Every root of the cell of this null is accounted for. False in cells counted in `n_cells_uncertified`, `n_cells_root_overflow` or `n_cells_degree_mismatch` (Poincaré index different from the summed charge of the cell), and everywhere with `certify_depth=0`. |
| `nearest_opposite_distance_cells` | Distance to the nearest opposite-charge null in fractional index space (`cell + q`), i.e. in grid cells along each axis, also on stretched or anisotropic grids. |
| `resolution_name` | `resolved` (≥ 1 cell), `marginal` (0.5–1), `unresolved` (< 0.5), `isolated` (no opposite charge present), `degenerate` (charge 0). Thresholds are parameters. |
| `type_stable` | Only with `jacobian_check=True`. The trilinear and the finite-difference Jacobians give the same known type and charge, type and charge are consistent with each other, and for both the fan is farther from the radial/spiral limit (`fan_margin`) than half their difference (`jacobian_fd_diff`). Both Jacobians can agree on a spurious spiral when the fan is nearly isotropic; the margin catches most of these cases, but not all: near a cell edge both can share the same error. True means agreement of two estimates, not a proof. Where False, the grid does not determine the type. When reporting fractions of spiral and radial nulls, give the undetermined ones too: the filter does not discard both families in the same proportion. In a smooth, resolved field `null_type_fd` is the more accurate one. Read it together with `resolution_name`: for `unresolved` nulls the type is not reliable even where `type_stable` is True, because both Jacobians vary within the cell. |
| `current_ratio` | ‖curl B‖ / ‖J‖_F, from 0 to √2. The trilinear interpolant adds a spurious current of first order in the grid spacing, so `is_potential` (`current_tol = 1e-8`) is False for practically any sampled field; with `jacobian_check=True`, `current_ratio_err` (difference of the two curl vectors over ‖J‖_F) is of the size of that error. It is an empirical estimate, not a bound. |
| `div_residual` | ‖tr J‖ / ‖J‖_F. The trilinear interpolant is not pointwise solenoidal even for discretely solenoidal data; values of a few × 1e-2 are normal for turbulence-like fields. `div_warning` uses `div_tol_rel = 0.1`. |
| `current_spine_angle_deg` | Acute angle between `curl B` and the spine axis. 0° means current along the spine; it does not make the null spiral by itself. 90° means current perpendicular to the spine; if the fan is tilted (`fan_tilt_deg`), it can lie in the fan plane or out of it. The direction of a weak current is not reliable with the trilinear Jacobian: where `current_ratio <= 2 * current_ratio_err`, use `current_spine_angle_deg_fd` (with `jacobian_check=True`). |
| `fan_tilt_deg` | Angle between the spine and the fan normal: 0° for a fan perpendicular to the spine. `fan_is_perpendicular` compares with `current_tol` and is False for practically any sampled field; use this angle instead. |
| `total_charge` | Sum of detected null charges. For a fully periodic domain with all isolated nulls accounted for, the net charge is expected to be zero. In an open volume, the total charge need not vanish: when B is nonzero on the boundary, it equals the degree of the field-direction map on that boundary. |


## Warnings

- The finder detects magnetic null points of the trilinear interpolant,
  including multiple nulls within the same grid cell. However, 
  the detection and characterization of degenerate nulls are not guaranteed.
  Degenerate nulls and near-coincident pairs (in our tests, closer than
  about 0.005 cells) may not be verified at the default `certify_depth=12`;
  such nulls are usually still found, and the cells are counted in
  `n_cells_uncertified`.  A larger `certify_depth` verifies closer pairs at
  little cost. Near line or sheet nulls (e.g. 2.5D fields or ideal current
  sheets) the work per cell is capped, and the cells that reach the cap are
  counted there too; `certify_depth=0` turns the verification off.

- Cells with B = 0 at all eight vertices are skipped and counted in
  `n_cells_zero_field`. The surface of such a field-free region can still
  return nulls, most of them marked in `is_singular`.

- The user is responsible for providing finite magnetic-field
  values. To avoid an additional full-volume validation pass,
  cells containing NaN or Inf at any vertex are skipped.
  Consequently, nulls located within those cells may be missed.

## Performance and benchmarks

### Strong scaling

The current `nullfinder-proto` implementation was benchmarked on the
14-null analytic magnetic field of Olshevsky et al. (2020), sampled on a
`1024³` grid (`float32`, approximately 12.9 GB of field data). Measurements
were made on Apple Silicon (18 cores) using Numba with **TBB**, dynamic
scheduling (`chunksize=4`), and seven timed repetitions after warm-up. Times
are medians for the **complete null search** (not just the candidate scan), excluding
field generation and JIT compilation. All runs recovered and correctly
classified the 14 nulls, with the default verification step on; the
candidate scan takes over 98% of the time.

| Numba threads | Time (s) | Speedup | Parallel efficiency |
|---:|---:|---:|---:|
| 1 | 0.852 | 1.00× | 100% |
| 2 | 0.433 | 1.97× | 98% |
| 4 | 0.222 | 3.84× | 96% |
| 8 | 0.130 | 6.57× | 82% |
| 16 | **0.070** | **12.23×** | **76%** |

The scan uses a compact bit mask (approximately one bit per cell); at this
resolution its mask requires about 134 MB. These timings are specific to the
analytic field and hardware. Real MHD fields can have different candidate
densities and performance characteristics.

### Numerical validation

[`benchmarks/olshevsky2020_null_benchmark.ipynb`](benchmarks/olshevsky2020_null_benchmark.ipynb)
compares the detected nulls with the 14 known positions and optionally with the
[Chiti (2020) null finder](https://github.com/FedericaChiti/Null_Finder).
Chiti's code is not included: set `CHITI_PATH` in the notebook to run that
comparison. Its null classifications are calculated separately in the
notebook, rather than by the Chiti finder itself.

Table A.1 of Olshevsky et al. (2020) lists `Y₂ = 0.0117`, whereas its
reported null positions 10 and 12 are reproduced using `Y₂ = 0.117`;
the benchmark uses the latter value. With one-to-one matching tolerance
`MATCH_TOL_CELLS = 0.5`, our finder gives:

| N³ | Found | Matched (of 14) | Mean error | Max error | Types correct | Types correct (`null_type_fd`) |
|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 12 | 11 | 3.07×10⁻² | 1.21×10⁻¹ | 8 | 9 |
| 64³ | 14 | 14 | 5.79×10⁻³ | 1.77×10⁻² | 11 | 14 |
| 80³ | 14 | 14 | 4.35×10⁻³ | 1.18×10⁻² | 14 | 14 |
| 512³ | 14 | 14 | 1.06×10⁻⁴ | 3.29×10⁻⁴ | 14 | 14 |

The trilinear types depend on where each null falls inside its cell, so they do
not improve monotonically with resolution.

These values are the same with and without the verification step, and no
cell is left unverified at any resolution. The exact nulls not recovered at
20³ are therefore absent from the trilinear interpolant at that resolution,
not missed by the search.

### Reproduce the benchmarks

The thread-scaling script records the time per stage, speedup and parallel
efficiency. It writes CSV and PNG outputs to the Git-ignored
`benchmarks/results/` directory by default.

```bash
# Reproduce the 1024³ strong-scaling configuration (TBB must be installed).
python benchmarks/thread_scaling.py --n 1024 --threads 1,2,4,8,16 \
  --repeat 7 --threading-layer tbb --chunksize 4

# Optional comparison with Chiti at 512³.
python benchmarks/thread_scaling.py --n 512 --dtype float64 \
  --chiti path/to/null_finder.py
```

OpenMP and other Numba backends remain supported; TBB is **optional**.
Positive `--chunksize` values enable dynamic scheduling only with TBB.
To switch threading backends, start a new Python process.

## Experimental Apple Metal benchmark

An optional, **completed feasibility experiment** in
[`benchmarks/metal_candidate_scan.py`](benchmarks/metal_candidate_scan.py)
compares three GPU candidate-scan strategies (`mask`, `compact`, `column`) with
Numba on Apple Silicon. It is **not** a GPU implementation of the complete null
finder, and MLX is **not required** to install or use `nullfinder-proto`.

See [the experiment report](benchmarks/METAL_EXPERIMENT.md) for measured results,
reproduction commands and the distinction between MLX-backed shared buffers and
NumPy inputs. The experiment is retained for reference, not recommended as the
default backend for analyzing stored MHD snapshots.


## References

- Lau, Y.-T. & Finn, J. M. 1990, ApJ, 350, 672 — A/B null types.
- Parnell, C. E., Smith, J. M., Neukirch, T. & Priest, E. R. 1996, Phys.
  Plasmas, 3, 759 — classification of linear nulls.
- Haynes, A. L. & Parnell, C. E. 2007, Phys. Plasmas, 14, 082107 — trilinear
  null finding.
- Olshevsky, V., Pontin, D. I., Williams, B., et al. 2020, A&A, 644, A150 —
  comparison of null-finding methods and analytic benchmark field.
- Van Oosterom, A. & Strackee, J. 1983, IEEE Trans. Biomed. Eng., 30, 125 —
  solid angle of a triangle (Poincaré index).

## Acknowledgements

This research has been supported by the European Research Council through the
Synergy Grant number 810218 ("The Whole Sun", ERC-2018-SyG); by the Centre
National d'Etudes Spatiales (CNES) Solar Orbiter project; by the Research
Council of Norway through its Centres of Excellence scheme, project number
262622; and by grant CEX2025-001609-S, awarded to the Instituto de Astrofísica
de Canarias under the Severo Ochoa Centre of Excellence program and funded by
MICIU/AEI/10.13039/501100011033.


