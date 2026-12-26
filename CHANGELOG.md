# Changelog

## 0.3.3 — 2026-12-26

### Fixed
- A null outside the grid by about 1e-7 cells could still be listed on the boundary
  if Newton stopped at the face, because |B| was already within the tolerance there.
  The last Newton step is now also applied to the roots found inside the cell.
- Documentation: the finite-difference angle of a weak current is not reliable
  either; with only two nodes in an open axis, both Jacobians share the derivatives
  along that axis, not all of them; a mismatch of the Poincaré index can come from
  the sampling of the surface.

### Changed
- Positions are more accurate, above all in close pairs.  They change by less than
  1e-10 cells for well-separated nulls.  A null on an edge or face can be assigned to
  another of the cells that share it, with its one-sided Jacobian.

## 0.3.2 — 2026-12-25

### Fixed
- A null outside the grid, or outside a cell, by up to 1e-6 cells could be listed
  on the face as verified; and some nulls exactly on a face, as in fields that are
  symmetric about the boundary, were missed (their cells were counted in
  `n_cells_uncertified`).  A root is now kept if it lies in the cell to within the
  rounding error of its position.
- The period of a stretched periodic axis with coordinates far from the origin was
  inferred as if the axis were uniform (0.3.1).  An axis is now uniform if its
  spacing is constant to 0.1 %; otherwise `periods` is required.
- `type_stable` could be True for a fan at the limit between radial and spiral to
  within the tolerance of the eigenvalues (1e-10).
- Integer options such as `certify_depth` were truncated, so that 0.9 disabled the
  verification; they now raise an error.  `duplicate_tol_factor` and
  `root_duplicate_q_tol` must be finite and non-negative, like the other
  tolerances.
- The source distribution lacked the files needed to run its tests, and the
  documentation.

### Changed
- README: the periodic example uses a periodic field (it closed a linear one), and
  the installation of a given release is explained.
- The error for a repeated last layer mentions `periods`, for grids of distinct
  nodes with equal values in both layers.
- Documentation: pairs at zero distance on a face, angle of a current that is not
  significant, axes with two nodes, rounding of the reference positions of the
  benchmark, and all keys of `topology_report`.

## 0.3.1 — 2026-12-25

### Fixed
- `periodic_axes` rejected valid grids if the field is symmetric about the seam,
  because the last node layer is then equal to the first one.  The check for a
  repeated layer now also compares the layers next to them, and is skipped if
  `periods` gives the period.
- Uniform periodic axes stored in float32 were rejected as non-uniform because of
  rounding.
- An infinite period, or a non-integer axis such as 0.9, was accepted.
- Documentation: total charge of an open volume, nulls left out by the
  selection of reliable types, keys missing from the report, and pairs of
  opposite charge at zero distance.

## 0.3.0 — 2026-12-25

### Added
- `periodic_axes` searches the cells between the last and the first node of each
  periodic axis inside `find_magnetic_nulls`.  Only the two node layers of each
  seam are copied, not the volume, so its cost is negligible.
- `periods`: period lengths, for stretched periodic axes.
- Warning if the field jumps between the last and the first layers of a periodic
  axis, as when the data cover only a part of the period.

### Removed
- `pad_periodic`, which copied the whole volume and took longer than the search.
  Pass the original arrays with `periodic_axes`.
- Arrays whose last layer repeats the first one are no longer accepted with
  `periodic_axes`: they raise an error that asks to remove that layer.

Results and run time without periodic axes are unchanged.

## 0.2.2 — 2026-12-25

### Fixed
- `type_stable` also requires the charge to be the one of the type (+1 for
  A/As, −1 for B/Bs).  With `classify_traceless=True` and a large divergence,
  a null could be of type B with charge +1 and still be marked as stable.
  `topology_report` counts these nulls in `n_type_differ`.
- Documentation of `current_spine_angle_deg`: a current perpendicular to the
  spine can lie in the plane of a tilted fan or out of it.  README and
  docstring said that it is always out of it.
- README: the example that selects reliable types did not run after the
  previous ones, because it needs `jacobian_check=True`; the option of the
  notebook for Chiti's finder is `CHITI_PATH`; the verification is described
  with its limits.  The first example is now complete.

### Changed
- Shorter README.  How to interpret the results is now in
  `docs/diagnostics.md`, and validation and performance in
  `benchmarks/README.md`.
- Docstring of `topology_report`: all parameters and the split of the unstable
  types.
- Benchmark notebook: add 64³ and the types from the finite-difference
  Jacobian, so that it reproduces the validation table.
- Remove from the README two figures without a reproducible recipe (an example
  of the angle of a weak current and the coverage of `current_ratio_err`).

### Tests
- The Python examples of the documentation are run in order, and its relative
  links are checked.

## 0.2.1 — 2026-12-18

### Added
- `fan_tilt_deg`: angle between the spine and the fan normal.
- With `jacobian_check=True`: `spine_vec_fd`, `fan_normal_fd`,
  `current_spine_angle_deg_fd` and `fan_tilt_deg_fd`, from the
  finite-difference Jacobian.  The direction of a weak current from the
  trilinear Jacobian can be wrong by tens of degrees; in a test field with
  axial current, sampled on faces and centred with the Bifrost operators,
  the finite-difference angle matched the exact one and the native curl.

### Changed
- Documentation of `current_spine_angle_deg`: axial current does not imply a
  spiral null, 90° does not imply current in a tilted fan, and the angle is
  not reliable where `current_ratio <= 2 * current_ratio_err`.
- `topology_report` prints "cells with incomplete certification" instead of
  "cells with undecided boxes": the count also includes proven roots that
  could not be stored.

## 0.2.0 — 2026-12-18

### Added
- **Verification of every null** (`certify_depth`, default 12).  After
  Newton, each refined cell is bisected until every sub-box is shown to hold
  no root (Bernstein or Krawczyk test) or exactly one (Krawczyk test); a
  root found this way that Newton missed is computed inside its sub-box.
  Boxes next to a known root are settled with a Krawczyk test centred on
  that root.  The tests run in ordinary floating-point arithmetic, without
  directed rounding: a numerical verification, not a formal proof.  Cells
  with sub-boxes still undecided at `certify_depth` are counted in the new
  result key `n_cells_uncertified`.  Before this, multi-start Newton missed
  about one null in 3×10⁴ in white noise (close pairs in one Newton basin,
  and seeds dropped by the `max_seed_starts` cap); none are missed now.

- `periodic_axes`: a null on the seam plane of a padded periodic axis is
  listed once, and distances between nulls are to the nearest image.
- `jacobian_check` (off by default): a second Jacobian of each null from
  second-order finite differences at the nodes (`jacobian_fd`,
  `null_type_fd`, `curlB_vec_fd`, `current_ratio_fd`), the error estimate
  `current_ratio_err`, `jacobian_fd_diff`, `fan_margin` (distance from the
  radial/spiral limit) and `type_stable`, which also requires the fan to be
  clear of that limit, so that a spiral type on which both Jacobians agree
  by chance is flagged.
- `n_cells_degree_mismatch`: cells whose Poincaré index differs from the
  summed charge of their nulls.  Their nulls are not `is_verified`.
- `topology_report` splits unstable types into differing, unknown and near
  the radial/spiral limit, and prints the occupied cells with unverified
  nulls (`n_cells_unverified`) apart from the cells with undecided boxes.
- `is_singular` (per null), `n_singular` and the parameter `singular_tol`
  (default 1e-6).  They flag nulls whose Jacobian is nearly singular, so that
  charge and type are not reliable; the flag changes nothing else.
- `is_verified` (per null): every root of its cell is accounted for.
- `n_cells_zero_field`: cells with B = 0 at all vertices, now skipped.
- `topology_report` returns and prints the cells not verified, with
  discarded roots or with B = 0, and the near-singular nulls; it also returns
  `n_cells`, `n_cells_poincare_valid` and `n_cells_poincare_disagree`.

### Fixed
- A root that the verification proved distinct from the known ones, but that
  was then dropped as a duplicate (`root_duplicate_q_tol`), left its cell
  counted as verified.  The cell now counts in `n_cells_uncertified`, also
  with `poincare_diag=False`.
- **Search time in field-free cells and sheet nulls.** The verification
  visited 8^`certify_depth` sub-boxes in a cell with B = 0 (hours per cell at
  the default depth) and 4^`certify_depth` near a sheet null (seconds per
  cell).  The former are skipped; the latter stop at 5000 sub-boxes and are
  counted in `n_cells_uncertified`.  Cells of white noise need up to
  about 2000, so ordinary fields are not affected.
- **Line nulls.** In float32 data, rounding turned an oblique line null into
  many nulls with charge ±1 and type A or B; `is_singular` now flags them.
  In float64 data the Krawczyk test could show such a cell to be empty by
  dividing by a determinant at rounding level; it is now inconclusive there.
- **Close roots of equal charge.** Distinct nulls closer than 0.001 cells were
  merged after having been found and verified.  Roots are now merged only if
  they coincide to within the error of their positions.
- Field magnitudes are computed in float64: the squares of float32 values
  below about 1e-23 or above 1e19 under- or overflowed.
- **Poincaré totals in `topology_report`.** The index of a cell was counted
  once per null in it, so a cell with three nulls and index +1 added +3.
  Counts, sum and agreement are now per cell, and the agreement compares the
  index with the summed charge of the nulls, including index 0.  The
  per-null array `poincare` is unchanged.
- `topology_report(..., use="poincare")` gave `charge_ok=True` for an expected
  charge of 0 when no index was usable; it now gives None unless the index
  of every occupied cell can be compared.
- `show_null_table=True` printed nothing without resolution diagnostics.
- `current_ratio` is NaN, not 0, when the Jacobian is exactly zero.

### Changed
- `pad_periodic` makes a single copy in the memory order of the input (about
  20 times faster for Fortran-ordered arrays).
- Results and run time for fields without degenerate nulls are unchanged
  (bitwise identical positions, Jacobians and types in the test fields).
- `expected_charge` must be an integer; boolean options reject strings such
  as `"False"`; tolerances and resolution thresholds must be finite,
  non-negative and in order.
- `is_potential` and `fan_is_perpendicular` use `<=` instead of `<`, so that
  `current_tol=0` accepts an exactly zero current.
- `classify=False` skips the eigendecomposition instead of discarding it.
- Defaults `exclusion_depth` 3 → 5 and `max_seed_starts` 64 → 0.  With
  verification the seeds are redundant, and the deeper exclusion removes
  more empty cells before Newton.  On a Bifrost snapshot with 226 nulls
  (medians of ten runs): the same 226 nulls, all cells verified; refinement
  3.45 → 1.18 ms, of which the verification takes 0.35 ms; total 20.5 →
  19.8 ms, dominated by the candidate scan.  The Olshevsky et al. (2020)
  validation table is unchanged.

### Documentation
- Strong-scaling table (Olshevsky field, 1024³) re-measured with the new
  defaults: 0.852 s on 1 thread, 0.070 s on 16 (12.2×, 76% efficiency).

### Tests
- Add `tests/test_degenerate.py` and `tests/test_topology_report.py`.
- Add `tests/test_newton_completeness.py`, an independent check that every
  root of the trilinear interpolant is reported.  It subdivides every cell to
  1/1024 of a cell, minimises |B| from each sub-box that cannot be excluded,
  and requires each end point to be a reported null or a nonzero minimum.
  It covers smooth turbulent fields and white noise, including two fields
  where the previous defaults missed nulls, and checks that the oracle does
  detect misses when verification and seeds are disabled.

## 0.1.0 — first public version

Changes with respect to the original single-file `null_finder.py`. The
package is distributed as `nullfinder-proto` and imported as `nullfinder_proto`.

### Performance
- Replace the two-pass sign-change candidate scan with a single parallel pass
  using a compact bit mask (approximately one bit per cell). Support C and
  Fortran memory layouts; skip cells with non-finite field values at vertices.
- Extend `thread_scaling.py` with `--threading-layer` and `--chunksize`,
  warning when dynamic scheduling is requested without TBB. Retain full-grid
  warm-ups, median timings and output in git-ignored `benchmarks/results/`.

### Fixed
- Clarify `max_roots_per_cell` overflow warnings: a user-configured storage
  limit can be reached for isolated, non-degenerate nulls, so overflow does
  not by itself imply degeneracy. Count discarded roots and test this case.
- **Poincaré sign with decreasing axes.** The index was computed in index-space
  orientation and came out as `-sign(det J)` for an odd number of decreasing
  coordinate axes. It is now in physical orientation.
- **Scale dependence.** The absolute defaults `b_tol=1e-10` and `det_tol=1e-20`
  made results depend on the field units: with `B × 1e-8` no null was found,
  and with only `det_tol` removed 12 spurious ones appeared. Both defaults are
  now 0; the relative tolerances are kept. As a side effect, Newton residuals
  in typical data drop from ~1e-8 to ~1e-12 relative.
- **Poincaré accuracy.** The 12-triangle vertex formula returned 0 instead of
  ±1 in about 9 % of the cells containing a single null. Faces are now refined
  adaptively (agreement with `sign(det J)`: 99.99 % on a 128³ random field).
- **Pair resolution on anisotropic grids.** Distances were divided by
  `min(dx, dy, dz)`, so a pair 0.6 cells apart along a coarse axis could be
  flagged as resolved. Distances are now measured in fractional index space.
- **Missed roots near cell faces.** The fixed 27-point start pattern can miss
  the second root of a close pair lying near a cell face. Newton is now also
  started from the sub-boxes that survive the exclusion test.
- **Result schema.** The key set no longer depends on whether candidates or
  nulls were found; `cell` is always int64; `settings` always has the same
  keys.
- Charge-0 nulls are no longer used as "opposite" partners; they get the new
  flag `degenerate`.
- Spiral nulls whose spine eigenvalue has the same sign as the fan real part
  (a source/sink-like structure caused by divergence errors) are now
  `unknown`, consistent with the rule already applied to real eigenvalues
  (40 of 8402 nulls on the random test field).
- `fan_is_perpendicular` is False for unclassified nulls (was True) and True
  for potential nulls.

### Added
- Candidate cells with NaN/Inf vertex values are skipped before Newton (an
  infinite vertex made the relative tolerance infinite and produced spurious
  nulls). Field values are not validated globally, to avoid an extra pass
  over the data.
- Exact exclusion test by Bernstein subdivision (`exclusion_depth`, default 3):
  removes ~77 % of the sign-change candidates before Newton without losing
  roots, about 3× faster refinement.
- Subdivision-seeded Newton starts (`max_seed_starts`).
- Chunked refinement (`chunk_size`): memory no longer grows with the total
  number of candidates.
- Any memory layout is accepted without copying (C, Fortran, strided).
- `pad_periodic` helper for periodic axes.
- `current_spine_angle_deg`, `nearest_opposite_distance_cells`,
  `opposite_pair_index`, `opposite_pair_distance_cells`, `n_degenerate`,
  `n_candidates_excluded`, `n_candidates_refined`, `null_type_name`.
- Candidate-scan regression tests, including NaN/Inf and C/Fortran/strided
  layouts.
- Test suite, README, packaging, CI (tests on Linux/macOS, ruff lint and format check).
- Ruff configuration in `pyproject.toml`; code formatted with `ruff format`.
- Benchmark notebook on the Olshevsky et al. (2020) analytic field
  (`benchmarks/`), with optional comparison to Chiti's implementation.
- Authors, `CITATION.cff`, how to cite and acknowledgements.
- BSD 3-Clause license.
- `benchmarks/thread_scaling.py`: thread-scaling benchmark on a large
  Olshevsky et al. (2020) field, with a Numba-parallel field builder.

### Changed (API)
- Parameters after `x, y, z` are keyword-only.
- `nearest_opposite_distance_over_h` → `nearest_opposite_distance_cells`;
  `min_opposite_distance_over_h` → `min_opposite_distance_cells`;
  `opposite_pairs[...]["distance_over_h"]` → `["distance_cells"]`.
- Default `div_tol_rel` 0.01 → 0.1 (0.01 flagged 85 % of the nulls of an
  exactly solenoidal field).
- `resolution_name` is a fixed-width string array (no pickling needed).
- `refine_candidates_serial` / `refine_candidates_parallel` were merged into
  one kernel; serial mode runs it with one thread.

### Documentation and reproducibility
- Describe Newton root finding as robust rather than mathematically complete;
  clarify the conditions for Poincaré-index agreement and charge conservation.
- Use the same half-grid matching threshold in the README and Olshevsky
  notebook; document the optional Chiti finder and benchmark environment.
- State the co-location requirement for magnetic-field components,
  update acknowledgments and ignore generated notebook files.
- Document the single-pass candidate-scan benchmark and strong-scaling
  measurements in the README.
