# Reading the diagnostics

`find_magnetic_nulls` returns a dictionary, `res`, with one array element per null.
`topology_report(res)` summarises it, prints the summary and returns it as another
dictionary. This page explains how to interpret them. The complete list of keys,
shapes and units is in the docstrings.

The quantities refer to different things, which should not be mixed:

| Refers to | Quantities |
|---|---|
| A null | Position, Jacobian, charge, type, spine, fan, current |
| A cell | Poincaré index, verification |
| A pair of nulls | Separation |
| The volume | Total charge |

## Is any null missing?

After Newton, each cell is subdivided until every sub-box is shown to hold no null
or exactly one. `topology_report` prints the outcome under `completeness`:

| Key | Cells that it counts | What to do |
|---|---|---|
| `n_cells_unverified` (report) | Cells with a null that is not `is_verified`, for any of the next three reasons | |
| `n_cells_uncertified` | Sub-boxes undecided: degenerate nulls or nearly coincident pairs (in our tests, closer than about 0.01 cells). Includes cells where no null was found | Increase `certify_depth` for close pairs |
| `n_cells_root_overflow` | More roots than `max_roots_per_cell`; the rest were discarded | Increase it |
| `n_cells_degree_mismatch` (`n_cells_poincare_disagree` in the report) | Poincaré index different from the summed charge of the nulls | Increase `poincare_max_depth`: the surface may be poorly sampled, above all if a null is close to a face. Otherwise, a null is missing or spurious |
| `n_cells_zero_field` | B = 0 at the eight vertices; skipped | |

The same cell can be in several of these counters, so do not add them. With
`certify_depth=0` there is no verification and `is_verified` is False for all nulls.
Cells with NaN or Inf are skipped and are not counted.

The work per cell is limited, so near line or sheet nulls the cells remain undecided
at any depth. The tests run in ordinary floating-point arithmetic: they are a
numerical verification, not a formal proof.

## Charge and Poincaré index

`null_charge` is `sign(det J)`: +1 for A and As nulls, −1 for B and Bs nulls. It is
0 only if `det J` is exactly 0. Nulls flagged in `is_singular` have a nearly singular
Jacobian: their charge and type are not reliable. They are typical of line and sheet
nulls, which rounding in float32 data turns into apparently regular ones.

`poincare` is the topological degree of B/‖B‖ over the surface of the cell. It
equals the *summed* charge of the nulls in the cell, and is repeated for each of them,
so do not add this array. It is obtained from the solid angles of Van Oosterom &
Strackee (1983, IEEE Trans. Biomed. Eng., 30, 125). In this example one cell holds three nulls:

```python
import numpy as np
import nullfinder_proto as nf

x = y = np.array([-1.2, 1.2])
z = np.array([-0.3, 1.3])
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
bx, by, bz = X - Y * Z, Y - X * Z, 2 * (X * Y - Z)

res = nf.find_magnetic_nulls(bx, by, bz, x, y, z, verbose=False)
rep = nf.topology_report(res, verbose=False)

sorted(res["null_charge"].tolist())  # [-1, 1, 1]
res["poincare"].tolist()  # [1, 1, 1]: index of the cell, once per null
rep["sum_poincare_regular"]  # 1: each cell counted once
```

An opposite-charge pair in one cell gives an index of 0. The report compares index and
charge only where it is possible: cells with a null on their surface or with
`det J = 0` are left out, and `n_cells_poincare_valid` says how many remain.

| Value | Meaning |
|---|---|
| `poincare` = 99 | B = 0 at a sampled point of the surface |
| `poincare` = −99 | Not computed (`poincare_diag=False`) |
| `poincare_agreement` = NaN | No cell can be compared. The key is missing if the index was not computed |
| `charge_ok` = None | With `use="poincare"`, some cell cannot be compared. The key is missing without `expected_charge` |

`expected_charge` compares the total charge with a prediction. It is 0 for a fully
periodic domain with all its nulls isolated. In an open volume without nulls on its
boundary, it is the degree of the field over that boundary, which can have any value,
also 0.

## Is the type reliable?

The derivatives of the trilinear interpolant have a first-order error, which can
turn a radial null into a spiral one even when the nulls are well separated. With
`jacobian_check=True` the Jacobian of each null is also computed from second-order
finite differences at the nodes around it. The quantities derived from it end in
`_fd`; in a smooth, resolved field they are the more accurate ones. The derivatives
along an open axis with only two nodes are the same in both by construction.

`type_stable` is True if

- both Jacobians give the same known type and the same charge,
- the charge is the one of that type, and
- in both, the fan is farther from the limit between radial and spiral
  (`fan_margin`, positive for radial and negative for spiral) than half the
  difference between the two Jacobians (`jacobian_fd_diff`), and than 10⁻¹⁰.

Where it is False, the grid does not determine the type. The report splits these
nulls into unknown types, types that differ and types near the limit.

- True is the agreement of two estimates made from the same samples, not a proof.
  Near a cell edge both can share the same error, and a nearly isotropic fan can
  still be classified as spiral by both.
- For `unresolved` pairs the type is not reliable even if it is True, because both
  Jacobians vary within the cell.
- The filter does not discard spiral and radial nulls in the same proportion. Give
  the number of undetermined nulls together with the fractions of each type.
- In a time series, a change of `type_stable` between two snapshots does not mean
  that a null has appeared or disappeared.

## Current

`curlB_vec` is the curl of B, in field units per length unit; it is not divided by μ₀.

- **How strong.** `current_ratio` is ‖curl B‖ / ‖J‖, with the Frobenius norm, from
  0 to √2. The interpolant adds a spurious current of first order in the grid
  spacing, so `is_potential` is False for practically any sampled field.
- **How uncertain.** `current_ratio_err` (with `jacobian_check=True`) is of the size
  of that error. It is an empirical estimate, not a bound.
- **In which direction.** `current_spine_angle_deg` is the acute angle between curl B
  and the spine. It is meaningless where
  `current_ratio <= 2 * current_ratio_err`. There `current_spine_angle_deg_fd` can be
  wrong too: trust it only if it does not change with the resolution. Neither has a
  meaning if there is no current (`is_potential`).

A current along the spine (0°) does not by itself make the null spiral. A current
perpendicular to it (90°) can lie in the fan plane or out of it if the fan is tilted
(`fan_tilt_deg`). Its angle to the fan plane, with NaN for the nulls without a
significant current, is

```python
res = nf.find_magnetic_nulls(bx, by, bz, x, y, z, jacobian_check=True, verbose=False)

curl, normal = res["curlB_vec"], res["fan_normal"]
clear = ~res["is_potential"] & (res["current_ratio"] > 2 * res["current_ratio_err"])
sine = np.full(len(curl), np.nan)
sine[clear] = np.abs(np.sum(curl * normal, axis=1)[clear])
sine[clear] /= np.linalg.norm(curl[clear], axis=1)
angle_to_fan_plane = np.degrees(np.arcsin(np.clip(sine, 0, 1)))
```

`spine_vec` and `fan_normal` are axes: their sign is arbitrary, and so is the one of
`j_parallel`. To compare two of them, use the absolute value of their dot product.

## Divergence

`div_residual` is |tr J| / ‖J‖. The interpolant is not solenoidal at each point even if
the data are discretely solenoidal, and values of a few 10⁻² are normal in
turbulence-like fields. `div_warning` marks those above `div_tol_rel = 0.1`; it does
not remove the null.

## Separation of opposite charges

`nearest_opposite_distance_cells` is measured in grid cells along each axis, so it
does not depend on the grid being stretched or anisotropic.
`nearest_opposite_distance` is the physical distance to that same null, which on an
anisotropic grid need not be the closest one in physical units.

| `resolution_name` | Distance to the nearest null of opposite charge |
|---|---|
| `resolved` | ≥ 1 cell |
| `marginal` | ≥ 0.5 and < 1 cell |
| `unresolved` | < 0.5 cells: the pair may be an artefact of the sampling |
| `isolated` | There is no null of opposite charge |
| `degenerate` | The null has charge 0 |

Two nulls of opposite charge can be listed at zero distance, on a face shared by two
cells. Each one is the null seen from one side, and the determinant of the Jacobian
changes sign across the face. This happens, for instance, where a component touches zero
without changing sign, which is a single degenerate null: compare both Jacobians before
counting two.

The links listed by the report are not disjoint pairs: several nulls can have the same
nearest neighbour. `snapshot_resolution` is the status of the worst link.

To print the tables of nulls and links:

```python
nf.topology_report(res, show_null_table=True, show_pairs=True)
```
