# Benchmarks

| File | Content |
|---|---|
| [`olshevsky2020_null_benchmark.ipynb`](olshevsky2020_null_benchmark.ipynb) | Validation against 14 known nulls and optional comparison with Chiti (2020) |
| [`olshevsky2020_field.py`](olshevsky2020_field.py) | Analytic field used by the notebook and the scripts |
| [`thread_scaling.py`](thread_scaling.py) | Strong scaling with the number of threads |
| [`metal_candidate_scan.py`](metal_candidate_scan.py) | Completed experiment with Apple GPUs |

For the notebook, `pip install -e ".[benchmark]"` from the root of the repository
adds Matplotlib, pandas and JupyterLab. The options of the scripts are listed with
`--help`.

## Numerical validation

The [notebook](olshevsky2020_null_benchmark.ipynb) uses the analytic field of
Olshevsky et al. (2020, A&A, 644, A150). It compares the detected nulls with the 14
known positions and optionally with the
[Chiti (2020) null finder](https://github.com/FedericaChiti/Null_Finder).
Chiti's code is not included: set `CHITI_PATH` in the notebook to run that
comparison. Its null classifications are calculated separately in the
notebook, rather than by the Chiti finder itself.

Table A.1 of Olshevsky et al. (2020) lists `Y₂ = 0.0117`, whereas its
reported null positions 10 and 12 are reproduced using `Y₂ = 0.117`;
the benchmark uses the latter value. The constant in `B_y` is `√30/7`, not
`√(30/7)`. With one-to-one matching tolerance
`MATCH_TOL_CELLS = 0.5`, our finder gives:

| N³ | Found | Matched (of 14) | Mean error | Max error | Types correct | Types correct (`null_type_fd`) |
|---:|---:|---:|---:|---:|---:|---:|
| 20³ | 12 | 11 | 3.07×10⁻² | 1.21×10⁻¹ | 8 | 9 |
| 64³ | 14 | 14 | 5.79×10⁻³ | 1.77×10⁻² | 11 | 14 |
| 80³ | 14 | 14 | 4.35×10⁻³ | 1.18×10⁻² | 14 | 14 |
| 512³ | 14 | 14 | 1.06×10⁻⁴ | 3.29×10⁻⁴ | 14 | 14 |

The trilinear types depend on where each null falls inside its cell, so they do
not improve monotonically with resolution.

These values are the same with and without the verification step. With it, no
cell is left unverified at any resolution. At 20³, three known nulls have no
counterpart within the tolerance and one detection is unmatched: since all the
cells are verified, the interpolant has no null within that distance of the three,
rather than the search having missed it.

`Found` counts all the detections, and the errors are distances, in units of the
domain coordinates, for the matched ones. The published positions are rounded, by
4×10⁻⁵ on average, which is part of the error at 512³.

## Strong scaling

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

The [script](thread_scaling.py) records the time per stage, speedup and parallel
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

## Apple Metal experiment

[`METAL_EXPERIMENT.md`](METAL_EXPERIMENT.md) reports a completed feasibility study of
the candidate scan on Apple GPUs. It is not a GPU version of the null finder, and it
is not recommended for stored snapshots: copying the data to the GPU buffers takes
longer than the scan on the CPU. MLX is only needed to repeat it.
