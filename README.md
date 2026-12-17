# qrc-capacities

Companion code to

> M. Jeanfavre, D. Marković and G. Haack, *What can a reservoir compute? Revealing
> computational structure from quantum dynamics* (2026).

From the dynamics of a quantum reservoir alone, it computes exactly the graded capacity
profiles of the paper (delay, multi-time order and degree), by solving Lyapunov
equations instead of training readouts. The scripts recompute every numerical figure
(28 panels; Figs. 1 and 12 are schematics), both tables and the numbers quoted in the
text.

## Install

Python 3.11 or later:

    pip install -e ".[test]"

Drawing the figures also needs LaTeX with `dvipng` and the `cm-super` fonts, since the
text is typeset with `usetex`, as in the paper.

## Reproduce the paper

Each experiment writes one file of `data/`, and `plot_figures.py` reads only `data/`.
The repository already holds the results, so the figures can be drawn without
recomputing anything.

| Command | Writes | Used for | Time |
|---|---|---|---|
| `python scripts/exp_reference.py` | `data/reference.npz` | Figs. 3, 8, 10, values of the text | 1 min |
| `python scripts/exp_dt_sweep.py` | `data/dt_sweep.npz` | Figs. 4, 11 | 10 min |
| `python scripts/exp_dt_gamma_map.py` | `data/dt_gamma_map.npz` | Fig. 5 | 11 min |
| `python scripts/exp_shot_noise.py` | `data/shot_noise.npz` | Fig. 9 | 4.5 min |
| `python scripts/exp_size.py` | `data/size.npz` | Figs. 6, 7 | 0.5 min |
| `python scripts/exp_topology.py` | `data/topology.npz` | Fig. 13 | 1 min |
| `python scripts/exp_state_reset.py` | `data/state_reset.npz` | Fig. 14, reset table | 9 min |
| `python scripts/exp_trajectories.py` | `data/trajectories.npz` | Fig. 2, Trajectory column of the NARMA table | 21 min |
| `python scripts/exp_narma.py` | `data/narma.npz` | Kernel and Individual columns of the NARMA table | 1.5 min |
| `python scripts/make_numbers.py` | `data/numbers.json`, `data/table_*.tex` | values of the text, rows of both tables | 1 s |
| `python scripts/plot_figures.py` | `figures/*.pdf` | the 28 panels, with the paper's file names | 5 s |

Times measured on a cloud machine with two cores (Intel Xeon, 2.3 GHz), with
`--workers 2`. The sweeps over many points (time step, rate map, shot noise) run
proportionally faster on more cores.

The scripts with several points take `--workers N` (default: every core) and compute
one point per process, with one BLAS thread each. `exp_trajectories.py` is a single
vectorized simulation and takes no option. `plot_figures.py --only 2 3` draws some
figures only, `--png DIR` adds PNG previews, and `--data tests/golden` draws the
reference values of the tests.

## Tests

    pytest

The unit tests check each module against independent computations: QuTiP master
equations, dense Kronecker solves, `scipy` Lyapunov solvers and least-squares
regressions on simulated trajectories (about 2 minutes). `tests/test_golden.py`
compares every file of `data/` with the reference values stored in `tests/golden/` (see
its README for tolerances).

On machines with many cores, limit BLAS to the number of physical cores: too many threads
slow the tests down a lot (on a 12-core, 24-thread laptop, 6 minutes by default and 45 s
with 12 threads), and `exp_trajectories.py` to a lesser extent.

    OPENBLAS_NUM_THREADS=12 pytest

## Code

| Module | Content |
|---|---|
| `qrc/params.py` | couplings, grids, seeds and every other constant of the experiments |
| `qrc/models.py` | the two reservoirs as real matrices of their maps Φ_u in the normalised Pauli basis |
| `qrc/sas.py` | polynomial coefficients A_n, b_n of the centred state-affine system, Eq. (channels) |
| `qrc/lyapunov.py` | the maps T and Q, Σ = T[Σ] + Q by GMRES, the one-term equation on the Schur form of Ā, graded sector covariances and moment equations, and the factor route Σ = ZZᵀ for ill-conditioned points |
| `qrc/capacities.py` | capacities tr[Σ⁺X]: total capacity R, profiles, means, classes, individual capacities, kernel, restricted and noisy readouts |
| `qrc/trajectories.py` | Chebyshev propagator of M(u) and the Gram-matrix regression on simulated input streams |
| `qrc/parallel.py` | independent points in parallel processes |
| `qrc/style.py` | colours and text settings of the figures |

Docstrings cite the paper's equations by their LaTeX labels, for example Eq. (lyapunov).
Every computation is in float64. A point takes the factor route when Σ has an eigenvalue
in [10⁻¹⁴, 10⁻¹²) λ_max; this happens only at large γΔt.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
