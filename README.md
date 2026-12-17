# qrc-capacities

Companion code to

> M. Jeanfavre, D. Marković and G. Haack, *What can a reservoir compute? Revealing
> computational structure from quantum dynamics*,
> [arXiv:2612.16542](https://arxiv.org/abs/2612.16542) (2026).

It computes the graded capacity profiles of a quantum reservoir (delay, multi-time order
and degree) exactly from its dynamics, by solving Lyapunov equations instead of training
readouts.

## Install

Python 3.11 or later:

    pip install -e ".[test]"

Drawing the figures also needs LaTeX with `dvipng` and the `cm-super` fonts.

## Reproduce the paper

The results are already in `data/`, so the figures can be drawn directly:

    python scripts/plot_figures.py

To recompute the results (about one hour in total on two cores), run the experiments, then
`make_numbers.py`, which writes the table rows and the values quoted in the text:

| Script | Used for |
|---|---|
| `exp_reference.py` | Figs. 3, 8, 10 |
| `exp_dt_sweep.py` | Figs. 4, 11 |
| `exp_dt_gamma_map.py` | Fig. 5 |
| `exp_size.py` | Figs. 6, 7 |
| `exp_shot_noise.py` | Fig. 9 |
| `exp_topology.py` | Fig. 13 |
| `exp_state_reset.py` | Fig. 14, reset table |
| `exp_trajectories.py` | Fig. 2, NARMA table |
| `exp_narma.py` | NARMA table |

Figs. 1 and 12 are schematics and are not produced here.

## Code

| Module | Content |
|---|---|
| `qrc/params.py` | constants of the experiments |
| `qrc/models.py` | the two reservoirs, as maps in the Pauli basis |
| `qrc/sas.py` | coefficients of the state-affine system |
| `qrc/lyapunov.py` | Lyapunov solvers |
| `qrc/capacities.py` | capacities, profiles and kernel |
| `qrc/trajectories.py` | independent check on simulated input streams |

Docstrings cite the paper's equations by their LaTeX labels, for example Eq. (lyapunov).

## Tests

    pytest

On machines with many cores, limiting the BLAS threads makes the tests much faster, for
example `OPENBLAS_NUM_THREADS=12 pytest`.

## Citation and license

Please cite the paper if you use this code (see `CITATION.cff`). MIT license.
