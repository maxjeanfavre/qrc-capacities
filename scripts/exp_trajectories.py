"""Trajectory regression -> data/trajectories.npz (Fig. 2, Trajectory column of the NARMA table).

100 input streams drive the reference Lindblad reservoir, Eqs. (app_lindblad_map) and (app_Hu),
from the maximally mixed state: 500 washout steps, then 200 000 recorded steps. For seven
targets, an affine readout of the full state is fitted on the first T recorded steps, for each T
of params.T_GRID, and scored on these steps (train) and on every recorded step of the next stream
(test). The two exact individual capacities of Fig. 2, Eq. (ipc), come from the
library.

    python scripts/exp_trajectories.py

The streams run in lockstep as one vectorized simulation, whose matrix products use every core
through BLAS, so the script takes no option.
"""

from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import ipc, whitener
from qrc.lyapunov import covariance
from qrc.models import lindblad_generators
from qrc.sas import lindblad_sas
from qrc.trajectories import TARGETS, chebyshev, gram_matrices, inputs, propagate, trajectory_scores

DATA = Path(__file__).resolve().parents[1] / "data"
#: Multi-indices of the Fig. 2 targets P_1(u_-3) and P_2(u_-1) P_1(u_-2), Eq. (path-terms).
FIG2 = ((0, 0, 1), (2, 1))


def main(streams=params.STREAMS, recorded=params.RECORDED):
    """Scores of `streams` streams over `recorded` recorded steps, and the exact capacities."""
    p = params.REF
    C, cheb_err = chebyshev(*lindblad_generators(p["n_q"], p["gamma"], params.couplings(p["n_q"]), p["h"]), p["dt"])
    u = inputs(streams, params.WASHOUT + recorded)
    grid = params.T_GRID[params.T_GRID <= recorded]
    scores = trajectory_scores(gram_matrices(propagate(C, u), u, grid))

    sas = lindblad_sas()
    W = whitener(covariance(sas))
    exact = np.array([ipc(W, sas, n) for n in FIG2])

    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "trajectories.npz", T=grid, targets=np.array(TARGETS), scores=scores, exact=exact,
             cheb_K=len(C), cheb_err=cheb_err)
    print(f"Chebyshev K = {len(C)}, error {cheb_err:.2e}; exact capacities {np.round(exact, 6)}")
    test = scores[:, -1, :, 1].mean(0)
    print(f"mean test scores at T = {grid[-1]}: " + ", ".join(f"{t} {s:.4f}" for t, s in zip(TARGETS, test)))


if __name__ == "__main__":
    main()
