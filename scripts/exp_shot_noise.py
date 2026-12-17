"""Resolvable capacity against the dissipation rate -> data/shot_noise.npz (Fig. 9).

Reference reservoir (n_q = 4, h = 1, dt = 1) at the 30 rates of GAMMA_SWEEP, full
readout (m = 255): Sigma with the fallback rule, R, and R_Xi for each number of shots.

    python scripts/exp_shot_noise.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import noisy_whitener, readout_matrix, trace, whitener
from qrc.lyapunov import covariance
from qrc.parallel import run
from qrc.sas import lindblad_sas

DATA = Path(__file__).resolve().parents[1] / "data"


def point(gamma):
    """One rate: R, route and R_Xi for each number of shots of SHOTS, Eq. (Rnoisy).

    On the factor route, Sigma = Z Z^T formed in double precision suffices, since Xi
    regularises the inverse.
    """
    sas = lindblad_sas(gamma=gamma)
    cov = covariance(sas)
    Sigma = cov.Sigma if cov.Z is None else cov.Z @ cov.Z.T
    O = readout_matrix(sas.n_q)
    R_Xi = [trace(noisy_whitener(O, Sigma, sas.xbar, shots), Sigma) for shots in params.SHOTS]
    return {"R": whitener(cov).shape[0], "route": cov.route, "R_Xi": np.array(R_Xi)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    results = run(point, params.GAMMA_SWEEP, workers=workers)
    out = {"gamma": params.GAMMA_SWEEP, "shots": params.SHOTS}
    for key in ("R_Xi", "R", "route"):
        out[key] = np.array([r[key] for r in results])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "shot_noise.npz", **out)
    print(f"factor route at gamma = {np.round(params.GAMMA_SWEEP[out['route'] == 1], 3)}")


if __name__ == "__main__":
    main()
