"""Plane of time step and dissipation rate -> data/dt_gamma_map.npz (Fig. 5).

At the 45 cells DT_MAP x GAMMA_MAP: Sigma with the fallback rule, R and the means
<J>, <S>, <D>.

    python scripts/exp_dt_gamma_map.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import graded_means, whitener
from qrc.lyapunov import covariance
from qrc.parallel import run
from qrc.sas import lindblad_sas

DATA = Path(__file__).resolve().parents[1] / "data"


def point(dt, gamma):
    """One cell: R, means (J, S, D) and route."""
    sas = lindblad_sas(dt=dt, gamma=gamma)
    cov = covariance(sas)
    W = whitener(cov)
    return {"R": W.shape[0], "mean": graded_means(sas, cov, W), "route": cov.route}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    gamma, dt = np.meshgrid(params.GAMMA_MAP, params.DT_MAP, indexing="ij")
    results = run(point, dt.ravel(), gamma.ravel(), workers=workers)
    out = {"dt": params.DT_MAP, "gamma": params.GAMMA_MAP}
    out["mean"] = np.array([r["mean"] for r in results]).reshape(*gamma.shape, 3)
    for key in ("R", "route"):
        out[key] = np.array([r[key] for r in results]).reshape(gamma.shape)
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "dt_gamma_map.npz", **out)
    cells = [(round(float(dt[i]), 2), float(gamma[i])) for i in zip(*np.nonzero(out["route"]))]
    print("factor route at (dt, gamma) =", cells)


if __name__ == "__main__":
    main()
