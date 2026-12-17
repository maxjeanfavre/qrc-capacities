"""Coupling topology -> data/topology.npz (Fig. 13).

Open chain, ring and all-to-all couplings at the reference point: R, the three means
and the profiles up to KPLOT.

    python scripts/exp_topology.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import graded_means, graded_profiles, whitener
from qrc.lyapunov import covariance
from qrc.parallel import run
from qrc.sas import lindblad_sas

DATA = Path(__file__).resolve().parents[1] / "data"
TOPOLOGIES = ("chain", "ring", "all")


def point(topology):
    """One topology: R, means (J, S, D) and the profiles C_k, k <= KPLOT."""
    sas = lindblad_sas(J=params.couplings(4, topology))
    cov = covariance(sas)
    W = whitener(cov)
    out = {"R": W.shape[0], "mean": graded_means(sas, cov, W)}
    profiles = graded_profiles(sas, cov, W, params.KPLOT)
    out.update({f"C_{g}": profiles[g] for g in params.GRADINGS})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    results = run(point, TOPOLOGIES, workers=workers)
    out = {"topologies": np.array(TOPOLOGIES)}
    for key in ["R", "mean"] + [f"C_{g}" for g in params.GRADINGS]:
        out[key] = np.array([r[key] for r in results])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "topology.npz", **out)
    print("R", out["R"], "<J>", np.round(out["mean"][:, 0], 2))


if __name__ == "__main__":
    main()
