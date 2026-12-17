"""Number of qubits -> data/size.npz (Figs. 6 and 7).

n_q = 1 ... 4 at (h, dt, gamma) = (1, 1, 0.1), all-to-all couplings restricted to the
qubits present: R, the three means and the class capacities.

    python scripts/exp_size.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import class_capacities, graded_means, graded_profiles, whitener
from qrc.lyapunov import covariance
from qrc.parallel import run
from qrc.sas import lindblad_sas

DATA = Path(__file__).resolve().parents[1] / "data"
N_QUBITS = (1, 2, 3, 4)


def point(n_q):
    """One size: R, means (J, S, D) and the class capacities of the three gradings."""
    sas = lindblad_sas(n_q=n_q)
    cov = covariance(sas)
    W = whitener(cov)
    out = {"R": W.shape[0], "mean": graded_means(sas, cov, W)}
    profiles = graded_profiles(sas, cov, W, {g: params.CLASSES[g][-1] - 1 for g in params.GRADINGS})
    for g in params.GRADINGS:
        out[f"classes_{g}"] = class_capacities(profiles[g], out["R"], params.CLASSES[g])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    results = run(point, N_QUBITS, workers=workers)
    out = {"n_q": np.array(N_QUBITS)}
    for key in ["R", "mean"] + [f"classes_{g}" for g in params.GRADINGS]:
        out[key] = np.array([r[key] for r in results])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "size.npz", **out)
    print("R", out["R"])


if __name__ == "__main__":
    main()
