"""State-reset reservoir -> data/state_reset.npz (Fig. 14 and the reset table).

Mixed and pure encodings at n_q = 4, (h, dt) = (1, 1): R, spr(T), the three means and
the profiles C_S, C_D up to RESET_KMAX; the pure encoding again at D = 128 as a
truncation check. The Lindblad row of the reset table comes from data/reference.npz.

    python scripts/exp_state_reset.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import graded_means, profile, whitener
from qrc.lyapunov import covariance, ell, sector_covariances, spr_T
from qrc.parallel import run
from qrc.sas import reset_sas

DATA = Path(__file__).resolve().parents[1] / "data"
ENCODINGS = ("mixed", "pure")


def point(encoding, D, full):
    """One encoding truncated at degree D: R, means (J, S, D) and, if full, spr(T), C_S, C_D."""
    sas = reset_sas(encoding, D)
    cov = covariance(sas)
    W = whitener(cov)
    out = {"R": W.shape[0], "mean": graded_means(sas, cov, W)}
    if full:
        out["spr_T"] = spr_T(sas)
        for g in "SD":
            sectors = sector_covariances(sas, ell(g, D), params.RESET_KMAX, cov)
            out[f"C_{g}"] = profile(W, sectors, cov.Z is not None)[0]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    calls = [(e, params.RESET_D[e], True) for e in ENCODINGS] + [("pure", params.RESET_D_CHECK, False)]
    *results, check = run(point, *zip(*calls), workers=workers)
    out = {"encodings": np.array(ENCODINGS)}
    for key in ("R", "spr_T", "mean", "C_S", "C_D"):
        out[key] = np.array([r[key] for r in results])
    out.update(R_D128=check["R"], mean_D128=check["mean"])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "state_reset.npz", **out)
    print("R", out["R"], "spr(T)", np.round(out["spr_T"], 4), "means", np.round(out["mean"], 2))
    print(f"pure encoding at D = {params.RESET_D_CHECK}: R {check['R']}, means {np.round(check['mean'], 3)}")


if __name__ == "__main__":
    main()
