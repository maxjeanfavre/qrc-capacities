"""Reference reservoir -> data/reference.npz (Figs. 3, 8, 10 and values of the text).

Sigma, R, spr(T), kappa; profiles up to KMAX and moments of the three gradings;
restricted readouts of order r = 1 ... 4; shot noise at order 2 with 1e4 shots; the two
individual capacities of Fig. 2.

    python scripts/exp_reference.py [--workers N]
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import ipc, moments, noisy_whitener, observed_whitener, profile, readout_matrix, trace, whitener
from qrc.lyapunov import covariance, ell, moment_covariances, sector_covariances, spr_T
from qrc.parallel import run
from qrc.sas import lindblad_sas

DATA = Path(__file__).resolve().parents[1] / "data"
IPC_TARGETS = {"P1(u-3)": (0, 0, 1), "P2(u-1)P1(u-2)": (2, 1)}


def grading_part(sas, cov, grading):
    """Profiles (full, restricted, noisy) and moments of one grading."""
    W = whitener(cov)
    ell_g = ell(grading, sas.D)
    sectors = sector_covariances(sas, ell_g, params.KMAX[grading], cov)
    first, second = moment_covariances(sas, ell_g, cov, q=2)
    mean, std = moments(W, [first, second])
    out = {"C": profile(W, sectors)[0], "mean": mean, "std": std, "C_O": [], "mean_O": []}
    for r in params.ORDERS:
        W_O = observed_whitener(readout_matrix(sas.n_q, r), cov.Sigma)
        out["C_O"].append(profile(W_O, sectors)[0])
        out["mean_O"].append(moments(W_O, [first]))
    O = readout_matrix(sas.n_q, params.ORDER_SPLIT)
    out["C_Xi"] = profile(noisy_whitener(O, cov.Sigma, sas.xbar, params.SHOTS_SPLIT), sectors)[0]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    sas = lindblad_sas()
    cov = covariance(sas)
    if cov.route != 0:
        raise RuntimeError("the reference point is expected on the closed-form route")
    W = whitener(cov)
    parts = dict(zip(params.GRADINGS, run(partial(grading_part, sas, cov), params.GRADINGS, workers=workers)))

    O = {r: readout_matrix(sas.n_q, r) for r in params.ORDERS}
    W_Xi = noisy_whitener(O[params.ORDER_SPLIT], cov.Sigma, sas.xbar, params.SHOTS_SPLIT)
    out = {
        "R": W.shape[0],
        "spr_T": spr_T(sas),
        "kappa": cov.kappa,
        "mean": np.array([parts[g]["mean"] for g in params.GRADINGS]),
        "std": np.array([parts[g]["std"] for g in params.GRADINGS]),
        "m": np.array([O[r].shape[0] for r in params.ORDERS]),
        "R_O": np.array([observed_whitener(O[r], cov.Sigma).shape[0] for r in params.ORDERS]),
        "mean_O": np.array([parts[g]["mean_O"] for g in params.GRADINGS]).T,
        "R_Xi_split": trace(W_Xi, cov.Sigma),
        "ipc": np.array([ipc(W, sas, n) for n in IPC_TARGETS.values()]),
        "ipc_targets": np.array(list(IPC_TARGETS)),
    }
    for g in params.GRADINGS:
        out[f"C_{g}"] = parts[g]["C"]
        out[f"C_O_{g}"] = np.array(parts[g]["C_O"])
        out[f"C_Xi_{g}"] = parts[g]["C_Xi"]
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "reference.npz", **out)
    print(f"R = {out['R']}, spr(T) = {out['spr_T']:.4f}, kappa = {out['kappa']:.3g}")
    print("mean", np.round(out["mean"], 4), "std", np.round(out["std"], 4))
    print("ipc", np.round(out["ipc"], 6), "R_O", out["R_O"], f"R_Xi = {out['R_Xi_split']:.2f}")


if __name__ == "__main__":
    main()
