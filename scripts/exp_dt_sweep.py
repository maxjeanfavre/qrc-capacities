"""Time-step sweep at gamma = 0.1 -> data/dt_sweep.npz (Figs. 4 and 11).

At the 55 time steps of DT_SWEEP and DT_DENSE: Sigma with the fallback rule, R and the
three means; at the 25 time steps of DT_SWEEP, also the class capacities.

    python scripts/exp_dt_sweep.py [--workers N]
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


def point(dt, classes):
    """One time step: R, means (J, S, D), route, D and, if asked, the class capacities."""
    sas = lindblad_sas(dt=dt)
    cov = covariance(sas)
    W = whitener(cov)
    out = {"R": W.shape[0], "mean": graded_means(sas, cov, W), "route": cov.route, "D": sas.D}
    if classes:
        profiles = graded_profiles(sas, cov, W, {g: params.CLASSES[g][-1] - 1 for g in params.GRADINGS})
        for g in params.GRADINGS:
            out[f"classes_{g}"] = class_capacities(profiles[g], out["R"], params.CLASSES[g])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    dt = np.sort(np.concatenate([params.DT_SWEEP, params.DT_DENSE]))
    classes = np.isin(dt, params.DT_SWEEP)
    results = run(point, dt, classes, workers=workers)
    out = {"dt": dt, "dt_classes": dt[classes]}
    for key in ("mean", "R", "route", "D"):
        out[key] = np.array([r[key] for r in results])
    for g in params.GRADINGS:
        out[f"classes_{g}"] = np.array([r[f"classes_{g}"] for r in results if f"classes_{g}" in r])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "dt_sweep.npz", **out)
    print(f"factor route at dt = {np.round(dt[out['route'] == 1], 2)}; <J> at dt = 0.1: {out['mean'][0, 0]:.2f}")


if __name__ == "__main__":
    main()
