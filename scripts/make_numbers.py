"""Values quoted in the paper and rows of its two tables, from the files of data/.

Writes data/numbers.json, data/table_narma.tex and data/table_reset.tex. A missing data
file is skipped with a message, together with every value that needs it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from qrc import params

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name):
    path = DATA / f"{name}.npz"
    if not path.exists():
        print(f"skipped: data/{name}.npz is missing")
        return None
    return np.load(path, allow_pickle=False)


def fit_exponents(traj):
    """Exponents of the power-law fits of Fig. 2(b), on the points of positive relative error.

    Relative error |stream average - exact| / exact of the train and test scores of the
    two targets of Fig. 2, fitted by np.polyfit(log T, log error, 1).
    """
    out = {}
    for i, target in enumerate(traj["targets"][:2]):
        for j, kind in enumerate(("train", "test")):
            error = np.abs(traj["scores"][:, :, i, j].mean(axis=0) - traj["exact"][i]) / traj["exact"][i]
            keep = error > 0
            out[f"{target} {kind}"] = np.polyfit(np.log(traj["T"][keep]), np.log(error[keep]), 1)[0]
    return out


def reference_numbers(ref):
    mean, std = ref["mean"], ref["std"]
    r = params.ORDERS.index(params.ORDER_SPLIT)
    R, R_O, R_Xi = int(ref["R"]), int(ref["R_O"][r]), float(ref["R_Xi_split"])
    out = {"R": R, "spr_T": ref["spr_T"], "kappa": ref["kappa"], "ipc": dict(zip(ref["ipc_targets"].tolist(), ref["ipc"]))}
    for g, m, s in zip(params.GRADINGS, mean, std):
        out[f"mean_{g}"], out[f"std_{g}"] = m, s
    out["excess_degree"] = mean[2] - mean[1]
    out["mean_O_order_1"] = dict(zip(params.GRADINGS, ref["mean_O"][params.ORDERS.index(1)]))
    out.update(R_O_order_2=R_O, R_Xi_order_2=R_Xi, unresolved_order_2=R_O - R_Xi, unobserved_order_2=R - R_O)
    return out


def size_numbers(size):
    """R against n_q, and the shares of the linear sector D = 1 and of S >= 4 of Fig. 7."""
    n_q = size["n_q"].tolist()
    return {
        "R_n_q": dict(zip(n_q, size["R"])),
        "linear_share_n_q": dict(zip(n_q, size["classes_D"][:, 0] / size["R"])),
        "four_times_share_n_q": dict(zip(n_q, size["classes_S"][:, -1] / size["R"])),
    }


def reset_table(reset, ref):
    """Rows of the reset table: the Lindblad reservoir at its reference point, then the two encodings."""
    rows = [] if ref is None else [("Lindblad", ref["R"], ref["spr_T"], ref["mean"])]
    for i, encoding in enumerate(reset["encodings"]):
        rows.append((f"Reset, {encoding} encoding", reset["R"][i], reset["spr_T"][i], reset["mean"][i]))
    return [f"{name} & {int(R)} & {spr:.3f} & " + " & ".join(f"{m:.1f}" for m in mean) + r" \\" for name, R, spr, mean in rows]


def narma_table(narma, traj):
    rows = []
    for i, L in enumerate(narma["L"]):
        trajectory = "--"
        if traj is not None:
            target = traj["targets"].tolist().index(f"NARMA{L}")
            trajectory = f"{traj['scores'][:, -1, target, 1].mean():.3f}"
        rows.append(f"{L} & {narma['kernel'][i]:.3f} & {narma['individual'][i]:.3f} & {trajectory}" + r" \\")
    return rows


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    numbers = {}
    ref, sweep, size = load("reference"), load("dt_sweep"), load("size")
    reset, narma, traj = load("state_reset"), load("narma"), load("trajectories")
    if ref is not None:
        numbers["reference"] = reference_numbers(ref)
    if sweep is not None:
        numbers["mean_J_dt_0.1"] = sweep["mean"][np.argmin(np.abs(sweep["dt"] - 0.1)), 0]
    if size is not None:
        numbers.update(size_numbers(size))
    if traj is not None:
        numbers["fig2_exact"] = dict(zip(traj["targets"][:2].tolist(), traj["exact"]))
        numbers["fig2_fit_exponents"] = fit_exponents(traj)
    if reset is not None:
        numbers["spr_T_reset"] = dict(zip(reset["encodings"].tolist(), reset["spr_T"]))
        (DATA / "table_reset.tex").write_text("\n".join(reset_table(reset, ref)) + "\n")
    if narma is not None:
        over = narma["individual"] / narma["kernel"] - 1
        numbers["narma_overestimate"] = dict(zip(narma["L"].tolist(), over))
        if traj is None:
            print("table_narma.tex: Trajectory column left empty (data/trajectories.npz is missing)")
        (DATA / "table_narma.tex").write_text("\n".join(narma_table(narma, traj)) + "\n")
    with open(DATA / "numbers.json", "w") as f:
        json.dump(numbers, f, indent=2, default=lambda x: x.tolist())
    print(f"wrote data/numbers.json ({len(numbers)} entries)")


if __name__ == "__main__":
    main()
