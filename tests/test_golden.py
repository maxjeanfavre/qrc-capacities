"""Every data/<name>.npz present against its reference tests/golden/<name>.npz.

One test per reference key. A missing data file or key is skipped, with the
reason, so the suite passes trivially while data/ is empty. NaN entries of a
reference (no reference value) are not compared. A relative tolerance
rtol bounds |data - reference| by rtol (|reference| + max|reference|): every capacity
is a trace against the same Sigma^+, so its rounding error scales with the largest
one. The 1e-6 tolerances loosen to 1e-4 at the points whose `route` is 1 in either
file. See tests/golden/README.md.
"""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA, GOLDEN = ROOT / "data", ROOT / "tests" / "golden"

#: kind, tolerance. equal: integers and strings; grid: parameter grids; abs, rel:
#: absolute and relative tolerances; band: within a factor 2; info: not compared.
RULES = {
    "R": ("equal", 0), "R_O": ("equal", 0), "route": ("equal", 0), "m": ("equal", 0), "n_q": ("equal", 0),
    "L": ("equal", 0), "n_basis": ("equal", 0), "T": ("equal", 0), "cheb_K": ("equal", 0),
    "R_D128": ("equal", 0), "lindblad_R": ("equal", 0), "targets": ("equal", 0), "ipc_targets": ("equal", 0),
    "topologies": ("equal", 0), "encodings": ("equal", 0),
    "dt": ("grid", 1e-12), "gamma": ("grid", 1e-12), "shots": ("grid", 1e-12), "dt_classes": ("grid", 1e-12),
    "spr_T": ("abs", 1e-6), "lindblad_spr_T": ("abs", 1e-6), "scores": ("abs", 1e-6),
    "kernel": ("rel", 1e-5), "individual": ("rel", 1e-5),
    # auxiliary keys
    "kappa": ("rel", 1e-3),        # lambda_min is the least accurate eigenvalue of Sigma
    "eps2": ("rel", 1e-3),         # a small residual, 1e-8 to 3e-4; absolute floor 1e-9
    "cheb_err": ("band", 2.0),     # round-off level, 2.5e-14
    "D": ("info", 0),              # depends on the truncation rule: indicative only
}
#: Means, standard deviations, profiles, classes, R_Xi, IPC: 1e-6 relative, 1e-4 at route points.
CAPACITIES = ("mean", "std", "C_", "classes_", "R_Xi", "ipc", "exact", "lindblad_mean")


def rule(key):
    if key in RULES:
        return RULES[key]
    if key.startswith(CAPACITIES):
        return "rel", 1e-6
    return "info", 0


def route_points(gold, data, key, shape):
    """True at the factor-route points along the leading axes of ``key``."""
    if "route" not in gold:
        return np.zeros(shape, bool)
    r = gold["route"] == 1
    if "route" in data and data["route"].shape == r.shape:
        r = r | (data["route"] == 1)
    if key.startswith("classes_") and "dt_classes" in gold:      # dt_sweep: classes on the 25-point grid
        dt = gold["dt"]
        r = np.array([r[np.argmin(np.abs(np.log(dt / x)))] for x in gold["dt_classes"]])
    if shape[:r.ndim] != r.shape:
        return np.zeros(shape, bool)
    return np.broadcast_to(r.reshape(r.shape + (1,) * (len(shape) - r.ndim)), shape)


def cases():
    out = []
    for path in sorted(GOLDEN.glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            out += [(path.stem, key) for key in z.files]
    return out


CASES = cases()


@pytest.mark.parametrize("name,key", CASES, ids=[f"{n}:{k}" for n, k in CASES])
def test_golden(name, key):
    path = DATA / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"data/{name}.npz not found (run scripts/exp_{name}.py)")
    with np.load(GOLDEN / f"{name}.npz", allow_pickle=False) as g, np.load(path, allow_pickle=False) as d:
        gold, data = {k: g[k] for k in g.files}, {k: d[k] for k in d.files}
    if key not in data:
        pytest.skip(f"data/{name}.npz has no key '{key}'")
    a, b = data[key], gold[key]
    kind, tol = rule(key)
    if kind == "info":
        pytest.skip(f"{name}:{key} is indicative, not compared: data {a.ravel()[:8]}, reference {b.ravel()[:8]}")
    assert a.shape == b.shape, f"{name}:{key}: shape {a.shape}, reference {b.shape}"
    if kind == "equal":
        assert np.array_equal(a, b), f"{name}:{key}: {a.ravel()[:8]} differs from reference {b.ravel()[:8]}"
        return
    a, b = a.astype(float), b.astype(float)
    known = np.isfinite(b)
    assert np.all(np.isfinite(a[known])), f"{name}:{key}: non-finite values where the reference has values"
    if kind == "grid":
        np.testing.assert_allclose(a, b, rtol=tol, atol=0, err_msg=f"{name}:{key}")
    elif kind == "band":
        assert np.all((a[known] >= b[known] / tol) & (a[known] <= b[known] * tol)), f"{name}:{key}: {a} vs {b}"
    elif kind == "abs":
        err = np.abs(a - b)[known]
        assert err.max() <= tol, f"{name}:{key}: max |diff| {err.max():.2e} > {tol:g}"
    else:
        rtol = np.full(b.shape, tol)
        if tol == 1e-6:
            rtol[route_points(gold, data, key, b.shape)] = 1e-4
        floor = rtol * np.max(np.abs(b[known]))
        if key == "eps2":
            floor = np.maximum(floor, 1e-9)
        excess = np.where(known, np.abs(a - b) - rtol * np.abs(b) - floor, -np.inf)
        i = tuple(int(j) for j in np.unravel_index(np.argmax(excess), b.shape))
        assert excess[i] <= 0, (f"{name}:{key}: {int((excess > 0).sum())} entries outside the tolerance; worst "
                                f"at {i}: {a[i]:.10g}, reference {b[i]:.10g} (rtol {rtol[i]:g})")
