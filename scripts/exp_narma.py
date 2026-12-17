"""NARMA targets -> data/narma.npz (Kernel and Individual columns of the NARMA table).

For each L, the coefficients f_n of the centred NARMA(L) target, Eq. (narma), on the basis
functions P_1(u_-j), j = 1 ... L+40, and P_1(u_-i) P_1(u_-(i+L-1)), i = 1 ... L+40, are
fitted by least squares on a long input stream; then the kernel and the individual
capacities of the reference reservoir give its capacity, Eqs. (kernel) and (diag-split).

    python scripts/exp_narma.py [--workers N]
"""

import argparse
from pathlib import Path

import numpy as np

from qrc import params
from qrc.capacities import kernel, target_capacity, whitener
from qrc.lyapunov import covariance
from qrc.parallel import run
from qrc.sas import legendre, lindblad_sas
from qrc.trajectories import narma

DATA = Path(__file__).resolve().parents[1] / "data"
BLOCK = 100_000  # samples per block of the normal equations


def multi_indices(L):
    """P_1(u_-j), j = 1 ... L+40, then P_1(u_-i) P_1(u_-(i+L-1)), i = 1 ... L+40."""
    lags = range(1, L + params.NARMA_EXTRA_LAG + 1)
    singles = [(0,) * (j - 1) + (1,) for j in lags]
    products = [(0,) * (i - 1) + (1,) + (0,) * (L - 2) + (1,) for i in lags]
    return singles + products


def basis_values(P, t, indices):
    """P_n at the samples t, with u_-j = u_{t-j+1}: shape (len(t), len(indices))."""
    out = np.ones((t.size, len(indices)))
    for c, n in enumerate(indices):
        for k in np.flatnonzero(n):
            out[:, c] *= P[n[k], t - k]
    return out


def coefficients(L):
    """Least-squares coefficients f_n of the centred NARMA(L) target and eps^2 = residual / target variance."""
    total = params.NARMA_SAMPLES + params.NARMA_WASHOUT
    u = np.random.default_rng([params.NARMA_SEED, L]).uniform(0, 1, total)
    y = np.fromiter((y_t[0] for y_t in narma(u[:, None], L)), float, total)[params.NARMA_WASHOUT :]
    y = y - y.mean()
    P = legendre(1, u)
    indices = multi_indices(L)
    G = np.zeros((len(indices), len(indices)))
    h = np.zeros(len(indices))
    for start in range(params.NARMA_WASHOUT, total, BLOCK):
        t = np.arange(start, min(start + BLOCK, total))
        F = basis_values(P, t, indices)
        G += F.T @ F
        h += F.T @ y[t - params.NARMA_WASHOUT]
    f = np.linalg.solve(G, h)
    return indices, f, 1 - h @ f / (y @ y)


def point(L):
    """One NARMA(L) target: kernel and individual capacities, eps^2 and the number of basis functions."""
    indices, f, eps2 = coefficients(L)
    sas = lindblad_sas()
    K = kernel(whitener(covariance(sas)), sas, indices)
    capacity, individual = target_capacity(K, f)
    return {"kernel": capacity, "individual": individual, "eps2": eps2, "n_basis": len(indices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, help="number of processes (default: every core)")
    workers = parser.parse_args().workers

    results = run(point, params.NARMA_L, workers=workers)
    out = {"L": np.array(params.NARMA_L)}
    for key in ("kernel", "individual", "eps2", "n_basis"):
        out[key] = np.array([r[key] for r in results])
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "narma.npz", **out)
    for key in ("kernel", "individual", "eps2"):
        print(key, np.round(out[key], 5))


if __name__ == "__main__":
    main()
