"""Capacities as traces tr[Sigma^+ X].

Each capacity uses one matrix W with Sigma^+ = W^T W on the kept directions, so that
tr[Sigma^+ X] = tr(W X W^T), or ||W Y||_F^2 for a factor X = Y Y^T. The closed-form and
factor routes differ only in how W is built.
"""

import numpy as np
import scipy.linalg as sl

from .lyapunov import ell, moment_covariances, sector_covariances
from .models import pauli_order
from .params import GRADINGS

CUTOFF = 1e-14  # kept eigenvalues of Sigma, relative to the largest (closed-form route)
FACTOR_CUTOFF = 1e-12  # kept singular values of Z, relative to the largest (factor route)


def whitener(cov):
    """W with Sigma^+ = W^T W on the kept directions; R = rank Sigma = number of rows, Eq. (R_rank).

    Closed form: Sigma = V diag(lambda) V^T, lambda >= 1e-14 lambda_max kept,
    W = diag(lambda^-1/2) V^T. Factor: Z = U diag(s) P^T, s >= 1e-12 s_max kept,
    W = diag(1/s) U^T.
    """
    if cov.Z is None:
        lam, V = np.linalg.eigh(cov.Sigma)
        keep = lam >= CUTOFF * lam[-1]
        return (V[:, keep] / np.sqrt(lam[keep])).T
    U, s, _ = np.linalg.svd(cov.Z, full_matrices=False)
    keep = s >= FACTOR_CUTOFF * s[0]
    return (U[:, keep] / s[keep]).T


def trace(W, X, factor=False):
    """tr[Sigma^+ X] = tr(W X W^T), or ||W X||_F^2 when X is a factor, Eq. (Ck)."""
    WX = W @ X
    return float(np.sum(WX**2) if factor else np.sum(WX * W))


def profile(W, sectors, factor=False):
    """Profile C_k = tr[Sigma^+ Sigma_k], k = 1 ... kmax, Eq. (Ck), and the rest R - sum_k C_k, Eq. (sumrule)."""
    C = np.array([trace(W, X, factor) for X in sectors])
    return C, W.shape[0] - C.sum()


def moments(W, moment_covs, factor=False):
    """Mean <k> = tr[Sigma^+ Sigma^<1>]/R and, given Sigma^<2>, sigma_k = sqrt(<k^2> - <k>^2), Eq. (Mq)."""
    R = W.shape[0]
    mean = trace(W, moment_covs[0], factor) / R
    if len(moment_covs) == 1:
        return mean
    return mean, np.sqrt(trace(W, moment_covs[1], factor) / R - mean**2)


def class_capacities(C, R, first):
    """Capacities of the classes starting at the sectors `first` (Figs. 7 and 11).

    A class sums the C_k of its sectors; the last class is R minus the others, by the sum rule.
    """
    out = [C[a - 1 : b - 1].sum() for a, b in zip(first[:-1], first[1:])]
    return np.array(out + [R - sum(out)])


def graded_means(sas, cov, W, q=1):
    """Means (q = 1), or means and standard deviations (q = 2), of the profiles (J, S, D), Eq. (Mq)."""
    factor = cov.Z is not None
    return np.array([moments(W, moment_covariances(sas, ell(g, sas.D), cov, q), factor) for g in GRADINGS])


def graded_profiles(sas, cov, W, kmax):
    """Profiles C_k, k = 1 ... kmax[g], of the gradings g = J, S, D, Eq. (Ck)."""
    factor = cov.Z is not None
    return {g: profile(W, sector_covariances(sas, ell(g, sas.D), kmax[g], cov), factor)[0] for g in GRADINGS}


def path_coefficient(sas, multi_index):
    """Coefficient c_n = A_{n_1} ... A_{n_{J-1}} b_{n_J}, Eq. (path-terms).

    multi_index = (n_1, ..., n_J), n_1 acting on u_{-1} (the most recent input), n_J != 0.
    """
    c = sas.b[multi_index[-1]]
    for n in multi_index[-2::-1]:
        c = sas.A[n] @ c
    return c


def ipc(W, sas, multi_index):
    """Individual capacity C_n = c_n^T Sigma^+ c_n, Eq. (ipc)."""
    return float(np.sum((W @ path_coefficient(sas, multi_index)) ** 2))


def kernel(W, sas, multi_indices):
    """Capacity kernel K_nn' = c_n^T Sigma^+ c_n' on a list of multi-indices, Eq. (kernel)."""
    WC = W @ np.column_stack([path_coefficient(sas, n) for n in multi_indices])
    return WC.T @ WC


def target_capacity(K, f):
    """Capacities of the target sum_n f_n P_n, Eqs. (kernel) and (diag-split).

    Returns the kernel value f^T K f / sum f_n^2 and the individual-capacity estimate
    sum_n f_n^2 C_n / sum f_n^2.
    """
    norm2 = f @ f
    return float(f @ K @ f / norm2), float(f**2 @ np.diag(K) / norm2)


def readout_matrix(n_q, order=None):
    """Readout O = 2^(n_q/2) S_r of the Pauli strings with exactly r = order non-trivial factors, Eq. (app-obs-x).

    m = 12, 54, 108, 81 for r = 1 ... 4 at n_q = 4; order None gives the full readout
    O = 2^(n_q/2) I_N.
    """
    weight = pauli_order(n_q)
    rows = np.ones(weight.size, bool) if order is None else weight == order
    return 2 ** (n_q / 2) * np.eye(weight.size)[rows]


def observed_whitener(O, Sigma):
    """W_O = W' O with (O Sigma O^T)^+ = W'^T W' (cutoff 1e-14), Eqs. (Cobs), (obs-total).

    C_{k,O} = tr(W_O Sigma_k W_O^T) and R_O = rank O Sigma O^T = number of rows.
    """
    lam, V = np.linalg.eigh(O @ Sigma @ O.T)
    keep = lam >= CUTOFF * lam[-1]
    return (V[:, keep] / np.sqrt(lam[keep])).T @ O


def noisy_whitener(O, Sigma, xbar, shots):
    """W_Xi = L^{-1} O with L L^T = O Sigma O^T + Xi (Cholesky, no cutoff), Eqs. (Cnoisy), (Rnoisy).

    Xi is diagonal, Xi_aa = (1 - (O xbar)_a^2 - (O Sigma O^T)_aa) / N_shots, Eq. (Xi).
    C_{k,Xi} = tr(W_Xi Sigma_k W_Xi^T) and R_Xi = tr(W_Xi Sigma W_Xi^T).
    """
    S = O @ Sigma @ O.T
    Xi = (1 - (O @ xbar) ** 2 - np.diag(S)) / shots
    L = np.linalg.cholesky(S + np.diag(Xi))
    return sl.solve_triangular(L, O, lower=True)
