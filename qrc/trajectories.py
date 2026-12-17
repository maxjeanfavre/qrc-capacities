"""Trajectory regression at the reference reservoir (App. computation, paragraph Trajectory regression).

Every input stream drives the reservoir from the maximally mixed state, all streams in lockstep.
A step applies the matrix M(u) of the channel Phi_u, Eq. (app-step), interpolated in u by a
Chebyshev series. The state read after input u_t is paired with the targets at time t, so that
u_{-j} = u_{t-j+1}. An affine readout of the full state is fitted by least squares from
per-stream Gram matrices, which hold everything the regression needs.
"""

import itertools

import numpy as np
import scipy.linalg as sl
from numpy.polynomial.chebyshev import chebvander

from . import params
from .models import channel_matrix
from .sas import legendre

TARGETS =("P1(u-3)", "P2(u-1)P1(u-2)") + tuple(f"NARMA{L}" for L in params.NARMA_L)
BLOCK = 1000  # recorded steps per update of the Gram matrices
CHEB_TOL = 1e-13  # largest entrywise error of the Chebyshev series of M(u) against expm


def chebyshev(G0, G1, dt):
    """Chebyshev series of M(u)[1:] = expm(dt (G0 + u G1))[1:] in x = 2u - 1, Eq. (app-step).

    Nodes x_j = cos(pi (j + 1/2) / K), j = 0 ... K-1; coefficients
    C_k = (2/K) sum_j M(u_j)[1:] T_k(x_j), with C_0 halved. Row 0 of M(u) is e_0 and is not
    interpolated. K starts at 12 and grows by 4 until the largest entrywise error against
    expm, at u = 0, u = 1 and 30 draws of default_rng(0).uniform, is below 1e-13.
    Returns C, of shape (K, N, N+1), and that error.
    """
    u_check = np.concatenate([[0.0, 1.0], np.random.default_rng(0).uniform(size=30)])
    exact = np.array([channel_matrix(G0, G1, dt, u)[1:] for u in u_check])
    for K in range(12, 61, 4):
        x = np.cos(np.pi * (np.arange(K) + 0.5) / K)
        M = np.array([channel_matrix(G0, G1, dt, (xj + 1) / 2)[1:] for xj in x])
        C = np.tensordot(chebvander(x, K - 1).T, M, axes=1) * (2 / K)
        C[0] /= 2
        err = np.abs(np.tensordot(chebvander(2 * u_check - 1, K - 1), C, axes=1) - exact).max()
        if err < CHEB_TOL:
            return C, float(err)
    raise RuntimeError("the Chebyshev series of M(u) has not converged at K = 60")


def inputs(streams, steps):
    """Input streams u, shape (steps, streams): stream i is default_rng([STREAM_SEED, i]).uniform(0, 1, steps)."""
    u = np.empty((steps, streams))
    for i in range(streams):
        u[:, i] = np.random.default_rng([params.STREAM_SEED, i]).uniform(0, 1, steps)
    return u


def propagate(C, u):
    """Yield the state after each input u_t, Eq. (app-step), every stream at once.

    C comes from chebyshev and u from inputs. The state X, of shape (N+1, S), starts from the
    maximally mixed state: row 0 holds tr(rho Lambda_0) = 2^(-n_q/2), rows 1: are zero. A step
    computes P = C_stack @ X, C_stack of shape (K N, N+1), then X[1:] = sum_k P_k T_k(2u_t - 1).
    Yields X[1:], of shape (N, S), as a new array at each step.
    """
    K, N = C.shape[:2]
    C_stack = C.reshape(K * N, N + 1)
    X = np.zeros((N + 1, u.shape[1]))
    X[0] = (N + 1) ** -0.25  # 2^(-n_q/2), as N + 1 = 4^n_q
    for u_t in u:
        x = np.einsum("kis,sk->is", (C_stack @ X).reshape(K, N, -1), chebvander(2 * u_t - 1, K - 1))
        X[1:] = x
        yield x


def narma(u, L):
    """Yield the NARMA(L) target y_t, Eq. (narma), for t = 0, 1, ..., every stream at once.

    y_t = 0 for t < L, then y_t = 0.3 y_{t-1} + 0.05 y_{t-1} sum_{j=1}^{L} y_{t-j}
    + 1.5 u~_{t-L} u~_{t-1} + 0.1, with u~ = 0.02 u. Computed over the whole stream from
    t = 0, y_t does not depend on u_t. u has shape (steps, S).
    """
    scale = params.NARMA_SCALE
    y = np.zeros((L, u.shape[1]))  # y_{t-L} ... y_{t-1}
    for t in range(len(u)):
        if t >= L:
            y_t = 0.3 * y[-1] + 0.05 * y[-1] * y.sum(0) + 1.5 * (scale * u[t - L]) * (scale * u[t - 1]) + 0.1
            y = np.vstack([y[1:], y_t])
        yield y[-1]


def targets(u, start):
    """Yield the seven TARGETS at t = start, start + 1, ..., each of shape (S, 7); start >= 2.

    P_1(u_-3) = P_1(u_{t-2}) and P_2(u_-1) P_1(u_-2) = P_2(u_t) P_1(u_{t-1}), with the
    orthonormal shifted Legendre polynomials P_n, then NARMA(L) for L = 2, 5, 10, 15, 20.
    """
    narmas = [itertools.islice(narma(u, L), start, None) for L in params.NARMA_L]
    for t, y in zip(range(start, len(u)), zip(*narmas)):
        P = legendre(2, u[t - 2 : t + 1]).reshape(3, 3, -1)  # P[n, j] = P_n(u_{t-2+j})
        yield np.column_stack([P[1, 0], P[2, 2] * P[1, 1], *y])


def gram_matrices(states, u, grid=params.T_GRID, washout=params.WASHOUT):
    """Yield, at each T of the grid, the Gram matrices of every stream over its first T recorded steps.

    states holds the state x_t after each input u_t (propagate); the first `washout` steps are
    not recorded. G = sum_t a_t a_t^T, with a_t = [x_t - x_ref, 1, targets at t - y_ref] of
    length N + 8, is accumulated by blocks of BLOCK recorded steps, split at each T. x_ref and
    y_ref, the mean state and targets over every stream and the washout steps washout/2 ...
    washout - 1, only condition the regression, which has a constant: y_ref removes the large
    mean of the NARMA targets from G. G, of shape (S, N + 8, N + 8), is one array updated in
    place; once the generator is exhausted, it holds every recorded step.
    """
    start = washout // 2
    pairs = zip(itertools.islice(states, start, None), targets(u, start))  # (x_t, targets at t)
    ref = np.mean([np.r_[x.mean(1), 0, y.mean(0)] for x, y in itertools.islice(pairs, washout - start)], axis=0)
    S = u.shape[1]
    a = np.empty((S, BLOCK, len(ref)))
    G = np.zeros((S, len(ref), len(ref)))
    fill = 0
    for T, (x, y) in enumerate(pairs, start=1):
        a[:, fill] = np.column_stack([x.T, np.ones(S), y]) - ref  # ref = [x_ref, 0, y_ref]
        fill += 1
        if fill == BLOCK or T in grid or T == len(u) - washout:
            G += a[:, :fill].transpose(0, 2, 1) @ a[:, :fill]
            fill = 0
            if T in grid:
                yield G


def fit(G):
    """Least-squares weights w of [x_t - x_ref, 1] for each target, shape (N + 1, 7), from one Gram matrix.

    Normal equations G_zz w = G_zy, z = [x_t - x_ref, 1], by Cholesky after Jacobi scaling.
    """
    n = len(G) - len(TARGETS)
    d = 1 / np.sqrt(np.diag(G)[:n])
    return d[:, None] * sl.cho_solve(sl.cho_factor(d[:, None] * G[:n, :n] * d), d[:, None] * G[:n, n:])


def score(G, w):
    """Score 1 - SSE/TSS of the weights w for each target, on the steps summed in the Gram matrix G.

    TSS is centred, so the score is also 1 - MSE/Var.
    """
    n = len(w)
    G_yy = np.diag(G)[n:]
    sse = G_yy - 2 * np.sum(w * G[:n, n:], 0) + np.sum(w * (G[:n, :n] @ w), 0)
    tss = G_yy - G[n - 1, n:] ** 2 / G[n - 1, n - 1]  # row n - 1 is the constant: G[n-1, n-1] = T
    return 1 - sse / tss


def trajectory_scores(grams):
    """Train and test scores from the Gram matrices of gram_matrices, shape (S, len(grid), 7, 2).

    At each T, stream i is fitted on its first T recorded steps and scored on them (train). The
    test score of the same weights uses every recorded step of stream (i + 1) mod S, that is the
    final Gram matrices. The last axis is (train, test).
    """
    train, weights = [], []
    for G in grams:
        weights.append([fit(g) for g in G])
        train.append([score(g, w) for g, w in zip(G, weights[-1])])
    G_test = np.roll(G, -1, axis=0)
    test = [[score(g, w) for g, w in zip(G_test, ws)] for ws in weights]
    return np.stack([train, test], axis=-1).transpose(1, 0, 2, 3)
