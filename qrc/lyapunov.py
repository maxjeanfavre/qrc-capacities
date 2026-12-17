"""Lyapunov equations of the covariances and their two routes.

Everything reduces to three operations on the coefficients of a SAS: apply T, solve
X = T[X] + Y (GMRES) and solve X - Abar X Abar^T = Y (Schur substitution). The factor
route redoes the same equations on factors Z, X = Z Z^T, when the fallback rule asks for it.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sl
from scipy.sparse.linalg import LinearOperator, eigs, gmres

GMRES = {"rtol": 1e-13, "atol": 0.0, "restart": 60}
CYCLES = 50  # GMRES restarts
RESIDUAL = 1e-12  # accepted ||X - T[X] - Y||_F / ||Y||_F once GMRES stops gaining
BAND = (1e-14, 1e-12)  # eigenvalues of Sigma, relative to the largest, that call for the factor route
FACTOR_TOL = 1e-14  # tail of the factor series, relative to its smallest eigenvalue
FACTOR_MAX_ITER = 200_000


def ell(grading, D):
    """Condition l(n), n = 0 ... D, of a grading, Eq. (contributions).

    l_J(n) = 1, l_S(n) = 1 for n != 0 and 0 otherwise, l_D(n) = n.
    """
    n = np.arange(D + 1)
    return {"J": np.ones(D + 1, int), "S": (n > 0).astype(int), "D": n}[grading]


def apply_T(sas, X, w=None):
    """sum_n w_n A_n X A_n^T (w_n = 1 by default), Eqs. (TQ), (weighted-maps), (grouped).

    One function for T, the weighted maps T_r and the grouped maps T^(k); terms with
    w_n = 0 are skipped.
    """
    A = sas.A
    if w is not None:
        w = np.asarray(w, float)
        n = np.flatnonzero(w)
        A, w = A[n], w[n]
    B = (A.reshape(-1, A.shape[2]) @ X).reshape(A.shape)
    if w is not None:
        B *= w[:, None, None]
    return np.tensordot(B, A, axes=([0, 2], [0, 2]))


def Q(sas, w=None):
    """sum_{n>=1} w_n b_n b_n^T (w_n = 1 by default): Q and Q_r, Eqs. (TQ), (weighted-maps)."""
    bw = sas.b if w is None else sas.b * np.asarray(w, float)[:, None]
    return bw.T @ sas.b


def spr_T(sas):
    """Spectral radius of T, Eq. (stability), by ARPACK on the map vec(X) -> vec(T[X]).

    The start vector vec(I) makes the result deterministic; 40 Arnoldi vectors cut the
    number of applications of T by a third at the reference point.
    """
    N = sas.N
    op = LinearOperator((N * N, N * N), matvec=lambda v: apply_T(sas, v.reshape(N, N)).ravel(), dtype=float)
    value = eigs(op, k=1, which="LM", tol=1e-10, v0=np.eye(N).ravel(), ncv=min(40, N * N - 1), return_eigenvectors=False)
    return float(np.abs(value[0]))


class OneTerm:
    """One-term equation X - Abar X Abar^T = Y on the complex Schur form Abar = U T U^H.

    The Schur form is computed once; each solve is a column-by-column substitution.
    """

    def __init__(self, Abar):
        self.T, self.U = sl.schur(Abar, output="complex")

    def solve(self, Y):
        """Solution X, symmetrised: (I - conj(T_jj) T) x_j = y_j + sum_{k>j} conj(T_jk) T x_k, j = N-1 ... 0.

        Each column is solved as (T - I/c) x_j = -rhs/c, c = conj(T_jj), by shifting the
        diagonal of a copy of T rather than forming I - c T.
        """
        T, U = self.T, self.U
        N = len(T)
        Yt = U.conj().T @ Y @ U
        X = np.zeros((N, N), complex)
        TX = np.zeros((N, N), complex)
        shifted = np.array(T, order="F")
        d = np.arange(N)
        for j in range(N - 1, -1, -1):
            rhs = Yt[:, j] + TX[:, j + 1 :] @ T[j, j + 1 :].conj()
            c = T[j, j].conj()
            if c == 0:
                X[:, j] = rhs
            else:
                shifted[d, d] = T[d, d] - 1 / c
                X[:, j] = sl.solve_triangular(shifted, -rhs / c, check_finite=False)
            TX[:, j] = T @ X[:, j]
        X = np.real(U @ X @ U.conj().T)
        return (X + X.T) / 2


def solve_lyapunov(sas, Y, one_term):
    """Solution X of X = T[X] + Y, Eq. (lyapunov), by GMRES on vec(X).

    Matrix-free operator vec(X - T[X]), preconditioned by the one-term equation. GMRES(60)
    is restarted from the verified residual of the symmetrised X, at most 50 times. It
    stops at a relative residual of 1e-13, or below 1e-12 once a restart no longer halves
    it (the rounding floor, about 1e-16 ||X|| / ||Y||, reached where the memory is long).
    Raises if the residual stays above 1e-12.
    """
    N = sas.N
    shape = (N * N, N * N)
    op = LinearOperator(shape, matvec=lambda v: (v.reshape(N, N) - apply_T(sas, v.reshape(N, N))).ravel(), dtype=float)
    pre = LinearOperator(shape, matvec=lambda v: one_term.solve(v.reshape(N, N)).ravel(), dtype=float)
    scale = np.linalg.norm(Y)
    if scale == 0:
        return np.zeros_like(Y)
    X, previous = np.zeros_like(Y), np.inf
    for _ in range(CYCLES):
        x, _ = gmres(op, Y.ravel(), x0=X.ravel(), M=pre, maxiter=1, **GMRES)
        X = x.reshape(N, N)
        X = (X + X.T) / 2
        residual = np.linalg.norm(X - apply_T(sas, X) - Y) / scale
        if residual <= GMRES["rtol"] or RESIDUAL >= residual > previous / 2:
            return X
        previous = residual
    raise RuntimeError(f"GMRES did not converge: relative residual {residual:.2e}")


@dataclass(frozen=True)
class Covariance:
    """Covariance Sigma of the state, Eq. (lyapunov), and the route chosen for its point."""

    Sigma: np.ndarray  # GMRES solution
    eigenvalues: np.ndarray  # of Sigma, ascending
    Z: np.ndarray | None  # factor, Sigma = Z Z^T, on the factor route; None on the closed-form route
    one_term: OneTerm  # Schur form of Abar, shared by all solves of the point

    @property
    def route(self):
        """0 for the closed-form route, 1 for the factor route."""
        return int(self.Z is not None)

    @property
    def kappa(self):
        """Condition number lambda_max / lambda_min of Sigma (from Z on the factor route)."""
        if self.Z is None:
            return float(self.eigenvalues[-1] / self.eigenvalues[0])
        s = np.linalg.svd(self.Z, compute_uv=False)
        return float((s[0] / s[-1]) ** 2)


def covariance(sas):
    """Covariance Sigma = T[Sigma] + Q, Eq. (lyapunov), with the fallback rule.

    Sigma is solved by GMRES. If one of its eigenvalues lies in [1e-14, 1e-12) times the
    largest, the whole point (Sigma, sectors, moments) takes the factor route, and Sigma
    is also computed as a factor Z (App. computation).
    """
    one_term = OneTerm(sas.A[0])
    Sigma = solve_lyapunov(sas, Q(sas), one_term)
    lam = np.linalg.eigvalsh(Sigma)
    rel = lam / lam[-1]
    Z = None
    if np.any((rel >= BAND[0]) & (rel < BAND[1])):
        Z = factor_lyapunov(sas.A, sas.b[1:].T)
    return Covariance(Sigma, lam, Z, one_term)


def compress(W):
    """Factor with at most N columns and the same W W^T: R^T from the QR of W^T (App. computation)."""
    N = W.shape[0]
    if W.shape[1] <= N:
        return W
    return sl.qr(W.T, mode="r")[0][:N].T


def _stack(maps, Y):
    """[M_0 Y, M_1 Y, ...] side by side, for the stack of matrices maps."""
    MY = (maps.reshape(-1, maps.shape[2]) @ Y).reshape(len(maps), maps.shape[1], Y.shape[1])
    return MY.transpose(1, 0, 2).reshape(maps.shape[1], -1)


def factor_lyapunov(maps, F):
    """Factor of sum_{m>=0} T^m[F F^T], T[X] = sum_M M X M^T over the stack maps (App. computation, Hammarling 1982).

    maps holds the A_n, or Abar alone for the one-term equation. The terms Y_m Y_m^T =
    T^m[F F^T] are summed until ||Y_m||^2 / (1 - rho) <= 1e-14 lambda_floor, with
    rho = min(||Y_m||^2 / ||Y_{m-1}||^2, 0.999999) and lambda_floor = max(s_min^2, 1e-24 s_max^2)
    from the singular values of the sum, updated every 5 iterations.
    """
    Y = compress(F)
    S = Y
    previous = np.sum(Y**2)
    for m in range(1, FACTOR_MAX_ITER + 1):
        Y = compress(_stack(maps, Y))
        S = compress(np.hstack([S, Y]))
        current = np.sum(Y**2)
        if current == 0:
            return S
        rho = min(current / previous, 0.999999)
        previous = current
        if m % 5 == 1:
            s = np.linalg.svd(S, compute_uv=False)
            floor = max(s[-1] ** 2, 1e-24 * s[0] ** 2)
        if current / (1 - rho) <= FACTOR_TOL * floor:
            return S
    raise RuntimeError("factor series did not converge")


def sector_covariances(sas, ell, kmax, cov):
    """Graded covariances Sigma_k, k = 1 ... kmax, Eqs. (app-ungrouped), (delay-lyap), (multitime-lyap), (degree-lyap).

    Sigma_k = sum_{n | l(n)=0} A_n Sigma_k A_n^T + Y_k, with Sigma_j = 0 for j <= 0 and
    Y_k = sum_{n | 1<=l(n)<k} A_n Sigma_{k-l(n)} A_n^T + sum_{n>=1 | l(n)=k} b_n b_n^T.
    The group l = 0 is empty (Sigma_k = Y_k) or {0} (one-term equation); any other
    group raises. On the factor route, the factors Z_k are returned instead.
    """
    n = np.arange(sas.D + 1)
    zero = n[ell == 0]
    if zero.size and not np.array_equal(zero, [0]):
        raise ValueError("the group l = 0 must be empty or {0}")
    out = []
    for k in range(1, kmax + 1):
        older = n[(ell >= 1) & (ell < k)]
        if cov.Z is None:
            Y = Q(sas, ell == k)
            for v in np.unique(ell[older]):
                Y += apply_T(sas, out[k - v - 1], ell == v)
            X = cov.one_term.solve(Y) if zero.size else (Y + Y.T) / 2
        else:
            source = sas.b[(ell == k) & (n >= 1)].T
            F = compress(np.hstack([sas.A[i] @ out[k - ell[i] - 1] for i in older] + [source]))
            X = factor_lyapunov(sas.A[:1], F) if zero.size else F
        out.append(X)
    return out


def moment_covariances(sas, ell, cov, q=2):
    """Moment covariances Sigma^<1> and, for q = 2, Sigma^<2>, Eqs. (moment1), (moment2).

    Sigma^<1> = T[Sigma^<1>] + T_1[Sigma] + Q_1 and
    Sigma^<2> = T[Sigma^<2>] + 2 T_1[Sigma^<1>] + T_2[Sigma] + Q_2, one Lyapunov equation
    each. On the factor route, their factors are returned instead.
    """
    w = np.asarray(ell, float)
    if cov.Z is None:
        S1 = solve_lyapunov(sas, apply_T(sas, cov.Sigma, w) + Q(sas, w), cov.one_term)
        if q == 1:
            return [S1]
        Y2 = 2 * apply_T(sas, S1, w) + apply_T(sas, cov.Sigma, w**2) + Q(sas, w**2)
        return [S1, solve_lyapunov(sas, Y2, cov.one_term)]
    n = np.flatnonzero(w)
    A, b, w = sas.A[n], sas.b[n].T, w[n]
    Z1 = factor_lyapunov(sas.A, np.hstack([_stack(A * np.sqrt(w)[:, None, None], cov.Z), b * np.sqrt(w)]))
    if q == 1:
        return [Z1]
    F2 = np.hstack([_stack(A * np.sqrt(2 * w)[:, None, None], Z1), _stack(A * w[:, None, None], cov.Z), b * w])
    return [Z1, factor_lyapunov(sas.A, F2)]
