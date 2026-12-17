"""From a model to a centred state-affine system and its polynomial coefficients."""

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre

from . import params
from .models import channel_matrix, lindblad_generators, reset_matrices

NODES = 128  # Gauss-Legendre nodes on [0, 1] for the Lindblad reservoir
# Norm of the last kept coefficient, relative to max(1, largest norm). The quadrature of
# expm leaves a noise floor near 1e-14 (A_n) and 1e-13 (b_n): a lower value keeps noise.
TRUNCATION = 1e-12
MAX_DEGREE = 100  # beyond this degree the 128-node quadrature is no longer exact
THETA_NODES = 4096  # Gauss-Legendre nodes in theta for the pure encoding
REF = params.REF


@dataclass(frozen=True)
class SAS:
    """Centred state-affine system x_t = A(u_{t-1}) x_{t-1} + b(u_{t-1}), Eq. (sas).

    Stored by its polynomial coefficients, Eq. (channels): A(u) = sum_n A_n P_n(u),
    b(u) = sum_{n>=1} b_n P_n(u), n = 0 ... D.
    """

    A: np.ndarray  # (D+1, N, N), A[0] = Abar
    b: np.ndarray  # (D+1, N), b[0] = 0
    xbar: np.ndarray  # (N,), mean of the uncentred state
    n_q: int

    @property
    def D(self):
        return len(self.A) - 1

    @property
    def N(self):
        return self.A.shape[1]


def legendre(n_max, u):
    """Orthonormal shifted Legendre polynomials P_n(u) = sqrt(2n+1) P~_n(2u-1), n = 0 ... n_max.

    Orthonormal for mu = U[0, 1]; three-term recurrence of P~_n. Shape (n_max+1, len(u)).
    """
    x = 2 * np.asarray(u, float).ravel() - 1
    P = np.empty((n_max + 1, x.size))
    P[0] = 1
    if n_max >= 1:
        P[1] = x
    for n in range(1, n_max):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    return P * np.sqrt(2 * np.arange(n_max + 1) + 1)[:, None]


def gauss_legendre(K, a=0.0, b=1.0):
    """Nodes and weights of the K-node Gauss-Legendre rule on [a, b]."""
    x, w = roots_legendre(K)
    return a + (b - a) * (x + 1) / 2, w * (b - a) / 2


def _centred(A, beta, n_q):
    """Centred SAS by a shift of the state, Eq. (sas-uncentered) and App. centring-sas.

    xbar = (I - Abar)^{-1} beta_0, b_n = A_n xbar + beta_n for n >= 1, b_0 = 0.
    """
    xbar = np.linalg.solve(np.eye(A.shape[1]) - A[0], beta[0])
    if np.linalg.norm(A[0] @ xbar + beta[0] - xbar) >= 1e-13:
        raise RuntimeError("centring failed")
    b = A @ xbar + beta
    b[0] = 0
    return SAS(A, b, xbar, n_q)


def lindblad_sas(n_q=REF["n_q"], dt=REF["dt"], gamma=REF["gamma"], J=None, h=REF["h"]):
    """Centred SAS of the Lindblad reservoir, Eqs. (sas-general) and (channels).

    A(u) = M(u)[1:, 1:] and beta(u) = M(u)[1:, 0] / 2^(n_q/2) are projected on the P_n by
    the 128-node Gauss-Legendre rule, centred, then truncated at the largest degree D with
    ||A_n||_F or ||b_n|| at least 1e-12 max(1, largest norm). J is the n_q x n_q coupling
    matrix, by default the all-to-all couplings params.couplings(n_q). The defaults give the
    reference reservoir.
    """
    if J is None:
        J = params.couplings(n_q)
    G0, G1 = lindblad_generators(n_q, gamma, J, h)
    u, w = gauss_legendre(NODES)
    M = np.array([channel_matrix(G0, G1, dt, ui) for ui in u])
    P = legendre(NODES - 1, u) * w
    A = np.tensordot(P, M[:, 1:, 1:], axes=(1, 0))
    beta = P @ M[:, 1:, 0] / 2 ** (n_q / 2)
    sas = _centred(A, beta, n_q)
    norm_A = np.linalg.norm(sas.A, axis=(1, 2))
    norm_b = np.linalg.norm(sas.b, axis=1)
    keep = (norm_A >= TRUNCATION * max(1.0, norm_A.max())) | (norm_b >= TRUNCATION * max(1.0, norm_b.max()))
    D = np.flatnonzero(keep).max()
    if D > MAX_DEGREE:
        raise RuntimeError(f"truncation degree D = {D} > {MAX_DEGREE}: quadrature not exact")
    return SAS(sas.A[: D + 1], sas.b[: D + 1], sas.xbar, n_q)


def encoding_coefficients(encoding, D):
    """Coefficients z_n = E[r_z P_n] and x_n = E[r_x P_n], n = 0 ... D, of Eq. (app_reset_bloch).

    r_z = 1 - 2u = -P_1(u)/sqrt(3) for both encodings, so z_1 = -1/sqrt(3) is the only
    nonzero z_n. r_x = 0 (mixed) or 2 sqrt(u(1-u)) (pure); with u = sin^2(theta),
    x_n = int_0^{pi/2} sin^2(2 theta) P_n(sin^2 theta) d theta, by Gauss-Legendre in theta.
    """
    z = np.zeros(D + 1)
    z[1] = -1 / np.sqrt(3)
    x = np.zeros(D + 1)
    if encoding == "pure":
        theta, w = gauss_legendre(THETA_NODES, 0.0, np.pi / 2)
        x = legendre(D, np.sin(theta) ** 2) @ (w * np.sin(2 * theta) ** 2)
    return z, x


def reset_sas(encoding, D):
    """Centred SAS of the state-reset reservoir at the reference parameters, Eq. (app_reset_affine).

    A_n = delta_n0 A^I + z_n A^z + x_n A^x and beta_n likewise, from the matrices M^I, M^z,
    M^x of the same unitary for both encodings; D = 1 (mixed) or 256 (pure), no further
    truncation.
    """
    n_q = params.REF["n_q"]
    maps = np.array(reset_matrices(n_q, params.REF["dt"], params.couplings(n_q), params.REF["h"]))
    z, x = encoding_coefficients(encoding, D)
    c = np.column_stack([np.eye(D + 1)[0], z, x])  # (D+1, 3): weights of M^I, M^z, M^x
    A = np.tensordot(c, maps[:, 1:, 1:], axes=1)
    beta = c @ maps[:, 1:, 0] / 2 ** (n_q / 2)
    return _centred(A, beta, n_q)
