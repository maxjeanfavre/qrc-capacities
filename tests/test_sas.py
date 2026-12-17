"""Tests of qrc.sas: polynomial coefficients of the propagator and the source."""

import numpy as np

from qrc import params
from qrc.models import channel_matrix, lindblad_generators
from qrc.sas import NODES, encoding_coefficients, gauss_legendre, legendre


def propagator(n_q, dt, gamma, u):
    """A(u) = M(u)[1:, 1:] at the reference parameters."""
    G0, G1 = lindblad_generators(n_q, gamma, params.couplings(n_q))
    return np.array([channel_matrix(G0, G1, dt, ui)[1:, 1:] for ui in np.atleast_1d(u)])


def test_legendre_orthonormal():
    u, w = gauss_legendre(64)
    P = legendre(20, u)
    assert np.abs((P * w) @ P.T - np.eye(21)).max() < 1e-13


def test_parseval(ref_sas):
    """sum_n A_n X A_n^T = sum_i w_i A(u_i) X A(u_i)^T at the reference point."""
    p = params.REF
    u, w = gauss_legendre(NODES)
    A = propagator(p["n_q"], p["dt"], p["gamma"], u)
    X = np.random.default_rng(0).standard_normal((ref_sas.N, ref_sas.N))
    lhs = sum(An @ X @ An.T for An in ref_sas.A)
    rhs = sum(wi * Ai @ X @ Ai.T for wi, Ai in zip(w, A))
    assert np.linalg.norm(lhs - rhs) < 1e-13 * np.linalg.norm(rhs)


def test_reconstruction(ref_sas):
    """sum_{n<=D} A_n P_n(u) = A(u) away from the quadrature nodes."""
    p = params.REF
    u = np.array([0.013, 0.271, 0.5, 0.666, 0.977])
    A = propagator(p["n_q"], p["dt"], p["gamma"], u)
    series = np.tensordot(legendre(ref_sas.D, u).T, ref_sas.A, axes=1)
    assert np.abs(series - A).max() < 1e-12


def test_pure_encoding_coefficients():
    """x_n = E[r_x P_n] for r_x = 2 sqrt(u(1-u)): x_0 = pi/4, Parseval, odd x_n vanish.

    A 4096-node Gauss-Legendre rule sums x_0 to about 1e-13 in double precision.
    """
    _, x = encoding_coefficients("pure", 256)
    assert abs(x[0] - np.pi / 4) < 1e-12
    assert abs(np.sum(x**2) - 2 / 3) < 1e-8
    assert np.abs(x[1::2]).max() < 1e-15
