"""Tests of qrc.lyapunov, on the two-qubit reservoir (h, dt, gamma) = (1, 1, 0.1) unless stated."""

import numpy as np
import pytest
import scipy.linalg as sl

from qrc.capacities import moments, profile, whitener
from qrc.lyapunov import (
    Covariance,
    OneTerm,
    Q,
    ell,
    factor_lyapunov,
    moment_covariances,
    sector_covariances,
)
from qrc.params import GRADINGS


def relative(X, Y):
    return np.linalg.norm(X - Y) / np.linalg.norm(Y)


def test_solve_lyapunov_matches_dense(small_sas, small_cov):
    """GMRES solution of Sigma = T[Sigma] + Q equals the dense Kronecker solve."""
    N = small_sas.N
    dense = np.eye(N * N) - sum(np.kron(A, A) for A in small_sas.A)
    Sigma = np.linalg.solve(dense, Q(small_sas).ravel()).reshape(N, N)
    assert relative(small_cov.Sigma, Sigma) < 1e-12


@pytest.mark.parametrize("which", ["small", "ref"])
def test_one_term_matches_scipy(which, small_sas, ref_sas):
    """OneTerm.solve equals scipy's solve_discrete_lyapunov."""
    sas = small_sas if which == "small" else ref_sas
    Y = np.random.default_rng(1).standard_normal((sas.N, sas.N))
    Y = Y @ Y.T
    X = OneTerm(sas.A[0]).solve(Y)
    assert relative(X, sl.solve_discrete_lyapunov(sas.A[0], Y)) < 1e-12


@pytest.mark.parametrize("grading", GRADINGS)
def test_sectors_add_up(small_sas, small_cov, grading):
    """sum_k Sigma_k = Sigma and sum_k k Sigma_k = Sigma^<1>, over long chains."""
    ell_g = ell(grading, small_sas.D)
    sectors = sector_covariances(small_sas, ell_g, 600, small_cov)
    assert relative(sum(sectors), small_cov.Sigma) < 1e-10
    first = moment_covariances(small_sas, ell_g, small_cov, q=1)[0]
    assert relative(sum(k * X for k, X in enumerate(sectors, 1)), first) < 1e-10


def test_factor_route_at_reference(ref_sas, ref_cov):
    """The factor route reproduces the closed form at the (well-conditioned) reference point."""
    sas = ref_sas
    Z = factor_lyapunov(sas.A, sas.b[1:].T)
    assert relative(Z @ Z.T, ref_cov.Sigma) < 1e-12
    cov = Covariance(ref_cov.Sigma, ref_cov.eigenvalues, Z, ref_cov.one_term)
    W, W_factor = whitener(ref_cov), whitener(cov)
    assert W_factor.shape == W.shape == (255, 255)
    for grading, kmax in (("J", 10), ("S", 3), ("D", 4)):
        ell_g = ell(grading, sas.D)
        C = profile(W, sector_covariances(sas, ell_g, kmax, ref_cov))[0]
        C_factor = profile(W_factor, sector_covariances(sas, ell_g, kmax, cov), factor=True)[0]
        assert np.allclose(C_factor, C, rtol=1e-9, atol=0)
    ell_D = ell("D", sas.D)
    mean = moments(W, moment_covariances(sas, ell_D, ref_cov, q=1))
    mean_factor = moments(W_factor, moment_covariances(sas, ell_D, cov, q=1), factor=True)
    assert abs(mean_factor - mean) < 1e-9 * mean
