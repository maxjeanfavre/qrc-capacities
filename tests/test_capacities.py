"""Tests of qrc.capacities."""

import numpy as np
import pytest
import scipy.linalg as sl

from qrc import params
from qrc.capacities import (
    ipc,
    moments,
    noisy_whitener,
    observed_whitener,
    profile,
    readout_matrix,
    trace,
    whitener,
)
from qrc.lyapunov import covariance, ell, moment_covariances, sector_covariances
from qrc.models import lindblad_generators
from qrc.sas import legendre, reset_sas


def test_two_qubit_rank(small_cov):
    """R = 9 for two qubits, the bound of the exchange symmetry, Eq. (R-symmetry)."""
    assert whitener(small_cov).shape[0] == 9


@pytest.mark.parametrize("grading", params.GRADINGS)
def test_sum_rule_and_moments(small_sas, small_cov, grading):
    """sum_k C_k = R, Eq. (sumrule); the moments of the profile equal those of Eq. (Mq)."""
    W = whitener(small_cov)
    R = W.shape[0]
    ell_g = ell(grading, small_sas.D)
    C, rest = profile(W, sector_covariances(small_sas, ell_g, 600, small_cov))
    assert abs(C.sum() - R) < 1e-9 and abs(rest) < 1e-9
    k = np.arange(1, C.size + 1)
    mean, std = moments(W, moment_covariances(small_sas, ell_g, small_cov))
    assert abs(k @ C / R - mean) < 1e-8
    assert abs(np.sqrt(k**2 @ C / R - (k @ C / R) ** 2) - std) < 1e-8


def test_ipc_against_regression(small_sas, small_cov):
    """IPCs of P_1(u_-1) and P_2(u_-1) P_1(u_-2), Eq. (ipc), against least squares on a trajectory.

    2e5 steps of M(u) after a washout of 500, from the maximally mixed state; the state
    after the input u_t is paired with u_-1 = u_t.
    """
    n_q, washout, steps = 2, 500, 200_000
    G0, G1 = lindblad_generators(n_q, 0.1, params.couplings(n_q))
    u = np.random.default_rng(0).uniform(0, 1, washout + steps)
    x = np.eye(4**n_q)[0] / 2 ** (n_q / 2)
    states = np.empty((washout + steps, 4**n_q - 1))
    for start in range(0, u.size, 10_000):
        for t, M in enumerate(sl.expm(G0 + u[start : start + 10_000, None, None] * G1), start):
            x = M @ x
            states[t] = x[1:]
    P = legendre(2, u)
    targets = {(1,): P[1, washout:], (2, 1): P[2, washout:] * P[1, washout - 1 : -1]}
    F = np.column_stack([states[washout:], np.ones(steps)])
    W = whitener(small_cov)
    for multi_index, y in targets.items():
        residual = y - F @ np.linalg.lstsq(F, y, rcond=None)[0]
        assert abs(1 - residual.var() / y.var() - ipc(W, small_sas, multi_index)) < 5e-3


def test_readout_sizes():
    assert [readout_matrix(4, r).shape[0] for r in params.ORDERS] == [12, 54, 108, 81]
    assert readout_matrix(4).shape == (255, 255)


def test_noisy_bounds(ref_sas, ref_cov):
    """C_{k,Xi} <= C_{k,O} <= C_k, Eq. (noisy-bound), and R_Xi <= R_O <= R, at the reference point."""
    sas, Sigma = ref_sas, ref_cov.Sigma
    W = whitener(ref_cov)
    W_Xi = noisy_whitener(readout_matrix(4, params.ORDER_SPLIT), Sigma, sas.xbar, params.SHOTS_SPLIT)
    W_O = {r: observed_whitener(readout_matrix(4, r), Sigma) for r in params.ORDERS}
    assert trace(W_Xi, Sigma) <= W_O[params.ORDER_SPLIT].shape[0] <= W.shape[0]
    for grading, kmax in (("J", 30), ("S", 8), ("D", 12)):
        sectors = sector_covariances(sas, ell(grading, sas.D), kmax, ref_cov)
        C = profile(W, sectors)[0]
        for r in params.ORDERS:
            C_O = profile(W_O[r], sectors)[0]
            assert np.all(C_O <= C + 1e-10)
            if r == params.ORDER_SPLIT:
                assert np.all(profile(W_Xi, sectors)[0] <= C_O + 1e-10)


def test_reset_mixed_profiles_coincide():
    """For the mixed encoding every input enters linearly: C_S = C_D."""
    sas = reset_sas("mixed", params.RESET_D["mixed"])
    cov = covariance(sas)
    W = whitener(cov)
    C_S, C_D = (profile(W, sector_covariances(sas, ell(g, sas.D), 40, cov), cov.route == 1)[0] for g in "SD")
    assert np.abs(C_S - C_D).max() < 1e-9
