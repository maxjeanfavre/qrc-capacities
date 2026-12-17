"""Tests of qrc.trajectories: Chebyshev propagator and trajectory regression."""

import functools
import itertools
from pathlib import Path

import numpy as np
import pytest
import qutip as qt

from qrc import params
from qrc.models import lindblad_generators
from qrc.trajectories import chebyshev, gram_matrices, inputs, propagate, targets, trajectory_scores

EXACT = (0.525304, 0.350916)  # individual capacities of the Fig. 2 targets, as printed in the paper
STREAMS, RECORDED = 10, 20_000  # the short run
GOLDEN = Path(__file__).parent / "golden" / "trajectories.npz"
SIGMA = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))


@pytest.fixture(scope="module")
def series():
    """Chebyshev series of M(u) at the reference point: (C, error)."""
    p = params.REF
    return chebyshev(*lindblad_generators(p["n_q"], p["gamma"], params.couplings(p["n_q"]), p["h"]), p["dt"])


@pytest.fixture(scope="module")
def short_run(series):
    """Scores of the short run, its inputs, and the states of streams 0 and 1 after each input."""
    u = inputs(STREAMS, params.WASHOUT + RECORDED)
    kept = []

    def keep(states):
        for x in states:
            kept.append(x[:, :2].copy())
            yield x

    scores = trajectory_scores(gram_matrices(keep(propagate(series[0], u)), u, params.T_GRID[params.T_GRID <= RECORDED]))
    return scores, u, np.array(kept)


def site(op, i, n_q):
    return qt.tensor([op if k == i else qt.qeye(2) for k in range(n_q)])


def test_chebyshev(series):
    """K = 20 and an error below 1e-13 against expm at the reference point."""
    C, err = series
    assert len(C) == 20 and err < 1e-13


def test_propagation_matches_mesolve(series):
    """200 steps of stream 0 from the maximally mixed state against qt.mesolve, Eqs. (app_lindblad_map), (app_Hu).

    H(u), the damping and the Pauli strings (qubit 1 leftmost, lexicographic order) are built
    here from Eqs. (app_lindblad_map) and (app_Hu), independently of qrc.models.
    """
    n_q, h, dt, gamma = (params.REF[k] for k in ("n_q", "h", "dt", "gamma"))
    J = params.couplings(n_q)
    sx = [site(qt.sigmax(), i, n_q) for i in range(n_q)]
    H0 = sum(J[i, j] * sx[i] * sx[j] for i, j in itertools.combinations(range(n_q), 2))
    H0 += h * sum(site(qt.sigmaz(), i, n_q) for i in range(n_q))
    c_ops = [np.sqrt(gamma) * site(qt.sigmam(), i, n_q) for i in range(n_q)]
    strings = itertools.product(range(4), repeat=n_q)
    Lambda = np.array([functools.reduce(np.kron, [SIGMA[a] for a in s]) for s in strings]) / 2 ** (n_q / 2)
    options = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100_000}
    u = inputs(1, 200)
    rho = qt.qeye([2] * n_q) / 2**n_q
    error = 0.0
    for u_t, x in zip(u[:, 0], propagate(series[0], u)):
        rho = qt.mesolve(H0 + h * (1 + u_t) * sum(sx), rho, [0, dt], c_ops, options=options).states[-1]
        error = max(error, np.abs(x[:, 0] - np.real(np.einsum("aij,ji->a", Lambda[1:], rho.full()))).max())
    assert error < 1e-8


def test_gram_route_matches_lstsq(short_run):
    """Scores of stream 0 at T = 2 000 and 20 000 equal those of np.linalg.lstsq on its stored states.

    The readout [x_t, 1] is fitted on the first T recorded steps of stream 0 (train) and scored
    on every recorded step of stream 1 (test).
    """
    scores, u, kept = short_run
    z = np.concatenate([kept[params.WASHOUT :], np.ones((RECORDED, 1, 2))], axis=1)  # (steps, N + 1, stream)
    y = np.array(list(targets(u[:, :2], params.WASHOUT)))  # (steps, stream, target)
    for T in (2000, 20_000):
        w = np.linalg.lstsq(z[:T, :, 0], y[:T, 0], rcond=None)[0]
        train = 1 - np.sum((y[:T, 0] - z[:T, :, 0] @ w) ** 2, 0) / np.sum((y[:T, 0] - y[:T, 0].mean(0)) ** 2, 0)
        test = 1 - np.mean((y[:, 1] - z[:, :, 1] @ w) ** 2, 0) / np.var(y[:, 1], 0)
        c = np.searchsorted(params.T_GRID, T)
        assert np.abs(scores[0, c] - np.column_stack([train, test])).max() < 1e-10


def test_short_run_capacities(short_run):
    """10 streams, 20 000 recorded steps: mean test scores of the Fig. 2 targets within 0.02 of the exact values."""
    scores = short_run[0]
    assert np.abs(scores[:, -1, :2, 1].mean(0) - EXACT).max() < 0.02


def test_short_run_matches_reference(short_run):
    """Train scores at the 8 values T <= 20 000 of streams 0 ... 9 equal the reference scores to 1e-6.

    A train score at T depends only on the first T recorded steps of its stream. The shifts of
    the state and targets that condition the Gram matrices differ from those of the
    reference 100-stream run, but the fit has a constant, so only round-off changes.
    """
    scores = short_run[0]
    with np.load(GOLDEN) as golden:
        reference = golden["scores"][:STREAMS, : scores.shape[1], :, 0]
    assert np.abs(scores[..., 0] - reference).max() < 1e-6
