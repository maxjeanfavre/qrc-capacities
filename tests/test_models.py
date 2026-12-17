"""Tests of qrc.models: maps in the normalised Pauli basis."""

import numpy as np
import pytest
import qutip as qt
import scipy.linalg as sl

from qrc import params
from qrc.models import channel_matrix, lindblad_generators, pauli_strings, reset_matrices


def pauli_vector(rho, n_q):
    """Coordinates x_a = tr(rho Lambda_a), a = 0 ... N."""
    L = pauli_strings(n_q) / 2 ** (n_q / 2)
    return np.real(np.einsum("aij,ji->a", L, rho))


def site(op, i, n_q):
    return qt.tensor([op if k == i else qt.qeye(2) for k in range(n_q)])


def ising(n_q, J, h=1.0):
    """H_0 built independently of qrc.models."""
    H = 0 * site(qt.qeye(2), 0, n_q)
    for i in range(n_q):
        H += h * site(qt.sigmaz(), i, n_q)
        for j in range(i + 1, n_q):
            H += J[i, j] * site(qt.sigmax(), i, n_q) * site(qt.sigmax(), j, n_q)
    return H


def reset_bloch(u, encoding):
    """(r_z, r_x) of Eq. (app_reset_bloch)."""
    return 1 - 2 * u, (0.0 if encoding == "mixed" else 2 * np.sqrt(u * (1 - u)))


def test_trace_row():
    """Row 0 of M(u) is e_0 for both reservoirs: the trace is preserved."""
    J = params.couplings(4)
    G0, G1 = lindblad_generators(4, 0.1, J)
    maps = reset_matrices(4, 1.0, J)
    e0 = np.eye(256)[0]
    for u in (0.0, 0.37, 1.0):
        assert np.abs(channel_matrix(G0, G1, 1.0, u)[0] - e0).max() < 1e-14
        for encoding in ("mixed", "pure"):
            rz, rx = reset_bloch(u, encoding)
            M = maps[0] + rz * maps[1] + rx * maps[2]
            assert np.abs(M[0] - e0).max() < 1e-14


def test_lindblad_step_matches_mesolve():
    """One step M(u) equals qt.mesolve of Eq. (app_lindblad_map) on a random state.

    Three qubits with distinct couplings, so that a wrong qubit order would show.
    """
    n_q, dt, gamma, u = 3, 1.0, 0.1, 0.3
    J = params.couplings(n_q)
    M = channel_matrix(*lindblad_generators(n_q, gamma, J), dt, u)
    H = ising(n_q, J) + (1 + u) * sum(site(qt.sigmax(), i, n_q) for i in range(n_q))
    c_ops = [np.sqrt(gamma) * site(qt.sigmam(), i, n_q) for i in range(n_q)]
    rho0 = qt.rand_dm([2] * n_q, seed=1)
    options = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100_000}
    rho1 = qt.mesolve(H, rho0, [0, dt], c_ops, options=options).states[-1]
    error = M @ pauli_vector(rho0.full(), n_q) - pauli_vector(rho1.full(), n_q)
    assert np.abs(error).max() < 1e-9


@pytest.mark.parametrize("encoding", ["mixed", "pure"])
def test_reset_affine_form(encoding):
    """M^I + r_z M^z + r_x M^x equals U (rho_E(u) (x) tr_1 rho) U^dag, Eq. (app_reset_map)."""
    n_q, dt = 4, 1.0
    J = params.couplings(n_q)
    maps = reset_matrices(n_q, dt, J)
    U = sl.expm(-1j * dt * ising(n_q, J).full())
    for seed, u in enumerate(np.random.default_rng(5).uniform(0, 1, 5)):
        if encoding == "mixed":
            rho_E = np.diag([1 - u, u])
        else:
            psi = np.array([np.sqrt(1 - u), np.sqrt(u)])
            rho_E = np.outer(psi, psi)
        rho = qt.rand_dm([2] * n_q, seed=seed)
        out = U @ np.kron(rho_E, rho.ptrace([1, 2, 3]).full()) @ U.conj().T
        rz, rx = reset_bloch(u, encoding)
        M = maps[0] + rz * maps[1] + rx * maps[2]
        error = M @ pauli_vector(rho.full(), n_q) - pauli_vector(out, n_q)
        assert np.abs(error).max() < 1e-13
