"""Generators, maps and normalised Pauli basis of the two reservoirs.

Every map is returned as its real (N+1) x (N+1) matrix M_ab = tr[Lambda_a Phi(Lambda_b)]
in the normalised Pauli basis Lambda_a = P_a / 2^(n_q/2), a = 0 ... N, N = 4^n_q - 1,
where Lambda_0 is proportional to the identity. The rest of the package only sees
these matrices.
"""

import itertools

import numpy as np
import qutip as qt
import scipy.linalg as sl

# I, X, Y, Z
SIGMA = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def pauli_strings(n_q):
    """Pauli strings P_a, shape (4^n_q, d, d), d = 2^n_q.

    Lexicographic order of (a_1, ..., a_nq), a_i in {0: I, 1: X, 2: Y, 3: Z}. Qubit 1
    is the leftmost Kronecker factor and P_0 is the identity.
    """
    out = []
    for a in itertools.product(range(4), repeat=n_q):
        P = np.ones((1, 1), complex)
        for ai in a:
            P = np.kron(P, SIGMA[ai])
        out.append(P)
    return np.array(out)


def pauli_order(n_q):
    """Number of non-trivial factors of the Pauli strings P_a, a = 1 ... N."""
    return np.array([np.count_nonzero(a) for a in itertools.product(range(4), repeat=n_q)])[1:]


def pauli_basis(n_q):
    """Bmat of shape (d^2, N+1): column a is vec(Lambda_a), stacked by columns as in QuTiP, Eq. (app-bloch)."""
    L = pauli_strings(n_q) / 2 ** (n_q / 2)
    return L.transpose(0, 2, 1).reshape(len(L), -1).T


def pauli_matrix(S, n_q):
    """Real matrix M = Re(Bmat^H S Bmat) of a superoperator S acting on column-stacked operators, Eq. (sas-general)."""
    B = pauli_basis(n_q)
    return np.real(B.conj().T @ S @ B)


def _site(op, i, n_q):
    """Operator op on qubit i (0-based) of n_q qubits."""
    return qt.tensor([op if k == i else qt.qeye(2) for k in range(n_q)])


def _ising(n_q, J, h):
    """H_0 = sum_{i<j} J_ij sigma^x_i sigma^x_j + h sum_i sigma^z_i, and the drive h sum_i sigma^x_i."""
    sx = [_site(qt.sigmax(), i, n_q) for i in range(n_q)]
    H0 = h * sum((_site(qt.sigmaz(), i, n_q) for i in range(1, n_q)), _site(qt.sigmaz(), 0, n_q))
    for i, j in itertools.combinations(range(n_q), 2):
        H0 += J[i, j] * sx[i] * sx[j]
    return H0, h * sum(sx[1:], sx[0])


def lindblad_generators(n_q, gamma, J, h=1.0):
    """Generator pieces (G0, G1) of the Lindblad reservoir, L(u) = G0 + u G1.

    Eqs. (app_lindblad_map) and (app_Hu): H(u) = H_0 + h (1 + u) sum_i sigma^x_i, with
    damping sqrt(gamma) sigma^-_i, sigma^- = |1><0| (qt.sigmam()). G0 is the matrix of
    L(0), G1 that of the drive -i[h sum_i sigma^x_i, .]. J is the n_q x n_q coupling
    matrix; only its entries i < j are used. Both are real (N+1) x (N+1) matrices in
    the normalised Pauli basis.
    """
    H0, drive = _ising(n_q, J, h)
    damping = [np.sqrt(gamma) * _site(qt.sigmam(), i, n_q) for i in range(n_q)]
    L0 = qt.liouvillian(H0 + drive, damping)
    L1 = qt.liouvillian(drive)
    return pauli_matrix(L0.full(), n_q), pauli_matrix(L1.full(), n_q)


def channel_matrix(G0, G1, dt, u):
    """Matrix M(u) = expm(dt (G0 + u G1)) of the channel Phi_u, Eq. (app-step).

    Shape (N+1, N+1); its row 0 is e_0 (trace preservation).
    """
    return sl.expm(dt * (G0 + u * G1))


def reset_matrices(n_q, dt, J, h=1.0):
    """Matrices (M^I, M^z, M^x) of the state-reset reservoir, Eqs. (app_reset_map), (app_reset_affine).

    Phi_u = Phi^I + r_z(u) Phi^z + r_x(u) Phi^x, with Phi^s(rho) = U (s/2 (x) tr_1 rho) U^dag
    for s in {I, sigma^z, sigma^x} and U = exp(-i H_0 dt): qubit 1 is reset, then the
    qubits evolve unitarily under H_0, without drive or damping.
    """
    d = 2**n_q
    H0, _ = _ising(n_q, J, h)
    U = sl.expm(-1j * dt * H0.full())
    L = pauli_strings(n_q) / 2 ** (n_q / 2)
    rest = np.einsum("biris->brs", L.reshape(-1, 2, d // 2, 2, d // 2))  # tr_1 Lambda_b
    out = []
    for s in (SIGMA[0], SIGMA[3], SIGMA[1]):
        image = np.einsum("ij,brs->birjs", s / 2, rest).reshape(-1, d, d)
        image = U @ image @ U.conj().T
        out.append(np.real(np.einsum("aij,bji->ab", L, image)))
    return tuple(out)
