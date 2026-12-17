"""Constants, couplings, grids and seeds of the experiments."""

import numpy as np

COUPLING_SEED = 20241291
STREAM_SEED = 20261001
NARMA_SEED = 7

# Reference reservoir: n_q = 4, (h, dt, gamma) = (1, 1, 0.1).
REF = {"n_q": 4, "h": 1.0, "dt": 1.0, "gamma": 0.1}

# Couplings (J12, J13, J14, J23, J24, J34), drawn once from U[-1/2, 1/2].
PAIRS = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
COUPLINGS = 0.5 * np.random.default_rng(COUPLING_SEED).uniform(-1, 1, 6)
if np.any(np.abs(COUPLINGS - (0.2870, 0.0464, -0.0581, 0.0800, 0.4569, 0.2374)) > 5e-5):
    raise ValueError("couplings do not round to Eq. (app-couplings)")

TOPOLOGIES = {
    "chain": ((1, 2), (2, 3), (3, 4)),
    "ring": ((1, 2), (2, 3), (3, 4), (1, 4)),
    "all": PAIRS,
}

GRADINGS = ("J", "S", "D")
KMAX = {"J": 200, "S": 120, "D": 120}
KPLOT = {"J": 60, "S": 14, "D": 20}
# First sector of each class (Figs. 7 and 11); the last class holds all k >= its first sector.
CLASSES = {
    "J": (1, 3, 5, 9, 17, 33, 65, 129),
    "S": (1, 2, 3, 4),
    "D": (1, 2, 3, 5, 9, 17),
}

DT_SWEEP = np.logspace(-1, 1, 25)
_DT = np.logspace(np.log10(1.9), 1, 34)
DT_DENSE = _DT[np.all(np.abs(np.log(_DT)[:, None] - np.log(DT_SWEEP)) > np.log(1.01), axis=1)]
DT_MAP = np.logspace(-1, 1, 9)
GAMMA_MAP = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
GAMMA_SWEEP = np.logspace(-3, np.log10(2), 30)
SHOTS = np.array([1e2, 1e3, 1e4, 1e5, 1e6])

ORDERS = (1, 2, 3, 4)
ORDER_SPLIT = 2
SHOTS_SPLIT = 1e4

NARMA_L = (2, 5, 10, 15, 20)
NARMA_SCALE = 0.02
NARMA_SAMPLES = 4_000_000
NARMA_WASHOUT = 5_000
NARMA_EXTRA_LAG = 40

STREAMS = 100
WASHOUT = 500
RECORDED = 200_000
# Training lengths T of Fig. 2: 15 log-spaced numbers of recorded steps, 2 000 to 200 000.
T_GRID = np.unique(np.round(np.logspace(np.log10(2000), np.log10(200000), 15)).astype(int))

# State-reset reservoir: truncation degree of each encoding, the control value, and the
# number of sectors of its profiles.
RESET_D = {"mixed": 1, "pure": 256}
RESET_D_CHECK = 128
RESET_KMAX = 60


def couplings(n_q=4, topology="all"):
    """Symmetric n_q x n_q matrix of the couplings J_ij, Eq. (app-couplings).

    Restricted to the qubits present and to the bonds of the topology; an absent
    bond has J_ij = 0.
    """
    J = np.zeros((n_q, n_q))
    for (i, j), value in zip(PAIRS, COUPLINGS):
        if j <= n_q and (i, j) in TOPOLOGIES[topology]:
            J[i - 1, j - 1] = J[j - 1, i - 1] = value
    return J
