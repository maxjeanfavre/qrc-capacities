"""Shared reservoirs of the tests, built once per session."""

import pytest

from qrc.lyapunov import covariance
from qrc.sas import lindblad_sas


@pytest.fixture(scope="session")
def ref_sas():
    """Lindblad reservoir at the reference point, n_q = 4, (h, dt, gamma) = (1, 1, 0.1)."""
    return lindblad_sas()


@pytest.fixture(scope="session")
def ref_cov(ref_sas):
    return covariance(ref_sas)


@pytest.fixture(scope="session")
def small_sas():
    """Two-qubit Lindblad reservoir, (h, dt, gamma) = (1, 1, 0.1)."""
    return lindblad_sas(n_q=2)


@pytest.fixture(scope="session")
def small_cov(small_sas):
    return covariance(small_sas)
