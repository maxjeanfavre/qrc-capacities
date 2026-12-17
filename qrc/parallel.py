"""Independent points of an experiment, computed in parallel processes."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

#: Thread counts of BLAS and OpenMP, set to one in the workers: the parallelism is over points.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def run(point, *grids, workers=None):
    """[point(*args) for args in zip(*grids)], each call in one of `workers` processes.

    The workers start fresh ("spawn") with one BLAS thread each, so that `workers`
    processes use `workers` cores (default: every core).
    """
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))  # read by the workers at start
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(point, *grids))
