"""Small helper: map a function over jobs in a spawn pool of at most 3 workers, or in-process.

SIM_TEST_WORKERS (default 3) sets the pool size; 1 (or 0) runs in this process, for a loaded machine.
"""
import multiprocessing as mp
import os


def workers(default=3):
    return max(1, min(3, int(os.environ.get("SIM_TEST_WORKERS", default))))


def pmap(fn, jobs, default=3):
    n = min(workers(default), len(jobs))
    if n <= 1:
        return [fn(j) for j in jobs]
    with mp.get_context("spawn").Pool(n) as pool:
        return pool.map(fn, jobs, chunksize=1)
