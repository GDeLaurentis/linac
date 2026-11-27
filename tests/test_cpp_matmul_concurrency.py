import multiprocessing
import shutil
import tempfile
import threading
from importlib.util import find_spec
from pathlib import Path

import pytest

from pycoretools import mapThreads


def _run_worker(cache, start, _):
    from linac.cpp_acceleration import cpp_matmul
    cpp_matmul.CPP_MATMUL_CACHE = cache

    start.wait(timeout=120)
    ready = threading.Barrier(4)

    def multiply(i):
        ready.wait(timeout=60)
        return int(cpp_matmul.matmul_barrett32([[i]], [[3]], 2147483629)[0][0])

    assert mapThreads(multiply, range(4), Cores=4, ParallelisationType="Thread", verbose=False) == [0, 3, 6, 9]
    return cpp_matmul._matmul_barrett32_module.__file__


@pytest.mark.skipif(not find_spec("pybind11") or not shutil.which("c++"), reason="requires pybind11 and c++")
def test_concurrent_first_matmul():
    ctx = multiprocessing.get_context("spawn")

    with tempfile.TemporaryDirectory() as cache_dir, ctx.Manager() as manager:
        cache = Path(cache_dir)
        modules = mapThreads(_run_worker, cache, manager.Barrier(2), range(2), Cores=2, mp_start_method="spawn", verbose=False)

        assert len(set(modules)) == 1
        assert cache in Path(modules[0]).parents
