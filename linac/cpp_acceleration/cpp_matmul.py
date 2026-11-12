import hashlib
import importlib.util
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy

from .._cache import cache_path


THIS_DIR = Path(__file__).resolve().parent
CPP_MATMUL_CACHE = cache_path / "cpp_matmul"

_matmul_barrett32_module = None
_load_lock = threading.Lock()


def _reset_load_lock():
    global _load_lock
    _load_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_load_lock)


@contextmanager
def _build_lock(path):
    if os.name != "posix":
        # Private build directories and atomic publication still isolate builders.
        yield
        return

    import fcntl

    with path.open("a+b") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def compile_matmul_barrett32(force=False):
    barrett_cpp = THIS_DIR / "Barrett32.cpp"
    matmul_cpp = THIS_DIR / "matmul_barrett32.cpp"
    digest = hashlib.sha256(os.fsencode(sys.executable))
    for source in (barrett_cpp, matmul_cpp, THIS_DIR / "Barrett32.h"):
        digest.update(b"\0")
        digest.update(source.read_bytes())

    cache_dir = CPP_MATMUL_CACHE / digest.hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_file = cache_dir / f"matmul_barrett32{sysconfig.get_config_var('EXT_SUFFIX')}"

    with _build_lock(so_file.with_suffix(".lock")):
        if so_file.is_file() and not force:
            return so_file

        includes = subprocess.check_output(
            [sys.executable, "-m", "pybind11", "--includes"], text=True,
        )
        with tempfile.TemporaryDirectory(dir=cache_dir) as temp_dir:
            work = Path(temp_dir)
            barrett_obj = work / "Barrett32.o"
            matmul_obj = work / "matmul_barrett32.o"
            staged_so = work / so_file.name

            subprocess.run([
                "c++", "-O2", "-g0", "-std=c++17", "-fPIC", "-I", str(THIS_DIR),
                "-c", str(barrett_cpp), "-o", str(barrett_obj),
            ], check=True)
            subprocess.run([
                "c++", "-O3", "-g0", "-DNDEBUG", "-std=c++17", "-fPIC",
                *shlex.split(includes), "-I", str(THIS_DIR),
                "-c", str(matmul_cpp), "-o", str(matmul_obj),
            ], check=True)
            subprocess.run([
                "c++", "-shared", str(matmul_obj), str(barrett_obj), "-o", str(staged_so),
            ], check=True)
            staged_so.replace(so_file)
    return so_file


def load_matmul_barrett32(force=False):
    """Load once per process. Restart Python to pick up rebuilt native code."""
    global _matmul_barrett32_module

    module = _matmul_barrett32_module
    if module is not None and not force:
        return module

    with _load_lock:
        if _matmul_barrett32_module is None or force:
            so_file = compile_matmul_barrett32(force=force)
            spec = importlib.util.spec_from_file_location("matmul_barrett32", so_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not callable(getattr(module, "matmul_uint32", None)):
                raise ImportError(f"{so_file} did not export matmul_uint32")
            _matmul_barrett32_module = module
        return _matmul_barrett32_module


def matmul_barrett32(left_matrix, right_matrix, p, force_compile=False):
    module = load_matmul_barrett32(force=force_compile)
    left_matrix = numpy.asarray(left_matrix, dtype=numpy.uint32, order="C")
    right_matrix = numpy.asarray(right_matrix, dtype=numpy.uint32, order="C")
    return module.matmul_uint32(left_matrix, right_matrix, int(p))
