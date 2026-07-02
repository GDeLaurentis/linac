import importlib.util
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy

from .._cache import cache_path


THIS_DIR = Path(__file__).resolve().parent
CPP_MATMUL_CACHE = cache_path / "cpp_matmul"


def compile_matmul_barrett32(force=False):
    CPP_MATMUL_CACHE.mkdir(parents=True, exist_ok=True)

    cpp_file = THIS_DIR / "matmul_barrett32.cpp"
    barrett_cpp = THIS_DIR / "Barrett32.cpp"
    barrett_h = THIS_DIR / "Barrett32.h"

    barrett_obj = CPP_MATMUL_CACHE / "Barrett32.o"
    module_obj = CPP_MATMUL_CACHE / "matmul_barrett32.o"
    so_file = CPP_MATMUL_CACHE / f"matmul_barrett32{sysconfig.get_config_var('EXT_SUFFIX')}"

    if (
        force
        or not barrett_obj.exists()
        or barrett_obj.stat().st_mtime < barrett_cpp.stat().st_mtime
        or barrett_obj.stat().st_mtime < barrett_h.stat().st_mtime
    ):
        subprocess.run([
            "c++", "-O2", "-g0", "-std=c++17", "-fPIC",
            "-I", str(THIS_DIR),
            "-c", str(barrett_cpp),
            "-o", str(barrett_obj),
        ], check=True)

    pybind11_includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"],
        text=True,
    ).split()

    if (
        force
        or not module_obj.exists()
        or module_obj.stat().st_mtime < cpp_file.stat().st_mtime
        or module_obj.stat().st_mtime < barrett_h.stat().st_mtime
    ):
        subprocess.run([
            "c++", "-O3", "-g0", "-DNDEBUG", "-std=c++17", "-fPIC",
            *pybind11_includes,
            "-I", str(THIS_DIR),
            "-c", str(cpp_file),
            "-o", str(module_obj),
        ], check=True)

    if force or not so_file.exists() or so_file.stat().st_mtime < module_obj.stat().st_mtime or so_file.stat().st_mtime < barrett_obj.stat().st_mtime:
        subprocess.run([
            "c++", "-shared",
            str(module_obj),
            str(barrett_obj),
            "-o", str(so_file),
        ], check=True)

    return so_file


def load_matmul_barrett32(force=False):
    so_file = compile_matmul_barrett32(force=force)
    spec = importlib.util.spec_from_file_location("matmul_barrett32", so_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_matmul_barrett32_module = None


def matmul_barrett32(left_matrix, right_matrix, p, force_compile=False):
    global _matmul_barrett32_module

    if _matmul_barrett32_module is None or force_compile:
        _matmul_barrett32_module = load_matmul_barrett32(force=force_compile)

    left_matrix = numpy.asarray(left_matrix, dtype=numpy.uint32, order="C")
    right_matrix = numpy.asarray(right_matrix, dtype=numpy.uint32, order="C")

    return _matmul_barrett32_module.matmul_uint32(left_matrix, right_matrix, int(p))
