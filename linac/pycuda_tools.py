#   ___       ___        _     _____         _
#  | _ \_  _ / __|  _ __| |__ |_   _|__  ___| |___
#  |  _/ || | (_| || / _` / _` || |/ _ \/ _ \ (_-<
#  |_|  \_, |\___\_,_\__,_\__,_||_|\___/\___/_/__/
#       |__/

# Author: Giuseppe
# Created: 24/01/2019

import math
import re
import os

from functools import lru_cache
from types import SimpleNamespace


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #


@lru_cache(maxsize=16)
def _compile_cached(source, arch, cache_dir):
    from pycuda.compiler import compile
    return compile(source, arch=arch, cache_dir=cache_dir)


def cuda_set_vars_and_get_funcs(path_to_cuda_script=None, **kwargs):
    import pycuda.driver as cuda

    cache_dir = kwargs.pop('cache_dir', None)

    # Set compile-time variables
    with open(path_to_cuda_script, "r") as f:
        sFile = f.read()
    for var_name, value in kwargs.items():
        sFile = sFile.replace("{" + var_name + "}", str(value))

    # Compile or retrieve cached CUDA binary
    arch = "sm_%d%d" % cuda.Context.get_device().compute_capability()
    effective_cache_dir = cache_dir if cache_dir is not None else os.environ.get("PYCUDA_CACHE_DIR")
    Module = cuda.module_from_buffer(_compile_cached(sFile, arch, effective_cache_dir))

    # Expose CUDA kernels in a Python namespace
    GlobalFunctions = sFile.split("GLOBAL FUNCTIONS")[1].split(r"/*!!!  IMPLEMENTATION ")[0]
    kernels = {'Module': Module}

    last_preprocessor_condition = True
    for line in GlobalFunctions.split("\n"):
        line = line.strip()
        if not line:
            continue
        elif line.startswith("#if"):
            condition = line.replace("#if", "", 1)
            last_preprocessor_condition = eval(re.sub("([A-Z_]+)", lambda match: str(kwargs.get(match.group())), condition))
        elif line == "#else":
            last_preprocessor_condition = not last_preprocessor_condition
        elif line == "#endif":
            last_preprocessor_condition = True
        elif last_preprocessor_condition:
            FunctionName = re.search(r"\b(?:void|int)\s+(\w+)\s*\(", line).group(1)
            kernels[FunctionName] = Module.get_function(FunctionName)

    return SimpleNamespace(**kernels)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #


def number_of_foldings(x, FoldingMaxLength=1024):
    return int(math.ceil(x / float(FoldingMaxLength)))


def folded_number_of_columns(x, FoldingMaxLength=1024):
    return int(math.ceil((x / float(number_of_foldings(x, FoldingMaxLength)))))


def round_to_multiple_of(x, n=32):
    return math.ceil(x / n) * n


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
