import subprocess
import sys
import sysconfig
import syngular
import re

from pathlib import Path
from pycoretools import TemporarySetting, mapThreads, default_cores
from syngular.monomial import non_unicode_powers
from .._cache import cache_path


THIS_DIR = Path(__file__).resolve().parent
CPP_COO_CACHE = cache_path / "cpp_coo"


MODULE_TEMPLATE = """
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "Barrett32.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace py = pybind11;
using F = Barrett32;

{chunk_declarations}

std::vector<std::tuple<int, int, uint32_t>> eval(const std::vector<uint64_t>& x, uint64_t prime) {{
    F::set_p(prime);

    std::vector<std::tuple<int, int, uint32_t>> out;
    out.reserve({n_entries});

    {chunk_calls}

    return out;
}}

PYBIND11_MODULE({module_name}, m) {{
    m.def("eval", &eval);
}}
"""


CHUNK_TEMPLATE = """
#include "Barrett32.h"

#include <cstdint>
#include <tuple>
#include <vector>

using F = Barrett32;

void eval_chunk_{chunk_id}(std::vector<std::tuple<int, int, uint32_t>>& out, const std::vector<uint64_t>& x) {{
    {var_decl}

    auto add = [&](int row, int col, const F& value) {{
        if (value != F(0)) {{
            out.emplace_back(row, col, static_cast<uint32_t>(value));
        }}
    }};

    {rows_to_compile}
}}
"""


def write_text_if_changed(path, text):
    path = Path(path)
    if path.exists() and path.read_text() == text:
        return False
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text)
    tmp_path.replace(path)
    return True


def needs_rebuild(output, *inputs):
    output = Path(output)
    if not output.exists():
        return True
    output_mtime = output.stat().st_mtime
    return any(Path(input_path).stat().st_mtime > output_mtime for input_path in inputs)


def compile_chunk_cpp(args):
    chunk_cpp, chunk_obj, barrett_dir = args
    subprocess.run([
        "c++", "-O0", "-g0", "-std=c++17", "-fPIC",
        "-I", str(barrett_dir),
        "-c", str(chunk_cpp),
        "-o", str(chunk_obj),
    ], check=True)


def replace_cxx_powers(expr):
    pos = 0
    while True:
        match = re.search(r"\^(\d+)", expr[pos:])
        if match is None:
            return expr

        caret = pos + match.start()
        exponent = match.group(1)
        exponent_end = pos + match.end()

        base_end = caret

        if expr[base_end - 1] == ")":
            depth = 0
            base_start = base_end - 1
            while base_start >= 0:
                if expr[base_start] == ")":
                    depth += 1
                elif expr[base_start] == "(":
                    depth -= 1
                    if depth == 0:
                        break
                base_start -= 1

            if base_start < 0:
                raise ValueError(f"Could not parse power base in {expr}")

        else:
            base_start = base_end
            while base_start > 0 and (expr[base_start - 1].isalnum() or expr[base_start - 1] == "_"):
                base_start -= 1

        base = expr[base_start:base_end]
        replacement = f"pow({base}, {exponent})"

        expr = expr[:base_start] + replacement + expr[exponent_end:]
        pos = base_start + len(replacement)


def analytic_coo_to_compile_chunks(analytic_coo, module_name, variables=None, max_adds_per_file=50_000, max_chars_per_file=None):
    if variables is None:
        variables = sorted(list(set().union(*[e.variables for e in analytic_coo.values()])), key=lambda x: (len(x), x))
    var_decl = "\n    ".join([f"F {var}(x[{i}]);" for i, var in enumerate(variables)])

    rows = []
    for (row, col), val in analytic_coo.items():
        with TemporarySetting(syngular, "FORCECDOTS", True):
            with TemporarySetting(syngular, "CDOTCHAR", "*"):
                val = non_unicode_powers(str(val)).replace("**", "^")
                val = re.sub(r"(?<!\^)(?<!\^\d)(?<![A-Za-z_])(?<![A-Za-z_]\d)(?<![A-Za-z_]\d\d)(\d+)", r"F(\1)", val)
                val = replace_cxx_powers(val)
                rows.append(f"add({row}, {col}, {val});")

    chunks = []
    current_chunk = []
    current_chars = 0

    for row in rows:
        row_chars = len(row) + 5  # approximate indentation/newline cost

        chunk_is_full_by_lines = len(current_chunk) >= max_adds_per_file
        chunk_is_full_by_chars = max_chars_per_file is not None and current_chunk and current_chars + row_chars > max_chars_per_file

        if chunk_is_full_by_lines or chunk_is_full_by_chars:
            chunks.append(current_chunk)
            current_chunk = []
            current_chars = 0

        current_chunk.append(row)
        current_chars += row_chars

    if current_chunk:
        chunks.append(current_chunk)

    chunk_sources = []
    for chunk_id, chunk_rows in enumerate(chunks):
        chunk_sources.append(CHUNK_TEMPLATE.format(
            chunk_id=chunk_id,
            var_decl=var_decl,
            rows_to_compile="\n    ".join(chunk_rows),
        ))

    n_chunks = len(chunks)

    chunk_declarations = "\n".join([
        f"void eval_chunk_{chunk_id}(std::vector<std::tuple<int, int, uint32_t>>& out, const std::vector<uint64_t>& x);"
        for chunk_id in range(n_chunks)
    ])
    chunk_calls = "\n    ".join([f"eval_chunk_{chunk_id}(out, x);" for chunk_id in range(n_chunks)])

    module_source = MODULE_TEMPLATE.format(
        module_name=module_name,
        n_entries=len(analytic_coo),
        chunk_declarations=chunk_declarations,
        chunk_calls=chunk_calls,
    )

    return module_source, chunk_sources, variables


def write_and_compile_analytic_coo(analytic_coo, build_dir, module_name, variables=None, max_adds_per_file=50_000,
                                   max_chars_per_file=None, compile_cores=default_cores(), verbose=False, ):
    module_source, chunk_sources, variables = analytic_coo_to_compile_chunks(
        analytic_coo, module_name=module_name, variables=variables,
        max_adds_per_file=max_adds_per_file, max_chars_per_file=max_chars_per_file,
    )

    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    so_file = build_dir / f"{module_name}{sysconfig.get_config_var('EXT_SUFFIX')}"
    module_cpp = build_dir / f"{module_name}.cpp"
    module_obj = build_dir / f"{module_name}.o"

    module_changed = write_text_if_changed(module_cpp, module_source)

    chunk_cpp_files = []
    chunk_obj_files = []
    chunk_changed_flags = []
    for chunk_id, chunk_source in enumerate(chunk_sources):
        chunk_cpp = build_dir / f"{module_name}_chunk_{chunk_id}.cpp"
        chunk_obj = build_dir / f"{module_name}_chunk_{chunk_id}.o"
        chunk_changed = write_text_if_changed(chunk_cpp, chunk_source)
        chunk_cpp_files.append(chunk_cpp)
        chunk_obj_files.append(chunk_obj)
        chunk_changed_flags.append(chunk_changed)

    barrett_dir = THIS_DIR
    barrett_cpp = barrett_dir / "Barrett32.cpp"
    barrett_h = barrett_dir / "Barrett32.h"

    CPP_COO_CACHE.mkdir(parents=True, exist_ok=True)
    barrett_obj = CPP_COO_CACHE / "Barrett32.o"

    if (not barrett_obj.exists() or
            barrett_obj.stat().st_mtime < barrett_cpp.stat().st_mtime or
            barrett_obj.stat().st_mtime < barrett_h.stat().st_mtime):
        subprocess.run([
            "c++", "-O2", "-g0", "-std=c++17", "-fPIC",
            "-I", str(barrett_dir),
            "-c", str(barrett_cpp),
            "-o", str(barrett_obj),
        ], check=True)

    if module_changed or needs_rebuild(module_obj, module_cpp):
        pybind11_includes = subprocess.check_output(
            [sys.executable, "-m", "pybind11", "--includes"],
            text=True,
        ).split()

        subprocess.run([
            "c++", "-O0", "-g0", "-std=c++17", "-fPIC",
            *pybind11_includes,
            "-I", str(barrett_dir),
            "-c", str(module_cpp),
            "-o", str(module_obj),
        ], check=True)

    chunk_compile_tasks = [
        (chunk_cpp, chunk_obj, barrett_dir)
        for chunk_cpp, chunk_obj, chunk_changed in zip(chunk_cpp_files, chunk_obj_files, chunk_changed_flags)
        if chunk_changed or needs_rebuild(chunk_obj, chunk_cpp)
    ]

    if chunk_compile_tasks:
        mapThreads(compile_chunk_cpp, chunk_compile_tasks, Cores=compile_cores, verbose=verbose)

    if needs_rebuild(so_file, module_obj, *chunk_obj_files, barrett_obj):
        subprocess.run([
            "c++", "-shared",
            str(module_obj),
            *map(str, chunk_obj_files),
            str(barrett_obj),
            "-o", str(so_file),
        ], check=True)

    return so_file, variables
