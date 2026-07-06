import ast
import functools
import gc
import importlib.util
import os
import pickle
import subprocess
import sys
import sysconfig
import time

from dataclasses import dataclass
from pathlib import Path

from pycoretools import mapThreads, default_cores
from syngular.monomial import non_unicode_powers

from .._cache import cache_path


THIS_DIR = Path(__file__).resolve().parent
VM_CACHE = cache_path / "cpp_expression_vm"

VM_MODULE_NAME = "barrett32_expression_vm"

PUSH_CONST = 0
PUSH_VAR = 1
NEG = 2
ADD = 3
SUB = 4
MUL = 5
DIV = 6
POW = 7
INV = 8


@dataclass
class ExpressionVMData:
    variables: list
    programs: list
    program_constants: list
    coo_entries: list


@dataclass
class ShardedExpressionVMData:
    variables: list
    shards: list
    mode: str
    cores: int


@dataclass
class DiskCachedShardedExpressionVMData:
    variables: list
    shard_paths: list
    mode: str


VM_SOURCE = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "Barrett32.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
using F = Barrett32;

enum Op {
    PUSH_CONST = 0,
    PUSH_VAR = 1,
    NEG = 2,
    ADD = 3,
    SUB = 4,
    MUL = 5,
    DIV = 6,
    POW = 7,
    INV = 8
};

class ExpressionVM {
public:
    std::vector<std::vector<std::pair<int, int64_t>>> programs;
    std::vector<std::vector<std::string>> program_constants;
    std::vector<std::tuple<int, int, int>> coo_entries;

    ExpressionVM(
        std::vector<std::vector<std::pair<int, int64_t>>> programs_,
        std::vector<std::vector<std::string>> program_constants_,
        std::vector<std::tuple<int, int, int>> coo_entries_
    ) : programs(std::move(programs_)),
        program_constants(std::move(program_constants_)),
        coo_entries(std::move(coo_entries_)) {}

    uint64_t decimal_string_mod_prime(const std::string& value_string, uint64_t prime) const {
        uint64_t value = 0;

        for (char character : value_string) {
            if (character < '0' || character > '9') {
                throw std::runtime_error("constant contains a non-decimal character");
            }

            value = (10 * value + static_cast<uint64_t>(character - '0')) % prime;
        }

        return value;
    }

    void fill_constant_values_for_prime(
        const std::vector<std::string>& constants,
        uint64_t prime,
        std::vector<F>& constant_values
    ) const {
        constant_values.clear();
        constant_values.reserve(constants.size());

        for (const std::string& constant : constants) {
            constant_values.emplace_back(decimal_string_mod_prime(constant, prime));
        }
    }

    F eval_program_internal(
        const std::vector<std::pair<int, int64_t>>& program,
        const std::vector<F>& constant_values,
        const std::vector<uint64_t>& x,
        std::vector<F>& stack
    ) const {
        stack.clear();

        for (const auto& instruction : program) {
            int op = instruction.first;
            int64_t arg = instruction.second;

            if (op == PUSH_CONST) {
                stack.push_back(constant_values.at(static_cast<uint64_t>(arg)));
            } else if (op == PUSH_VAR) {
                stack.emplace_back(x.at(static_cast<uint64_t>(arg)));
            } else if (op == NEG) {
                if (stack.empty()) {
                    throw std::runtime_error("NEG on empty stack");
                }

                stack.back() = -stack.back();
            } else if (op == INV) {
                if (stack.empty()) {
                    throw std::runtime_error("INV on empty stack");
                }

                stack.back() = F(1) / stack.back();
            } else if (op == POW) {
                if (stack.empty()) {
                    throw std::runtime_error("POW on empty stack");
                }

                stack.back() = pow(stack.back(), static_cast<int>(arg));
            } else {
                if (stack.size() < 2) {
                    throw std::runtime_error("binary operation on stack with fewer than two values");
                }

                F b = stack.back();
                stack.pop_back();

                F a = stack.back();
                stack.pop_back();

                if (op == ADD) {
                    stack.push_back(a + b);
                } else if (op == SUB) {
                    stack.push_back(a - b);
                } else if (op == MUL) {
                    stack.push_back(a * b);
                } else if (op == DIV) {
                    stack.push_back(a / b);
                } else {
                    throw std::runtime_error("unknown opcode");
                }
            }
        }

        if (stack.size() != 1) {
            throw std::runtime_error("program did not leave exactly one value on the stack");
        }

        return stack.back();
    }

    uint32_t eval_program(int program_id, const std::vector<uint64_t>& x, uint64_t prime) const {
        F::set_p(prime);

        const auto& program = programs.at(static_cast<uint64_t>(program_id));
        const auto& constants = program_constants.at(static_cast<uint64_t>(program_id));

        std::vector<F> constant_values;
        std::vector<F> stack;

        fill_constant_values_for_prime(constants, prime, constant_values);
        F value = eval_program_internal(program, constant_values, x, stack);

        return static_cast<uint32_t>(value);
    }

    std::vector<uint32_t> eval_programs(const std::vector<uint64_t>& x, uint64_t prime) const {
        F::set_p(prime);

        std::vector<uint32_t> out;
        out.reserve(programs.size());

        std::vector<F> constant_values;
        std::vector<F> stack;

        for (uint64_t program_id = 0; program_id < programs.size(); ++program_id) {
            fill_constant_values_for_prime(program_constants.at(program_id), prime, constant_values);
            F value = eval_program_internal(programs.at(program_id), constant_values, x, stack);
            out.push_back(static_cast<uint32_t>(value));
        }

        return out;
    }

    std::vector<std::tuple<int, int, uint32_t>> eval_coo(const std::vector<uint64_t>& x, uint64_t prime) const {
        F::set_p(prime);

        std::vector<std::tuple<int, int, uint32_t>> out;
        out.reserve(coo_entries.size());

        std::vector<F> constant_values;
        std::vector<F> stack;

        for (const auto& entry : coo_entries) {
            int row = std::get<0>(entry);
            int col = std::get<1>(entry);
            int program_id = std::get<2>(entry);

            const auto& program = programs.at(static_cast<uint64_t>(program_id));
            const auto& constants = program_constants.at(static_cast<uint64_t>(program_id));

            fill_constant_values_for_prime(constants, prime, constant_values);
            F value = eval_program_internal(program, constant_values, x, stack);

            if (value != F(0)) {
                out.emplace_back(row, col, static_cast<uint32_t>(value));
            }
        }

        return out;
    }
};

PYBIND11_MODULE(__MODULE_NAME__, m) {
    py::class_<ExpressionVM>(m, "ExpressionVM")
        .def(py::init<
            std::vector<std::vector<std::pair<int, int64_t>>>,
            std::vector<std::vector<std::string>>,
            std::vector<std::tuple<int, int, int>>
        >())
        .def("eval_program", &ExpressionVM::eval_program)
        .def("eval_programs", &ExpressionVM::eval_programs)
        .def("eval_coo", &ExpressionVM::eval_coo);
}
""".replace("__MODULE_NAME__", VM_MODULE_NAME)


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


@functools.cache
def _load_expression_vm_module_cached():
    VM_CACHE.mkdir(parents=True, exist_ok=True)

    vm_cpp = VM_CACHE / f"{VM_MODULE_NAME}.cpp"
    vm_obj = VM_CACHE / f"{VM_MODULE_NAME}.o"
    so_file = VM_CACHE / f"{VM_MODULE_NAME}{sysconfig.get_config_var('EXT_SUFFIX')}"

    barrett_dir = THIS_DIR
    barrett_cpp = barrett_dir / "Barrett32.cpp"
    barrett_h = barrett_dir / "Barrett32.h"
    barrett_obj = VM_CACHE / "Barrett32.o"

    vm_changed = write_text_if_changed(vm_cpp, VM_SOURCE)

    if (
        not barrett_obj.exists()
        or barrett_obj.stat().st_mtime < barrett_cpp.stat().st_mtime
        or barrett_obj.stat().st_mtime < barrett_h.stat().st_mtime
    ):
        subprocess.run([
            "c++", "-O2", "-g0", "-std=c++17", "-fPIC",
            "-I", str(barrett_dir),
            "-c", str(barrett_cpp),
            "-o", str(barrett_obj),
        ], check=True)

    if vm_changed or needs_rebuild(vm_obj, vm_cpp):
        pybind11_includes = subprocess.check_output(
            [sys.executable, "-m", "pybind11", "--includes"],
            text=True,
        ).split()

        subprocess.run([
            "c++", "-O2", "-g0", "-std=c++17", "-fPIC",
            *pybind11_includes,
            "-I", str(barrett_dir),
            "-c", str(vm_cpp),
            "-o", str(vm_obj),
        ], check=True)

    if needs_rebuild(so_file, vm_obj, barrett_obj):
        subprocess.run([
            "c++", "-shared",
            str(vm_obj),
            str(barrett_obj),
            "-o", str(so_file),
        ], check=True)

    spec = importlib.util.spec_from_file_location(VM_MODULE_NAME, so_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_expression_vm_module(verbose=False):
    if verbose:
        start = time.perf_counter()
        print("[load_expression_vm_module] loading generic C++ VM module", flush=True)

    module = _load_expression_vm_module_cached()

    if verbose:
        print(f"[load_expression_vm_module] done in {time.perf_counter() - start:.3f} s", flush=True)

    return module


class ExpressionBytecodeCompiler:
    def __init__(self, variables):
        self.variables = list(variables)

        if len(set(self.variables)) != len(self.variables):
            raise ValueError(f"repeated variables in {self.variables}")

        self.variable_to_index = {var: index for index, var in enumerate(self.variables)}
        self.instructions = []
        self.constants = []
        self.constant_to_index = {}

    def add_expression(self, expr_string):
        if len(self.instructions) != 0:
            raise RuntimeError("ExpressionBytecodeCompiler compiles one expression per instance in the sharded VM layout.")

        self._emit_expression(expr_string)
        return 0

    def build_data(self, coo_entries=None):
        return ExpressionVMData(
            variables=self.variables,
            programs=[self.instructions],
            program_constants=[self.constants],
            coo_entries=[] if coo_entries is None else coo_entries,
        )

    def _add_constant(self, value):
        value = int(value)

        if value < 0:
            raise ValueError("negative constants should be represented using NEG")

        if value not in self.constant_to_index:
            self.constant_to_index[value] = len(self.constants)
            self.constants.append(str(value))

        return self.constant_to_index[value]

    def _emit_expression(self, expr_string):
        expr_string = non_unicode_powers(str(expr_string)).replace("^", "**")
        tree = ast.parse(expr_string, mode="eval")
        self._emit(tree)

    def _emit_integer_node(self, node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return int(node.value)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._emit_integer_node(node.operand)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._emit_integer_node(node.operand)

        raise ValueError(f"expected integer exponent, got {ast.dump(node)}")

    def _emit(self, node):
        if isinstance(node, ast.Expression):
            self._emit(node.body)
            return

        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise TypeError(f"only integer constants are supported, got {node.value!r}")

            self.instructions.append((PUSH_CONST, self._add_constant(node.value)))
            return

        if isinstance(node, ast.Name):
            if node.id not in self.variable_to_index:
                raise KeyError(f"unknown variable {node.id!r}. Known variables are {self.variables}")

            self.instructions.append((PUSH_VAR, self.variable_to_index[node.id]))
            return

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            self._emit(node.operand)
            self.instructions.append((NEG, 0))
            return

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            self._emit(node.operand)
            return

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exponent = self._emit_integer_node(node.right)

                if exponent == 0:
                    self.instructions.append((PUSH_CONST, self._add_constant(1)))
                    return

                self._emit(node.left)

                if abs(exponent) != 1:
                    self.instructions.append((POW, abs(exponent)))

                if exponent < 0:
                    self.instructions.append((INV, 0))

                return

            self._emit(node.left)
            self._emit(node.right)

            if isinstance(node.op, ast.Add):
                self.instructions.append((ADD, 0))
            elif isinstance(node.op, ast.Sub):
                self.instructions.append((SUB, 0))
            elif isinstance(node.op, ast.Mult):
                self.instructions.append((MUL, 0))
            elif isinstance(node.op, ast.Div):
                self.instructions.append((DIV, 0))
            else:
                raise TypeError(f"unsupported binary operator: {ast.dump(node.op)}")

            return

        raise TypeError(f"unsupported expression node: {ast.dump(node)}")


def _split_into_shards(items, shard_size):
    return [
        items[index:index + shard_size]
        for index in range(0, len(items), shard_size)
    ]


def _empty_data(variables, coo_entries=None):
    return ExpressionVMData(
        variables=list(variables),
        programs=[],
        program_constants=[],
        coo_entries=[] if coo_entries is None else coo_entries,
    )


def _compile_one_expression(args):
    index, expr_string, variables = args

    compiler = ExpressionBytecodeCompiler(variables)
    compiler.add_expression(expr_string)

    return index, compiler.instructions, compiler.constants


def _compile_one_coo_expression(args):
    index, row, col, expr_string, variables = args

    compiler = ExpressionBytecodeCompiler(variables)
    compiler.add_expression(expr_string)

    return index, int(row), int(col), compiler.instructions, compiler.constants


def _compile_expression_shard(expr_strings, variables, cores=None, verbose=False):
    if cores is None:
        cores = default_cores()

    expr_strings = list(expr_strings)

    if len(expr_strings) == 0:
        return _empty_data(variables)

    tasks = [
        (index, expr_string, variables)
        for index, expr_string in enumerate(expr_strings)
    ]

    results = mapThreads(_compile_one_expression, tasks, Cores=cores, verbose=verbose)
    results = sorted(results, key=lambda item: item[0])

    return ExpressionVMData(
        variables=list(variables),
        programs=[instructions for index, instructions, constants in results],
        program_constants=[constants for index, instructions, constants in results],
        coo_entries=[],
    )


def _compile_coo_shard(items, variables, cores=None, verbose=False):
    if cores is None:
        cores = default_cores()

    items = list(items)

    if len(items) == 0:
        return _empty_data(variables, coo_entries=[])

    tasks = [
        (index, row, col, expr_string, variables)
        for index, ((row, col), expr_string) in enumerate(items)
    ]

    results = mapThreads(_compile_one_coo_expression, tasks, Cores=cores, verbose=verbose)
    results = sorted(results, key=lambda item: item[0])

    return ExpressionVMData(
        variables=list(variables),
        programs=[instructions for index, row, col, instructions, constants in results],
        program_constants=[constants for index, row, col, instructions, constants in results],
        coo_entries=[
            (int(row), int(col), int(program_id))
            for program_id, (index, row, col, instructions, constants) in enumerate(results)
        ],
    )


def _compile_coo_shard_to_disk(args):
    shard_index, shard, variables, cache_dir, cache_key = args

    shard_dir = Path(cache_dir) / str(cache_key)
    shard_dir.mkdir(parents=True, exist_ok=True)

    shard_path = shard_dir / f"shard_{shard_index:05d}.pkl"

    if shard_path.exists():
        return shard_index, str(shard_path)

    shard_data = _compile_coo_shard(shard, variables, cores=1, verbose=False)

    tmp_path = shard_path.with_name(f"{shard_path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "wb") as file:
        pickle.dump(shard_data, file, protocol=pickle.HIGHEST_PROTOCOL)

    tmp_path.replace(shard_path)

    return shard_index, str(shard_path)


def compile_expression(expr_string, variables):
    compiler = ExpressionBytecodeCompiler(variables)
    compiler.add_expression(expr_string)
    return compiler.build_data()


def compile_expressions(expr_strings, variables, cores=None, verbose=False, shard_size=100):
    if cores is None:
        cores = default_cores()

    expr_strings = list(expr_strings)

    if len(expr_strings) == 0:
        return _empty_data(variables)

    shards = _split_into_shards(expr_strings, shard_size)

    if verbose:
        print(
            f"[compile_expressions] prepared {len(expr_strings)} expressions "
            f"as {len(shards)} shards of size <= {shard_size}",
            flush=True,
        )

    return ShardedExpressionVMData(
        variables=list(variables),
        shards=shards,
        mode="expressions",
        cores=cores,
    )


def compile_analytic_coo(analytic_coo, variables, cores=None, verbose=False, shard_size=100, cache_dir=None, cache_key="analytic_coo"):
    if cores is None:
        cores = default_cores()

    items = list(analytic_coo.items())

    if len(items) == 0:
        return _empty_data(variables, coo_entries=[])

    shards = _split_into_shards(items, shard_size)

    if cache_dir is None:
        if verbose:
            print(
                f"[compile_analytic_coo] prepared {len(items)} COO expressions "
                f"as {len(shards)} shards of size <= {shard_size}",
                flush=True,
            )

        return ShardedExpressionVMData(
            variables=list(variables),
            shards=shards,
            mode="coo",
            cores=cores,
        )

    if verbose:
        start_time = time.perf_counter()
        print(
            f"[compile_analytic_coo] compiling/loading {len(items)} COO expressions "
            f"as {len(shards)} cached shards of size <= {shard_size} on {cores} cores",
            flush=True,
        )

    tasks = [
        (shard_index, shard, variables, cache_dir, cache_key)
        for shard_index, shard in enumerate(shards)
    ]

    shard_results = mapThreads(_compile_coo_shard_to_disk, tasks, Cores=cores, verbose=verbose)
    shard_results = sorted(shard_results, key=lambda item: item[0])

    data = DiskCachedShardedExpressionVMData(
        variables=list(variables),
        shard_paths=[path for shard_index, path in shard_results],
        mode="coo",
    )

    if verbose:
        print(f"[compile_analytic_coo] done in {time.perf_counter() - start_time:.3f} s: {len(data.shard_paths)} cached shards", flush=True)

    return data


class ExpressionVirtualMachine:
    def __init__(self, data, verbose=False):
        self._variables = list(data.variables)
        self.cpp_vms = []
        self.program_counts = []
        self.mode = getattr(data, "mode", "compiled")

        module = load_expression_vm_module(verbose=verbose)

        if isinstance(data, DiskCachedShardedExpressionVMData):
            self._construct_from_disk_cached_sharded_data(data, module, verbose=verbose)
        elif isinstance(data, ShardedExpressionVMData):
            self._construct_from_sharded_data(data, module, verbose=verbose)
        else:
            self._construct_from_compiled_data(data, module, verbose=verbose)

    def _construct_cpp_vm(self, data, module):
        return module.ExpressionVM(
            data.programs,
            data.program_constants,
            data.coo_entries,
        )

    def _construct_from_compiled_data(self, data, module, verbose=False):
        if verbose:
            start_time = time.perf_counter()
            total_instructions = sum(len(program) for program in data.programs)
            total_constants = sum(len(constants) for constants in data.program_constants)
            print(
                f"[ExpressionVirtualMachine] constructing one C++ VM: "
                f"{len(data.programs)} programs, {total_instructions} instructions, "
                f"{total_constants} local constants, {len(data.coo_entries)} COO entries",
                flush=True,
            )

        self.cpp_vms.append(self._construct_cpp_vm(data, module))
        self.program_counts.append(len(data.programs))

        if verbose:
            print(f"[ExpressionVirtualMachine] done in {time.perf_counter() - start_time:.3f} s", flush=True)

    def _construct_from_sharded_data(self, data, module, verbose=False):
        if verbose:
            start_time = time.perf_counter()
            print(
                f"[ExpressionVirtualMachine] constructing {len(data.shards)} C++ VM shards "
                f"with {data.cores} compile cores per shard",
                flush=True,
            )

        for shard_index, shard in enumerate(data.shards):
            if verbose:
                shard_start_time = time.perf_counter()
                print(f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shards)}: compiling bytecode", flush=True)

            if data.mode == "expressions":
                shard_data = _compile_expression_shard(shard, data.variables, cores=data.cores, verbose=verbose)
            elif data.mode == "coo":
                shard_data = _compile_coo_shard(shard, data.variables, cores=data.cores, verbose=verbose)
            else:
                raise ValueError(f"unknown sharded VM mode {data.mode!r}")

            if verbose:
                total_instructions = sum(len(program) for program in shard_data.programs)
                total_constants = sum(len(constants) for constants in shard_data.program_constants)
                print(
                    f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shards)}: "
                    f"constructing C++ VM with {len(shard_data.programs)} programs, "
                    f"{total_instructions} instructions, {total_constants} local constants",
                    flush=True,
                )

            self.cpp_vms.append(self._construct_cpp_vm(shard_data, module))
            self.program_counts.append(len(shard_data.programs))

            del shard_data
            gc.collect()

            if verbose:
                print(
                    f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shards)} done "
                    f"in {time.perf_counter() - shard_start_time:.3f} s",
                    flush=True,
                )

        if verbose:
            print(f"[ExpressionVirtualMachine] all shards done in {time.perf_counter() - start_time:.3f} s", flush=True)

    def _construct_from_disk_cached_sharded_data(self, data, module, verbose=False):
        if verbose:
            start_time = time.perf_counter()
            print(
                f"[ExpressionVirtualMachine] constructing {len(data.shard_paths)} C++ VM shards from cached bytecode",
                flush=True,
            )

        for shard_index, shard_path in enumerate(data.shard_paths):
            if verbose:
                shard_start_time = time.perf_counter()
                print(f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shard_paths)}: loading bytecode", flush=True)

            with open(shard_path, "rb") as file:
                shard_data = pickle.load(file)

            if verbose:
                total_instructions = sum(len(program) for program in shard_data.programs)
                total_constants = sum(len(constants) for constants in shard_data.program_constants)
                print(
                    f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shard_paths)}: "
                    f"constructing C++ VM with {len(shard_data.programs)} programs, "
                    f"{total_instructions} instructions, {total_constants} local constants",
                    flush=True,
                )

            self.cpp_vms.append(self._construct_cpp_vm(shard_data, module))
            self.program_counts.append(len(shard_data.programs))

            del shard_data
            gc.collect()

            if verbose:
                print(
                    f"[ExpressionVirtualMachine] shard {shard_index + 1}/{len(data.shard_paths)} done "
                    f"in {time.perf_counter() - shard_start_time:.3f} s",
                    flush=True,
                )

        if verbose:
            print(f"[ExpressionVirtualMachine] all cached shards done in {time.perf_counter() - start_time:.3f} s", flush=True)

    @classmethod
    def from_expression(cls, expr_string, variables, verbose=False):
        data = compile_expression(expr_string, variables)
        return cls(data, verbose=verbose)

    @classmethod
    def from_expressions(cls, expr_strings, variables, cores=None, verbose=False, shard_size=100):
        data = compile_expressions(expr_strings, variables, cores=cores, verbose=verbose, shard_size=shard_size)
        return cls(data, verbose=verbose)

    @classmethod
    def from_analytic_coo(cls, analytic_coo, variables, cores=None, verbose=False, shard_size=100, cache_dir=None, cache_key="analytic_coo"):
        data = compile_analytic_coo(analytic_coo, variables, cores=cores, verbose=verbose, shard_size=shard_size, cache_dir=cache_dir, cache_key=cache_key)
        return cls(data, verbose=verbose)

    @property
    def variables(self):
        return self._variables

    def variable_vector(self, variable_values):
        return [int(variable_values[var]) for var in self.variables]

    def _locate_program(self, program_id):
        remaining = int(program_id)

        for vm_index, count in enumerate(self.program_counts):
            if remaining < count:
                return vm_index, remaining

            remaining -= count

        raise IndexError(f"program_id {program_id} out of range")

    def evaluate_expression(self, variable_values, prime, program_id=0):
        x = self.variable_vector(variable_values)
        vm_index, local_program_id = self._locate_program(program_id)
        return int(self.cpp_vms[vm_index].eval_program(int(local_program_id), x, int(prime)))

    def evaluate_expressions(self, variable_values, prime):
        x = self.variable_vector(variable_values)

        out = []
        for cpp_vm in self.cpp_vms:
            out.extend(int(value) for value in cpp_vm.eval_programs(x, int(prime)))

        return out

    def evaluate_coo(self, variable_values, prime):
        x = self.variable_vector(variable_values)

        out = {}
        for cpp_vm in self.cpp_vms:
            out.update({(row, col): int(value) for row, col, value in cpp_vm.eval_coo(x, int(prime))})

        return out


def evaluate_expression_once(expr_string, variable_values, prime, variables=None):
    if variables is None:
        variables = list(variable_values)

    vm = ExpressionVirtualMachine.from_expression(expr_string, variables)
    return vm.evaluate_expression(variable_values, prime)
