#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "Barrett32.h"

#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using F = Barrett32;

py::array_t<uint32_t> matmul_uint32(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> A,
                                    py::array_t<uint32_t, py::array::c_style | py::array::forcecast> B,
                                    uint64_t prime) {
    auto a = A.unchecked<2>();
    auto b = B.unchecked<2>();

    if (a.shape(1) != b.shape(0)) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    F::set_p(prime);

    ssize_t m = a.shape(0);
    ssize_t k = a.shape(1);
    ssize_t n = b.shape(1);

    py::array_t<uint32_t> C({m, n});
    auto c = C.mutable_unchecked<2>();

    {
        py::gil_scoped_release release;

        for (ssize_t i = 0; i < m; ++i) {
            for (ssize_t j = 0; j < n; ++j) {
                F acc(0);
                for (ssize_t l = 0; l < k; ++l) {
                    uint32_t a_il = a(i, l);
                    uint32_t b_lj = b(l, j);
                    if (a_il != 0 && b_lj != 0) {
                        acc += F(a_il) * F(b_lj);
                    }
                }
                c(i, j) = static_cast<uint32_t>(acc);
            }
        }
    }

    return C;
}

PYBIND11_MODULE(matmul_barrett32, m) {
    m.def("matmul_uint32", &matmul_uint32);
}
