"""Small end-to-end regression tests, usable alongside the existing tests."""
import numpy
import pytest

from linac.pycuda_row_reduce import cuda_row_reduce


@pytest.mark.parametrize("dtype, p", [
    (numpy.uint32, 2**31 - 1), (numpy.uint64, 2**61 - 1),
    (numpy.float64, 0), (numpy.complex128, 0),
])
@pytest.mark.parametrize("n", [3, 2049, 4097, 262145])
def test_cuda_pivot_edges(dtype, p, n):
    a = numpy.zeros((n, 4), dtype=dtype)
    a[-2, 0] = a[-1, 2] = 1
    expected = numpy.zeros_like(a)
    expected[0, 0] = expected[1, 2] = 1
    result = cuda_row_reduce(a, field_characteristic=p)
    numpy.testing.assert_array_equal(result, expected)


def test_cuda_pivot_late_empty_blocks():
    a = numpy.zeros((2049, 1027), dtype=numpy.uint32)
    a[:1026, :1026] = numpy.eye(1026, dtype=numpy.uint32)
    a[-1, -1] = 1
    expected = numpy.zeros_like(a)
    expected[:1027] = numpy.eye(1027, dtype=numpy.uint32)
    numpy.testing.assert_array_equal(cuda_row_reduce(a, 2**31 - 1), expected)


def test_cuda_pivot_more_than_2048_blocks():
    a = numpy.zeros((4194305, 1), dtype=numpy.uint32)
    a[-1, 0] = 1
    expected = numpy.zeros_like(a)
    expected[0, 0] = 1
    numpy.testing.assert_array_equal(cuda_row_reduce(a, 2**31 - 1), expected)


def test_cuda_pivot_empty_blocks_with_free_column():
    n, rank = 4097, 2732
    a = numpy.zeros((n, rank + 2), dtype=numpy.uint32)
    a[:rank, :rank] = numpy.eye(rank, dtype=numpy.uint32)
    a[:rank, -1] = numpy.arange(1, rank + 1, dtype=numpy.uint32)
    # Already in RREF: the trailing non-pivot columns must remain unchanged.
    numpy.testing.assert_array_equal(cuda_row_reduce(a, 2**31 - 1), a)
