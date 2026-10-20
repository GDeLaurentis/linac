# -*- coding: utf-8 -*-

import numpy
import pytest

from pathlib import Path

from linac.pycuda_row_reduce import cuda_row_reduce

try:
    import pycuda  # noqa
except ImportError:
    pycuda_found = False
else:
    pycuda_found = True

current_dir = Path(__file__).parent


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #


@pytest.mark.parametrize(
    "field_characteristic, matrix_size",
    [
        (0, 1024),
        (0, 2048),
        (0, 3072),
        (2 ** 31 - 1, 1024),
        (2 ** 31 - 1, 2048),
        (2 ** 31 - 1, 3072),
        (2 ** 31 + 11, 3072),
        (2 ** 61 - 1, 2048),
    ]
)
@pytest.mark.skipif(not pycuda_found, reason="pycuda not found")
def test_cuda_row_reduce(field_characteristic, matrix_size, verbose=True):
    shape = (matrix_size, matrix_size)
    if field_characteristic == 0:  # random complex matrix
        random_float_matrix1, random_float_matrix2 = numpy.random.rand(*shape), numpy.random.rand(*shape)
        random_matrix = random_float_matrix1 + 1j * random_float_matrix2
    else:
        random_matrix = numpy.random.randint(field_characteristic, size=shape)

    row_reduced_random_matrix = cuda_row_reduce(random_matrix, field_characteristic, verbose)
    if field_characteristic == 0:
        assert numpy.all(numpy.isclose(row_reduced_random_matrix - numpy.identity(matrix_size), numpy.zeros(shape)))
    else:
        assert numpy.all(row_reduced_random_matrix == numpy.identity(matrix_size, dtype=int))


def test_random_cuda_row_reduce_known_res(verbose=True):
    matrix_size = 4097
    field_characteristic = 2 ** 31 - 19
    shape = (matrix_size, matrix_size)

    numpy.random.seed(0)
    random_matrix = numpy.random.randint(field_characteristic, size=shape, dtype=numpy.uint32)[:-1, :]

    rref = cuda_row_reduce(random_matrix, field_characteristic, verbose=False)

    known_res = numpy.load(current_dir / 'test_data' / 'known_result_4096_4097_2to32m19.npy')
    assert numpy.all(known_res == rref[:, -1])


@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
def test_cuda_row_reduce_threshold(real):
    a = numpy.array([[1., 1.], [1., 1. + 1e-8]])
    if not real:
        a = a * (1 + 1j)

    tight = cuda_row_reduce(a, _real=real, threshold=1e-10)
    loose = cuda_row_reduce(a, _real=real, threshold=1e-6)

    numpy.testing.assert_allclose(tight, numpy.eye(2), atol=1e-10)
    numpy.testing.assert_allclose(loose, [[1., 1.], [0., 0.]], atol=1e-6)


@pytest.mark.parametrize(
    "fields", [(0,), (2**31 - 1,), (2**31 - 1, 0)],
    ids=["float", "ff", "both"]
)
def test_cuda_row_reduce_augmented(fields):
    seed = 0
    for p in fields:
        rng = numpy.random.default_rng(seed)
        n = 512 if p else 128  # Larger FF precursor to expose possible stale shared memory.
        a = (rng.integers(0, p, (n, n), dtype=numpy.int64) if p
             else rng.uniform(-0.5, 0.5, (n, n)))
        b = a @ numpy.ones(n, dtype=a.dtype)
        if p:
            b %= p  # int64 safely holds these row sums.
        result = cuda_row_reduce(numpy.column_stack([a, b]), field_characteristic=p)
        expected = numpy.column_stack([numpy.eye(n), numpy.ones(n)])
        if p:
            numpy.testing.assert_array_equal(result, expected)
        else:
            numpy.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(not pycuda_found, reason="pycuda not found")
@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
@pytest.mark.parametrize("shape", [(2, 3), (8193, 1), (1, 8193)])
def test_cuda_row_scaling_edges(real, shape):
    a = numpy.zeros(shape, dtype=numpy.float64 if real else numpy.complex128)
    a[0, :] = 2
    expected = numpy.zeros(shape)
    expected[0, :] = 1

    result = cuda_row_reduce(a, _real=real)
    numpy.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n", [2048, 2049, 4097])
def test_cuda_row_reduce_last_row_pivot(n):
    a = numpy.zeros((n, 1), dtype=numpy.uint32)
    a[-1, 0] = 1
    expected = numpy.zeros_like(a)
    expected[0, 0] = 1
    result = cuda_row_reduce(a, field_characteristic=2**31 - 1)
    numpy.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype, p", [
    (numpy.uint32, 2**31 - 1), (numpy.uint64, 2**61 - 1),
    (numpy.float64, 0), (numpy.complex128, 0),
])
@pytest.mark.parametrize("n", [129, 65537])
def test_cuda_rescale_nonunit_pivots(dtype, p, n):
    a = numpy.zeros((3, n), dtype=dtype)
    a[0, 1], a[0, 3:] = 3, 6
    a[1, 2], a[1, 3:] = 5, 20
    if dtype == numpy.complex128:
        a[0] *= 1 + 1j
        a[1] *= 2 - 1j
    a[2] = a[0] + a[1]
    expected = numpy.zeros_like(a)
    expected[0, 1], expected[0, 3:] = 1, 2
    expected[1, 2], expected[1, 3:] = 1, 4

    result = cuda_row_reduce(a, field_characteristic=p)
    if p:
        numpy.testing.assert_array_equal(result, expected)
    else:
        numpy.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
