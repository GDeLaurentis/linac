import numpy

from linac import cuda_load_matrix, cuda_row_reduce


def cached_binaries(path):
    return set(path.glob("*.cubin"))


def test_cuda_row_reduce_compilation_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYCUDA_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PYCUDA_DISABLE_CACHE", raising=False)

    a = numpy.column_stack([numpy.eye(3, dtype=numpy.uint32), [1, 2, 3]])
    assert not cached_binaries(tmp_path)
    numpy.testing.assert_array_equal(cuda_row_reduce(a, 2 ** 31 - 1), a)
    first_binary = cached_binaries(tmp_path)
    assert len(first_binary) == 1

    b = numpy.column_stack([numpy.eye(5, dtype=numpy.uint32), [1, 2, 3, 4, 5]])
    numpy.testing.assert_array_equal(cuda_row_reduce(b, 2 ** 31 - 1), b)
    assert cached_binaries(tmp_path) == first_binary

    numpy.testing.assert_array_equal(cuda_row_reduce(b, 2 ** 31 - 19), b)
    assert len(cached_binaries(tmp_path)) == 2


def test_cuda_load_matrix_compilation_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYCUDA_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("PYCUDA_DISABLE_CACHE", raising=False)

    bases = numpy.array([[2, 3], [5, 7]], dtype=numpy.uint32)
    indices = numpy.array([[0, 1], [1, 0], [0, 0]], dtype=numpy.uint32)
    expected = numpy.prod(bases[:, indices].astype(numpy.uint64), axis=2) % (2 ** 31 - 1)
    assert not cached_binaries(tmp_path)
    numpy.testing.assert_array_equal(cuda_load_matrix(bases, indices, field_characteristic=2 ** 31 - 1), expected)
    first_binary = cached_binaries(tmp_path)
    assert len(first_binary) == 1

    bases = numpy.arange(1, 13, dtype=numpy.uint32).reshape(3, 4)
    indices = numpy.array([[0, 1, 2], [3, 2, 1]], dtype=numpy.uint32)
    expected = numpy.prod(bases[:, indices].astype(numpy.uint64), axis=2) % (2 ** 31 - 1)
    numpy.testing.assert_array_equal(cuda_load_matrix(bases, indices, field_characteristic=2 ** 31 - 1), expected)
    assert cached_binaries(tmp_path) == first_binary

    expected = numpy.prod(bases[:, indices].astype(numpy.uint64), axis=2) % (2 ** 31 - 19)
    numpy.testing.assert_array_equal(cuda_load_matrix(bases, indices, field_characteristic=2 ** 31 - 19), expected)
    assert len(cached_binaries(tmp_path)) == 2
