import numpy
import pytest

from linac.lattices import IntegerLattice, AffineIntegerLattice

pytest.importorskip("flint")


def test_integer_lattice_membership_coordinates_and_properties():
    lattice = IntegerLattice([[2, 0, 0], [0, 3, 0]])
    assert lattice.rank == 2
    assert lattice.ambient_dimension == 3
    assert numpy.array_equal(lattice.basis, [[2, 0, 0], [0, 3, 0]])
    assert numpy.array_equal(lattice.generators, lattice.basis)
    assert numpy.array_equal(lattice.coordinates([4, -6, 0]), [2, -2])
    assert [4, -6, 0] in lattice
    assert [1, 0, 0] not in lattice
    assert [2, 3, 1] not in lattice


def test_integer_lattice_hnf_is_canonical_and_hashable():
    lattice_a = IntegerLattice([[2, 0], [0, 3], [4, 6]])
    lattice_b = IntegerLattice([[0, -3], [-2, 0]])
    assert lattice_a == lattice_b
    assert hash(lattice_a) == hash(lattice_b)
    assert numpy.array_equal(lattice_a.basis, [[2, 0], [0, 3]])


def test_zero_integer_lattice():
    lattice = IntegerLattice.zero(3)
    assert lattice.rank == 0
    assert lattice.ambient_dimension == 3
    assert lattice.basis.shape == (0, 3)
    assert [0, 0, 0] in lattice
    assert [0, 1, 0] not in lattice
    assert numpy.array_equal(lattice.coordinates([0, 0, 0]), numpy.empty(0, dtype=numpy.int64))


def test_integer_lattice_containment():
    coarse = IntegerLattice([[1, 0], [0, 1]])
    fine = IntegerLattice([[2, 0], [0, 3]])
    different_dimension = IntegerLattice([[1, 0, 0]])
    assert coarse.contains_lattice(fine)
    assert fine <= coarse
    assert not fine.contains_lattice(coarse)
    assert not coarse <= fine
    assert not coarse.contains_lattice(different_dimension)
    with pytest.raises(TypeError):
        coarse.contains_lattice([[1, 0]])


def test_integer_lattice_input_validation():
    assert IntegerLattice([2, 0]).ambient_dimension == 2
    assert IntegerLattice([], ambient_dimension=4).basis.shape == (0, 4)
    with pytest.raises(ValueError):
        IntegerLattice([[[1, 2]]])
    with pytest.raises(ValueError):
        IntegerLattice([[1, 2]], ambient_dimension=3)
    with pytest.raises(TypeError):
        IntegerLattice([[1.5, 2]])
    lattice = IntegerLattice([[1, 0]])
    with pytest.raises(ValueError):
        lattice.coordinates([1, 0, 0])
    assert [1, 0, 0] not in lattice
    assert [1.5, 0] not in lattice


def test_affine_integer_lattice_membership_and_properties():
    lattice = IntegerLattice([[2, 0], [0, 3]])
    affine = AffineIntegerLattice([1, -1], lattice)
    assert affine.rank == 2
    assert affine.ambient_dimension == 2
    assert [1, -1] in affine
    assert [5, 5] in affine
    assert [2, -1] not in affine
    assert [1, -1, 0] not in affine


def test_affine_integer_lattice_equality_and_containment():
    coarse = AffineIntegerLattice([1, 1], IntegerLattice([[1, 0], [0, 1]]))
    fine = AffineIntegerLattice([3, 4], IntegerLattice([[2, 0], [0, 3]]))
    same_fine_coset = AffineIntegerLattice([5, 7], IntegerLattice([[2, 0], [0, 3]]))
    different_coset = AffineIntegerLattice([4, 4], IntegerLattice([[2, 0], [0, 3]]))
    assert coarse.contains_affine_lattice(fine)
    assert fine <= coarse
    assert fine == same_fine_coset
    assert fine != different_coset
    assert not fine.contains_affine_lattice(coarse)
    with pytest.raises(TypeError):
        coarse.contains_affine_lattice(IntegerLattice([[1, 0], [0, 1]]))


def test_affine_integer_lattice_construction_and_validation():
    point = AffineIntegerLattice([2, 3])
    from_generators = AffineIntegerLattice([1, 1], [[2, 0], [0, 3]])
    assert [2, 3] in point
    assert [2, 4] not in point
    assert from_generators == AffineIntegerLattice([3, 4], [[2, 0], [0, 3]])
    with pytest.raises(ValueError):
        AffineIntegerLattice([[1, 2]], [[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        AffineIntegerLattice([1, 2], IntegerLattice([[1, 0, 0]]))
    with pytest.raises(TypeError):
        AffineIntegerLattice([1.5, 2], [[1, 0], [0, 1]])


def test_integer_lattice_repr_round_trip_and_str():
    lattice = IntegerLattice([[2, 0, 1], [0, 3, 1]])
    namespace = {"IntegerLattice": IntegerLattice}
    assert eval(repr(lattice), namespace) == lattice
    assert "rank 2" in str(lattice)
    assert "ambient dimension 3" in str(lattice)
    assert str(lattice.basis) in str(lattice)


def test_zero_integer_lattice_repr_round_trip():
    lattice = IntegerLattice.zero(4)
    namespace = {"IntegerLattice": IntegerLattice}
    assert eval(repr(lattice), namespace) == lattice


def test_affine_integer_lattice_repr_round_trip_and_str():
    affine = AffineIntegerLattice([1, 2, 3], IntegerLattice([[2, 0, 0], [0, 3, 0]]))
    namespace = {"IntegerLattice": IntegerLattice, "AffineIntegerLattice": AffineIntegerLattice}
    assert eval(repr(affine), namespace) == affine
    assert "rank 2" in str(affine)
    assert "ambient dimension 3" in str(affine)
    assert str(affine.base) in str(affine)
    assert str(affine.lattice.basis) in str(affine)


def test_affine_integer_lattice_restrict():
    affine = AffineIntegerLattice([1, 1], IntegerLattice([[1, 0], [0, 1]]))
    restricted = affine.restrict([[1, 1]], [4])
    assert restricted.rank == 1
    assert [1, 3] in restricted
    assert [2, 2] in restricted
    assert [1, 2] not in restricted


def test_affine_integer_lattice_restrict_empty():
    affine = AffineIntegerLattice([0, 0], IntegerLattice([[2, 0], [0, 2]]))
    assert affine.restrict([[1, 1]], [1]) is None


def test_affine_integer_lattice_restrict_point():
    point = AffineIntegerLattice([2, 3])
    assert point.restrict([[1, 1]], [5]) == point
    assert point.restrict([[1, 1]], [6]) is None


def test_affine_integer_lattice_intersect_point():
    left = AffineIntegerLattice([1, 0, -1, -1, -2], IntegerLattice([[0, 1, 0, 0, 0]]))
    right = AffineIntegerLattice([0, 2, -1, -1, -2], IntegerLattice([[1, 0, 0, 0, 0]]))

    assert left.intersect(right) == AffineIntegerLattice([1, 2, -1, -1, -2])


def test_affine_integer_lattice_intersect_positive_rank():
    left = AffineIntegerLattice([0, 0], IntegerLattice([[1, 0], [0, 2]]))
    right = AffineIntegerLattice([0, 0], IntegerLattice([[2, 0], [0, 1]]))

    assert left.intersect(right) == AffineIntegerLattice([0, 0], IntegerLattice([[2, 0], [0, 2]]))


def test_affine_integer_lattice_intersect_empty():
    even = AffineIntegerLattice([0], IntegerLattice([[2]]))
    odd = AffineIntegerLattice([1], IntegerLattice([[2]]))

    assert even.intersect(odd) is None


def test_affine_integer_lattice_intersect_dimension_mismatch():
    with pytest.raises(ValueError):
        AffineIntegerLattice([0]).intersect(AffineIntegerLattice([0, 0]))
