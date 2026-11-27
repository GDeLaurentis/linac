# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html),
with the exception that new major versions may also accompany paper releases.


## [Unreleased]

### Added

### Changed

### Fixed

### Deprecated


## [1.1.0] - 2026-11-27

### Added

- [WIP] Integer and affine lattice utilities, including lattice intersection.
- [WIP] C++ acceleration for analytic expression evaluation, including a virtual-machine backend.
- Additional regression tests for CUDA row reduction, compilation caching, pivoting, and concurrent C++ operations.

### Changed

- Reworked CUDA meta-programming to compile kernels independently of matrix dimensions.
- Re-enabled PyCUDA compilation caching and added in-memory caching of compiled CUDA binaries.
- Improved CUDA compilation helpers and removed the need for dynamic `exec` calls.
- Modernised dependencies, packaging, and continuous integration, including NumPy 2 compatibility.
- Exposed the CUDA floating-point pivot threshold and improved floating-point input conversion.

### Fixed

- CUDA race conditions during pivot-row rescaling.
- CUDA pivot-search indexing and empty-block handling.
- Floating-point row scaling and fixed-size buffer limitations.
- Concurrency issues in C++-accelerated matrix multiplication.
- Prevented incompatible rescaling options for finite-field arithmetic.


## [1.0.1] - 2026-05-21

### Fixed

- Switched on DOI generation with Zenodo
- PyPI needs absolute path for logo


## [1.0.0] - 2026-05-21

### Added

- GPU row reduction via `cuda_row_reduce`.
- CPU row reduction via `row_reduce`.
- GPU construction of dense linear systems via `cuda_load_matrix`.
- Higher-level matrix construction interface via `load_matrices`.
- Tensor-valued callable wrapper `tensor_function` for callables returning NumPy arrays.
- Vector spaces over number fields via `ColumnVectorSpace`.
- Vector spaces over function fields via `VectorSpaceOfFunctions`.
- Sparse-matrix utilities, including coordinate-format conversions such as `coo_from_matrix` and `matrix_from_coo`.
- Linear-algebra utilities, including `pivot_columns_from_row_reduced_echelon_form` and `canonical_kernel_from_row_reduced_echelon_form`.


[unreleased]: https://github.com/GDeLaurentis/linac/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/GDeLaurentis/linac/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/GDeLaurentis/linac/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/GDeLaurentis/linac/releases/tag/v1.0.0