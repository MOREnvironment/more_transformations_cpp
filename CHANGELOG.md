# Changelog

The major and minor version of this library are those of the Python library more_transformations whose public API the
release mirrors; the patch number counts releases of the C++ package alone. Each entry names the Python release that
the test vectors in `tests/data` come from (the CI job `vectors` pins it).

## 1.1.0 (2026-12-06)

Mirrors Python 1.1.1 (public API). Python 1.1.0 was not mirrored on its own: its additions are the compile-ready
`kernels` module, which this library does not have by design (a C++ function is compiled already), and each
kernel there equals a public function that this library already has.

### Added
- `angles::unwrap_sequence(x, unit = Unit::rad)`: the cumulative unwrap of an angle sequence (Python
  `angles.unwrap_sequence`), the array form of `angles::unwrap`. `x` is an Eigen vector (column or row, any scalar
  type of the library); the result is a dynamic column vector. Each step `dx[k] = x[k] - x[k-1]` gets the correction
  `ssa(dx[k]) - dx[k]` where `|dx[k]|` is at least half a turn and 0 below it; the corrections are summed from the first
  step and added to `x[k]` (the structure of `numpy.unwrap`). The step is wrapped with this library's `ssa`, so the
  correction is a multiple of the turn stored in the scalar type, and a step of exactly `-pi` counts as `+pi`
  (`numpy.unwrap` keeps `-pi`). A matrix argument is refused with `std::invalid_argument`.

### Fixed
- `attitude_determination::roll_pitch_from_acc` (and so `roll_pitch_yaw_static`) wrap the roll into `(-pi, pi]`
  (as Python 1.1.1 does). Where `atan2(-fy, -fz)` gave `-pi` (a body upside down with `fy >= 0` tiny and `fz > 0`,
  for example `f = (0, 0, 9.81)`) they returned `-pi`; they now return `pi`. Every other input gives the same bits;
  the pitch never changes.

### Not mirrored from Python 1.1.0 and 1.1.1
- `kernels.*` (including `roll_pitch_from_acc`, `roll_of`, `meridian_radius`, `transport_rate_ned`): the compiled
  forms for Numba and CasADi loops. In C++ the public functions are the compiled forms; `roll_pitch_from_acc` and
  `ecef::radii_of_curvature` (whose meridian radius is `kernels.meridian_radius`) exist here.
- The CasADi twin of `unwrap_sequence`: no CasADi in C++.
- The `axis` argument of `unwrap_sequence`: the C++ function takes a vector.

### Tests
- Vectors regenerated from Python 1.1.1 (`tools/generate_vectors.py`): `unwrap_sequence` (random sequences with
  large steps, an exact `-pi` and `+pi` step, degrees, a nan) and the roll at the upside-down edge.
- CI pins the Python release of the vectors explicitly (the release whose public API is mirrored) instead of
  `major.minor.0`.

## 1.0.1 (2026-12-05)

Installs a pkg-config file (`share/pkgconfig/more_transformations_cpp.pc`). No change to any function. Vectors from
Python 1.0.0.

## 1.0.0 (2026-11-29)

First stable release, mirroring Python 1.0.0.
