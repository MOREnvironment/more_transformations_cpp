# Changelog

The major and minor version of this library are those of the Python library more_transformations whose public API the
release mirrors; the patch number counts releases of the C++ package alone. Each entry names the Python release that
the test vectors in `tests/data` come from (the CI job `vectors` pins it).

## 1.1.1 (2026-12-07)

Mirrors Python 1.1.3: the angle reduction by the true `2 pi` (Python 1.1.2) and the two options of Python 1.1.3. No
existing call changes its meaning; returned values change by rounding-level amounts for angles outside the range, and
at two edges (below).

### Added
- `angles::circular_mean(x, weights, signed_weights = false)`: with `signed_weights` true the weights may have either
  sign (Python `signed_weights=True`). The sigma-point weights of the unscented transform can be negative, and the mean
  of an angle is then the direction of the signed weighted resultant (Julier and Uhlmann 2004, sec. III-A, eqs. 8-9,
  p. 405). The weights are scaled by their largest magnitude, and the direction counts as undefined when the resultant
  length is at most `1e-12 sum(|w|)`; for non-negative weights these are the operations of 1.1.0, so the bits are too.
- `attitude_determination::pitch_heading_from_baseline(b_ned, b_body, length)`: the true baseline length [m] (Python
  `length=`). The down component of `b_ned` is taken at that length, `b_d length / |b_ned|`, so the measured baseline
  is used for its direction only and the result does not depend on its measured length (Teunissen 2010, eq. 2,
  p. 435; sec. 1, p. 434). Throws `std::invalid_argument` if `length` is not finite and positive or `b_ned` is zero.
  The two-argument form is unchanged.

### Fixed
- `angles::ssa` and `angles::wrap_0_2pi` in radians (and so `course_of`, `bearing_and_range` and the other functions
  that wrap through them) reduced by the number of type `S` nearest `2 pi`, `T`, which is `2.449e-16` below `2 pi` in
  double (and `1.748e-7` above it in float). For an angle outside the range the result was off by that much per period:
  more than half an ulp for every double result below 4 in magnitude (`ssa(3.529911371762259)` gave
  `-2.7532739354173272`, the exact value is `-2.7532739354173277`), and by up to about `2e10` ulps near 0 (`ssa(fl(2
  pi))` gave 0, the exact value is `-2.449e-16`). They now reduce by the true `2 pi` in parts (Cody and Waite 1980):
  `fmod` by `T` (exact), a whole period moved (exact), and the low part `2 pi - T`, carried in three parts (two with so
  few bits that `n L1` and `n L2` are exact), the first two subtracted with their roundings kept (error-free two-sums),
  then one rounding. The result is the number of type `S` nearest the exact `x - 2 pi k` for `|x|` below `2^27 T`
  (`8.4e8`, double) or `2^12 T` (`2.6e4`, float); beyond, the reduction by `T` alone is kept (the bits of 1.1.0). An
  angle already in range is returned unchanged, as before (the sign of zero included). The degree forms are unchanged
  (exact).
- double: the same operations in the same order and the same constants as Python 1.1.2 (`kernels.ssa`,
  `kernels.wrap_0_2pi`): the results are bit-identical to Python 1.1.2 (checked on 112 014 inputs, in range, one and
  many periods out, up to `1e12`, near `k 2 pi` for random `k` below `2^27` and their neighbours, `+-0`; at `-O2` and at
  `-O3 -march=native -ffp-contract=fast`). Python 1.1.2 itself is checked against 200-bit values. The products that are
  not exact are rounded through `detail::rounded`, an empty `asm` statement on GCC and Clang, so that a compiler that
  contracts `a * b + c` into a fused multiply-add (`-ffp-contract=fast`, the GCC default on a target with FMA) cannot
  change the bits; the library does not set `-ffp-contract` for its users.
- float: the same algorithm with binary32 constants (`T = 6.2831855`, `L1` and `L2` with 12 significant bits, `L3` the
  rest, the large-angle limit `2^12` periods). The result is the binary32 nearest the exact value (checked against
  200-bit values on 20 014 inputs below `2^12` periods, in range, many periods out and near `k 2 pi`: 0 wrong apart from
  the half-turn rule below). As binary32 `2 pi` is above `2 pi`, `q (2 pi - T)` reaches `7e-4` and `wrap_0_2pi` may need
  a second period more or one less (done); `ssa(+-pi)` stays `pi` (the half turn).
- `ssa`: the range holds the numbers above `-pi(S)` up to `pi(S)` (`ssa(-pi) = pi`, unchanged). An exact result that
  rounds to `-pi(S)` now gives the point of the range nearest it on the circle (double: `pi(S)` or
  `-3.1415926535897927`; `ssa(nextafter(pi, 4))` is `-3.1415926535897927`).
- `wrap_0_2pi`: in double `fl(2 pi)` is below `2 pi` and so in `[0, 2 pi)`: `wrap_0_2pi(fl(2 pi))` is `fl(2 pi)` (it was
  0). An exact value nearer `2 pi` than the largest number of `S` below `2 pi` still gives 0 (`wrap_0_2pi(-1e-20)` is 0;
  in float `wrap_0_2pi(-6.8e-8f)` is 0).

### Tests
- `tests/test_angles.cpp`: the exact values of Python 1.1.2 for double, exact float values (200-bit), the in-range
  identity, the large-angle form; the signed-weight mean (scaled unscented weights, rotation equivariance, the same bits
  for non-negative weights, all weights negative). `tests/test_attitude_determination.cpp`: the true length recovers the
  angles from a baseline measured 3 % long or short, and its errors.
- Vectors regenerated from Python 1.1.3, with cases for both options. CI pins `PYTHON_RELEASE` to `1.1.3`.

### Documentation
- A documentation site, https://morenvironment.github.io/more_transformations_cpp/: Doxygen over the README and the
  public headers (`docs/Doxyfile`), built on every push with warnings as errors and published to GitHub
  Pages for each `v*` tag (`.github/workflows/docs.yml`), as for the Python library.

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
