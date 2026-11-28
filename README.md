# more_transformations_cpp

### Coordinate Frame and Attitude Transformations for Marine Robotics, in C++

### C++17 · Eigen 3.4 · header-only · CMake 3.16 or newer · ROS 2 Jazzy and Lyrical (colcon) or plain CMake

### Tested On: [Ubuntu 24.04 LTS Noble Numbat](https://releases.ubuntu.com/noble/), g++ 13, float and double (CI)


`more_transformations_cpp` is the C++ form of the Python library
[more_transformations](https://github.com/MOREnvironment/more_transformations): the same modules, function names,
argument order, conventions and defaults, for the frame, attitude and geodetic conversions that marine robots need.
It follows Fossen (2011), *Handbook of Marine Craft Hydrodynamics and Motion Control*, and every function cites the
equations it implements (source, equation, page) in its comment. Every function is a template on the scalar
(`float` or `double`) and is tested against the Python library on generated vectors.

## 📚 Table of Contents

   * [Installing](#️-installing)
   * [Requirements](#-requirements)
   * [Quick Start](#-quick-start)
   * [Modules](#-modules)
   * [Conventions](#-conventions)
   * [Marine and Robotics Frames](#-marine-and-robotics-frames)
   * [Agreement with Python](#-agreement-with-python)
   * [Tests](#-tests)
   * [References](#-references)
   * [License](#️-license)
   * [Credits](#-credits)

## ⚙️ Installing

Plain CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build
cmake --install build --prefix /usr/local
```

In a ROS 2 workspace, clone into `src/` and build with `colcon build`; `package.xml` declares the package
`more_transformations_cpp` (build type `cmake`).

In a consumer:

```cmake
find_package(more_transformations_cpp 1 REQUIRED)
target_link_libraries(my_target PRIVATE more_transformations::more_transformations)
```

Pin a release tag. The C++ version is the version of the Python library it mirrors.

## 📋 Requirements

| Package | Version | Note |
| :--- | :---: | :--- |
| C++ | 17 | g++ 13 in CI |
| Eigen | ≥ 3.4 | `libeigen3-dev` (Ubuntu 24.04, ROS 2 Jazzy) |
| CMake | ≥ 3.16 | |
| GoogleTest | | tests only (`libgtest-dev`) |

## 🚀 Quick Start

```cpp
#include <more_transformations/more_transformations.hpp>

namespace mt = more_transformations;

// Attitude: ZYX Euler angles [rad], BODY -> NED
const Eigen::Matrix3d R = mt::euler::R_bn(0.1, -0.05, M_PI / 2);
const Eigen::Vector3d v_ned = mt::euler::body_to_ned(Eigen::Vector3d(1.0, 0.0, 0.0), 0.1, -0.05, M_PI / 2);
const mt::Quat<double> q = mt::quaternion::from_euler(0.1, -0.05, M_PI / 2);   // (w, x, y, z)
const auto [phi, theta, psi] = mt::quaternion::to_euler(q);

// Angles: (-pi, pi], degrees by option
const double e = mt::angles::ssa(3.5);
const double heading = mt::angles::wrap_0_2pi(-90.0, mt::Unit::deg);           // 270

// ROS: geometry_msgs order (x, y, z, w), or any type with members x, y, z, w
const auto q_wxyz = mt::quaternion::from_xyzw(msg.pose.orientation);
mt::quaternion::to_xyzw(q_wxyz, msg.pose.orientation);
```

## 🧩 Modules

| Module | Contents | Status |
| :--- | :--- | :---: |
| `angles` | `ssa` (−π, π], `wrap_0_2pi` [0, 2π), `unwrap`, weighted `circular_mean`, `course_of`, `bearing_and_range`, flow angles, azimuth and elevation, `path_error`, planar `destination` | ✔ |
| `rotations` | `Rx`, `Ry`, `Rz`, `skew`, `vex`, `H_matrix`, SO(3) exp/log (`from_rotation_vector`, `to_rotation_vector`), `angle_axis`, `normalize` | ✔ |
| `euler` | ZYX Euler angles: `R_bn`, `R_nb`, `from_R_bn`, `body_to_ned`, `T_euler`, `J_body_to_eta`, kinematics, rotation-matrix integration, Jacobians, relative velocity | ✔ |
| `quaternion` | unit quaternions (w, x, y, z): algebra, rotation matrices, Euler conversion, kinematics, integration, slerp, mean, attitude error, Gibbs vectors, ROS (x, y, z, w) order | ✔ |
| `frames` | NED/FRD ↔ ENU/FLU and any right-handed triad (`Triad`), vectors, rotations, quaternions, Euler angles, covariances | ✔ |
| `linalg` | symmetry, positive definiteness, safe inverse, covariance of a linear map | ✔ |
| `pose` | poses (p, R): `compose`, `invert`, `transform_point`, `interpolate`, SE(3) `exp` and `log`, matrix form, `adjoint` | ✔ |
| `rigid_body` | lever-arm transfer of velocity, acceleration, twist and wrench | ✔ |
| `constants` | WGS-84 ellipsoid, normal gravity, UTM and unit constants, bit-equal to the Python values | ✔ |
| `ecef` | exact WGS-84 geodesy: geodetic ↔ ECEF ↔ local NED/ENU, rotations, bearing and range, geocentric latitude, normal gravity, Earth rate, radii of curvature | ✔ |
| `flat_earth` | the local flat-Earth map with the signatures of `ecef`: geodetic ↔ NED/ENU about a reference | ✔ |
| `utm` | UTM (Snyder 1987): `from_llh`, `to_llh`, `distance`; the ellipsoid can be passed in (WGS-84 by default) | ✔ |
| `geodesic` | distance, bearing and destination on a sphere (haversine) or the WGS-84 ellipsoid (Karney 2013, native, series to sixth order), `dms_to_decimal`, `decimal_to_dms`, `decimal_to_dm` | ✔ |
| `magnetic` | World Magnetic Model: declination and field vector (WMM2010 to WMM2025 embedded, WMMHR2025 from a data file), `decimal_year` | ✔ |
| `geoid` | EGM96 geoid undulation, bilinear on the 15′ grid (data file) | ✔ |
| `attitude_determination` | QUEST, pose from markers, static roll/pitch/yaw, tilt-compensated heading, heading from a baseline | ✔ |

## 📐 Conventions

- Angles are in radians, except in the geodetic modules, where `Unit::deg` is the default, as in Python.
- Angles are wrapped to (−π, π]: π is included, −π is not. Bearings are signed by default; `Wrap::positive` gives
  [0, 2π).
- NED (z down) and BODY (forward, starboard, down); `R_bn` maps BODY → NED. Euler angles are ZYX.
- Quaternions are `Eigen::Matrix<S, 4, 1>` in the order (w, x, y, z) (`mt::Quat<S>`). `Eigen::Quaternion` is not
  taken by the API (its storage is (x, y, z, w)); `quaternion::to_eigen` and `from_eigen` convert.
- Every Python string option is an `enum class` with the Python default: `Unit::rad`/`deg`, `Frame::NED`/`ENU`,
  `Body::FRD`/`FLU`, `Wrap::signed_`/`positive`, `Model::sphere`/`wgs84`.
- Vectors and matrices are taken as any Eigen expression of the right size; a wrong fixed size does not compile, a
  wrong dynamic size throws `std::invalid_argument`.
- Invalid input throws `std::invalid_argument` (Python `ValueError`); a failed numerical method or a value outside a
  function's domain throws `std::domain_error`. Functions without a check are `noexcept`.
- Several results are small structs with the Python names in the Python order, for structured bindings:
  `auto [bearing, range] = mt::angles::bearing_and_range(p, p0);`.

## 🧭 Marine and Robotics Frames

Marine work uses NED and a forward-starboard-down body (FRD); ROS uses ENU and forward-left-up (FLU), as in
REP-103. The functions here work in NED/FRD; ROS quaternions are reordered with `quaternion::to_xyzw` and
`from_xyzw`, and the frame conversions are in the `frames` module (`frames::to_frame_world`, `to_frame_quat`, ... one function per kind, `frames::world_triad("EUS")` for any other triad).

## 🗂 Data files

`magnetic` embeds the four standard World Magnetic Models (WMM2010 to WMM2025) as `constexpr` tables, so it needs no
file at any date from 2010.0 to 2030.0. The high-resolution model (`high_resolution = true`, WMMHR2025) and `geoid` read
a data file once, on the first call: `WMMHR2025.COF` and `egm96_15_cm.i16` of the `data` directory, which is installed
to `share/more_transformations_cpp/data` and found through the package prefix (`find_package` sets it on the imported
target). The environment variable `MORE_TRANSFORMATIONS_DATA` names another directory, and the last parameter of the
functions takes the path of the file itself. A file that cannot be read throws `std::runtime_error`. Provenance, rights
and checksums are in [`data/README`](data/README). The `file` parameter is the name of the file itself (for example
`WMMHR2025.COF`), whereas the environment variable names a directory; the standard World Magnetic Models are embedded
and ignore `file`.

`angles::path_error` returns a result whose type depends on the dimension, so its arguments need a compile-time size
of 2 or 3, unlike most functions, which also take dynamically sized Eigen objects.

## 🔁 Agreement with Python

`tools/generate_vectors.py` imports the installed Python library (from a release, never a path) and writes
`tests/data/<module>.csv`: fixed cases, the boundary cases of the Python tests and seeded random cases, for every
public function. The tests compare each C++ function with them, element by element:

    |c - r| <= tol (1 + |r|) + floor

with `tol = 1e-12` in double and `1e-5` in float (float only on the rows that are well conditioned at single
precision, marked by the generator). `floor` is zero except for the geodetic modules (`ecef`, `flat_earth`, `utm`,
`geodesic`): an Earth-scale coordinate (6.4e6 m) has a spacing of 1e-9 m in double and 0.5 m in float, so a height or
a small offset cannot be better than that. The floor is 5e-8 m in double and 8 m in float for a result in metres, the
same length on the ellipsoid for a geodetic angle (the metres over 6378137 m, in radians or degrees), and for a bearing
the metres over the range. Eight metres is a working allowance, not a proved bound; for small geodetic offsets (a few
metres from a reference) and for sphere distances near the antipode, use `double`. The haversine form on the sphere
loses accuracy near the antipode (about 343 m at 0.1 degree from it in float), so the float vectors leave out pairs
within 0.05 rad of the antipode; double is not affected.

Other rules of the comparison:

- A discrete decision (a UTM zone, a hemisphere, a refusal because of a domain bound, a collinearity test) must not
  depend on the scalar type. It is taken in double from the exact input (every float is exactly a double), so float
  and double make the same choice as Python; the numeric result stays in the scalar type. The UTM zones next to every
  zone boundary and the refusals of `ecef_to_llh` near its lower height bound are tested against the Python library
  exactly (`tests/data/utm_zones.csv`, `tests/data/ecef_refusals.csv`).
- `pose::from_matrix` checks the last row with `max(1e-12, 4 eps)` and the orthogonality and determinant with
  `max(1e-9, 50 eps)`, `eps` the epsilon of the scalar: the Python thresholds, which would be far too loose in float if
  scaled by the ratio of the epsilons. A matrix rounded to float is accepted here where the double-precision Python
  library refuses it.
- The refusals of Python 1.0.1 are followed (`safe_inverse` with a negative `rcond`, a baseline along y, collinear
  QUEST vectors, an `ecef_to_llh` coordinate beyond 1e100 m, a non-finite longitude in `utm`, non-finite input or a
  latitude beyond 90 degrees in `geodesic` and `magnetic`); the committed 1.0.0 vectors of such rows are checked to raise.
- In float with radians, a pole latitude that the library produces (float pi/2, 1.5707964) lies above binary64 pi/2, so
  `geodesic` and `magnetic` refuse it as input (Python refuses a float32 pi/2 too). Clamp it to the binary64 pi/2, give
  degrees (90.0f is accepted) or use `double`.
- `rotations::normalize`, `quest` and `safe_inverse` throw `std::domain_error` where Python raises `LinAlgError`
  (a failed or non-finite decomposition); a nan passes through where Python lets it.

```bash
python3 -m venv /tmp/vectors && /tmp/vectors/bin/pip install more-transformations==1.0.0
/tmp/vectors/bin/python -I tools/generate_vectors.py --out /tmp/regenerated
python3 tools/check_vectors.py /tmp/regenerated
```

`tools/check_vectors.py` compares a regeneration with the committed files: the set of files (a missing or extra module fails; the two
oracle files `ecef_refusals.csv` and `utm_zones.csv` are written by their own generators and are left out), the
comment lines, the header, the number of rows, and in every row the function, the options and the `f32` flag, exactly;
the arguments and results (generated inputs and integer fields too) number by number within `1e-12 (1 + |r|)`, and an
error result must be the same error. It does not tell apart a merged argument group (`63.4;10.4` against `63.4 10.4`).
The last digits of a regeneration differ between machines, so the files are not diffed as text.

## 🧪 Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMORE_TRANSFORMATIONS_WERROR=ON
cmake --build build && ctest --test-dir build --output-on-failure
```

GoogleTest, one test file per module, every test for `float` and `double` (the cases are named `Suite/float` and
`Suite/double`). CI builds with g++ and with Clang (`-Wall -Wextra -Wpedantic -Werror`). A compile-fail check
(`frames_vector_shape_refused`) builds with the library's own assertion that a fixed matrix that is not a vector is
refused.

## 🧾 References

- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*. Wiley.
- Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control* (2nd ed.). Wiley.
- Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed.). Artech House.
- Mardia, K. V. and Jupp, P. E. (2000). *Directional Statistics*. Wiley.
- Solà, J. (2017). Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508.
- Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer Graphics*, 19(3), 245–254.
- Markley, F. L., Cheng, Y., Crassidis, J. L. and Oshman, Y. (2007). Averaging quaternions. *Journal of Guidance, Control, and Dynamics*, 30(4), 1193–1197.
- Breivik, M. and Fossen, T. I. (2005). Principles of guidance-based path following in 2D and 3D. *Proc. 44th IEEE CDC-ECC*.
- Foote, T. and Purvis, M. (2010). REP-103, *Standard Units of Measure and Coordinate Conventions*. [ros.org/reps/rep-0103](https://www.ros.org/reps/rep-0103.html)

## ⚖️ License

Apache License 2.0, see [LICENSE](LICENSE).

## 📝 Credits

Academic Title | Author | GitHub | e-mail | Organization
| :--- | :---: | :---: | :---: | :---:
PhD Candidate | Enio Krizman | [@kr1zzo](https://github.com/kr1zzo) | enio.krizman@ntnu.no / krizman.enio@outlook.com | NTNU

#### [&copy; Centre of Excellence in Maritime Robotics and Technologies for Sustainable Blue Economy, 2026.](https://marble.eu/)
<img src="assets/marble.png" alt="MARBLE" width="250"/>

#### [&copy; Norwegian University of Science and Technology, Department of Marine Technology, 2026.](https://www.ntnu.no/imt)
<img src="assets/ntnu.png" alt="NTNU" width="240"/>
