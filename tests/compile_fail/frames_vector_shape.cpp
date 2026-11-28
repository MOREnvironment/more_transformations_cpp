// Compile-fail check: a fixed matrix that is not a vector must not compile as the vector argument of a frames function,
// even when its number of elements is 6. Built by tests/CMakeLists.txt twice: with MORE_TRANSFORMATIONS_SHAPE_OK the
// argument is a 6-vector and must compile (so that a compile error of another kind cannot pass the check), without it
// the argument is a fixed 2 x 3 matrix and the build must stop on the static assertion of the library.
#include <Eigen/Core>

#include "more_transformations/frames.hpp"

int main() {
#ifdef MORE_TRANSFORMATIONS_SHAPE_OK
  Eigen::Matrix<double, 6, 1> x;
  x << 1, 2, 3, 4, 5, 6;
#else
  Eigen::Matrix<double, 2, 3> x;
  x << 1, 2, 3, 4, 5, 6;
#endif
  const auto v = more_transformations::frames::to_frame_world(x);
  return v.size() == 6 ? 0 : 1;
}
