// Internal: the unit quaternion of a rotation matrix by Shepperd's method (Fossen 2011, Algorithm 2.2, p. 32), used
// by rotations::to_rotation_vector and quaternion::from_R_bn. Not part of the API.
#pragma once

#include <algorithm>
#include <cmath>

#include "more_transformations/types.hpp"

namespace more_transformations::detail {

/// (w, x, y, z) of R (BODY to NED), canonical form w >= 0. The best-conditioned of four extractions is chosen from
/// the largest of {tr R, R11, R22, R33} (Fossen 2011, Algorithm 2.2, p. 32).
template <class S>
Vec4<S> shepperd(const Mat3<S>& R) {
  const S r00 = R(0, 0), r11 = R(1, 1), r22 = R(2, 2);
  const S tr = r00 + r11 + r22;
  Vec4<S> q;
  if (tr > std::max(std::max(r00, r11), r22)) {
    const S s = S(2) * std::sqrt(S(1) + tr);
    q << S(0.25) * s, (R(2, 1) - R(1, 2)) / s, (R(0, 2) - R(2, 0)) / s, (R(1, 0) - R(0, 1)) / s;
  } else if (r00 >= r11 && r00 >= r22) {
    const S s = S(2) * std::sqrt(S(1) + r00 - r11 - r22);
    q << (R(2, 1) - R(1, 2)) / s, S(0.25) * s, (R(0, 1) + R(1, 0)) / s, (R(0, 2) + R(2, 0)) / s;
  } else if (r11 >= r22) {
    const S s = S(2) * std::sqrt(S(1) + r11 - r00 - r22);
    q << (R(0, 2) - R(2, 0)) / s, (R(0, 1) + R(1, 0)) / s, S(0.25) * s, (R(1, 2) + R(2, 1)) / s;
  } else {
    const S s = S(2) * std::sqrt(S(1) + r22 - r00 - r11);
    q << (R(1, 0) - R(0, 1)) / s, (R(0, 2) + R(2, 0)) / s, (R(1, 2) + R(2, 1)) / s, S(0.25) * s;
  }
  q = q / q.norm();
  return q(0) < S(0) ? Vec4<S>(-q) : q;
}

}  // namespace more_transformations::detail
