// Eigen types of the library: fixed-size vectors and matrices, templated on the scalar.
#pragma once

#include <Eigen/Core>

namespace more_transformations {

template <class S> using Vec2 = Eigen::Matrix<S, 2, 1>;
template <class S> using Vec3 = Eigen::Matrix<S, 3, 1>;
template <class S> using Vec4 = Eigen::Matrix<S, 4, 1>;
template <class S> using Vec6 = Eigen::Matrix<S, 6, 1>;
template <class S> using Vec7 = Eigen::Matrix<S, 7, 1>;
template <class S> using Mat3 = Eigen::Matrix<S, 3, 3>;
template <class S> using Mat4 = Eigen::Matrix<S, 4, 4>;
template <class S> using Mat6 = Eigen::Matrix<S, 6, 6>;
template <class S> using Mat43 = Eigen::Matrix<S, 4, 3>;
template <class S> using Mat76 = Eigen::Matrix<S, 7, 6>;
template <class S> using Mat67 = Eigen::Matrix<S, 6, 7>;

/// Geodetic latitude and longitude in the unit of the call.
template <class S>
struct LatLon {
  S lat;
  S lon;
};

/// Unit quaternion, scalar first: (w, x, y, z). ROS messages use (x, y, z, w): see quaternion::to_xyzw.
template <class S> using Quat = Vec4<S>;

}  // namespace more_transformations
