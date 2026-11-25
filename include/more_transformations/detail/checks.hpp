// Internal: size checks of the arguments, constants and precision-scaled tolerances. Not part of the API.
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Eigen/Core>

namespace more_transformations::detail {

template <class S>
constexpr void check_scalar() {
  static_assert(std::is_floating_point<S>::value, "more_transformations works on float and double scalars");
}

/// pi in the scalar type: for double the binary64 number nearest pi (numpy.pi).
template <class S>
constexpr S pi() {
  return static_cast<S>(3.141592653589793238462643383279502884L);
}

/// A tolerance tied to binary64 rounding, scaled to the precision of S: t * eps(S) / eps(double).
template <class S>
constexpr S rounding_tol(double t) {
  return static_cast<S>(t * (static_cast<double>(std::numeric_limits<S>::epsilon()) /
                             std::numeric_limits<double>::epsilon()));
}

template <class D>
constexpr bool is_fixed_vector() {
  return D::RowsAtCompileTime != Eigen::Dynamic && D::ColsAtCompileTime != Eigen::Dynamic;
}

/// Size of a vector known at compile time, or Eigen::Dynamic.
template <class D>
constexpr int vector_size() {
  return D::SizeAtCompileTime;
}

/// Compile-time check that D can be a vector of n elements (a row or a column vector, fixed or dynamic).
template <class D>
constexpr bool may_be_vector_of(int n) {
  return (D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1 || D::RowsAtCompileTime == Eigen::Dynamic ||
          D::ColsAtCompileTime == Eigen::Dynamic) &&
         (D::SizeAtCompileTime == Eigen::Dynamic || D::SizeAtCompileTime == n);
}

/// The argument as a fixed column vector of N elements; std::invalid_argument for a dynamic argument of another size.
template <int N, class D>
Eigen::Matrix<typename D::Scalar, N, 1> vec(const Eigen::MatrixBase<D>& v, const char* name) {
  check_scalar<typename D::Scalar>();
  static_assert(may_be_vector_of<D>(N), "argument has the wrong number of elements for this function");
  if constexpr (!is_fixed_vector<D>()) {
    if ((v.rows() != 1 && v.cols() != 1) || v.size() != N) {
      throw std::invalid_argument(std::string(name) + " must have " + std::to_string(N) + " elements, got " +
                                  std::to_string(v.rows()) + "x" + std::to_string(v.cols()));
    }
  }
  Eigen::Matrix<typename D::Scalar, N, 1> out;
  for (int i = 0; i < N; ++i) out(i) = v(i);
  return out;
}

/// The argument as a fixed R x C matrix; std::invalid_argument for a dynamic argument of another shape.
template <int R, int C, class D>
Eigen::Matrix<typename D::Scalar, R, C> mat(const Eigen::MatrixBase<D>& m, const char* name) {
  check_scalar<typename D::Scalar>();
  static_assert((D::RowsAtCompileTime == Eigen::Dynamic || D::RowsAtCompileTime == R) &&
                    (D::ColsAtCompileTime == Eigen::Dynamic || D::ColsAtCompileTime == C),
                "matrix argument has the wrong shape for this function");
  if constexpr (D::RowsAtCompileTime == Eigen::Dynamic || D::ColsAtCompileTime == Eigen::Dynamic) {
    if (m.rows() != R || m.cols() != C) {
      throw std::invalid_argument(std::string(name) + " must be a " + std::to_string(R) + "x" + std::to_string(C) +
                                  " matrix, got " + std::to_string(m.rows()) + "x" + std::to_string(m.cols()));
    }
  }
  return m;
}

/// std::invalid_argument unless x is finite.
template <class S>
S finite(S x, const char* name) {
  if (!std::isfinite(x)) throw std::invalid_argument(std::string(name) + " must be finite");
  return x;
}

/// A tolerance: finite and >= 0, else std::invalid_argument (the 1.0 rule of every `tol`).
template <class S>
S tolerance(S x, const char* name) {
  finite(x, name);
  if (x < S(0)) throw std::invalid_argument(std::string(name) + " must be >= 0");
  return x;
}

}  // namespace more_transformations::detail
