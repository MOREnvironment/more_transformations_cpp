// Symmetry, positive definiteness and inversion of square matrices, and the covariance of a linear map.
//
// Equations:
// - symmetrize: (M + M^T) / 2 (Fossen 2011, eq. 6.40, p. 118).
// - transform_covariance: T P T^T, symmetrised (Sola, Deray and Atchuthan 2018, eq. 55).
// - safe_inverse: the inverse, or for a matrix with an exactly zero pivot in its LU factorisation the Moore-Penrose
//   pseudo-inverse V diag(1/s_i for s_i > rcond max(s), else 0) U^T of its singular value decomposition (Golub and
//   Van Loan 2013, section 5.5.4).
//
// Matrices are Eigen matrices of any scalar float or double, fixed or dynamic size; a fixed size that is not square
// fails to compile, a dynamic one throws std::invalid_argument. Results have the plain type of the argument. Single
// matrices only (no stacks). Tolerances, rcond included: finite and >= 0, else std::invalid_argument.
//
// Differences from Python: symmetrize_in_place is the C++ form of symmetrize(M, inplace=True); ensure_symmetric
// reports a correction through an optional flag where Python emits a UserWarning (the caller logs it); the
// pseudo-inverse of a matrix whose SVD does not converge (numpy.linalg.LinAlgError) cannot occur: the Jacobi SVD of
// Eigen always terminates.
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Eq. 6.40, p. 118.
// - Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics.
//   arXiv:1812.01537. Section III-H, eqs. 54-55.
// - Golub, G. H., Van Loan, C. F. (2013). Matrix Computations, 4th ed. Johns Hopkins University Press.
//   Section 5.5.4.
#pragma once

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <string>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include "more_transformations/detail/checks.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::linalg {

namespace detail {

template <class D>
void check_square(const Eigen::MatrixBase<D>& M) {
  more_transformations::detail::check_scalar<typename D::Scalar>();
  static_assert(D::RowsAtCompileTime == Eigen::Dynamic || D::ColsAtCompileTime == Eigen::Dynamic ||
                    D::RowsAtCompileTime == D::ColsAtCompileTime,
                "the matrix must be square");
  if (M.rows() != M.cols())
    throw std::invalid_argument("Matrix must be square, got " + std::to_string(M.rows()) + "x" +
                                std::to_string(M.cols()));
}

}  // namespace detail

/// Symmetric part of a square matrix, (M + M^T) / 2 (Fossen 2011, eq. 6.40, p. 118).
template <class D>
typename D::PlainObject symmetrize(const Eigen::MatrixBase<D>& M) {
  detail::check_square(M);
  typename D::PlainObject out = (typename D::Scalar(0.5)) * (M + M.transpose());
  return out;
}

/// Overwrite M with its symmetric part (symmetrize with inplace = true).
template <class D>
void symmetrize_in_place(Eigen::MatrixBase<D>& M) {
  detail::check_square(M);
  const typename D::PlainObject s = (typename D::Scalar(0.5)) * (M + M.transpose());
  M = s;
}

/// Whether |M - M^T| <= tol + 1e-5 |M^T| entrywise, as numpy.allclose(M, M.T, atol=tol): the relative tolerance 1e-5
/// of numpy.isclose also applies, an infinity equals only itself, nan nothing. tol finite and >= 0, else
/// std::invalid_argument.
template <class D>
bool is_symmetric(const Eigen::MatrixBase<D>& M, typename D::Scalar tol = typename D::Scalar(1e-10)) {
  using S = typename D::Scalar;
  detail::check_square(M);
  more_transformations::detail::tolerance(tol, "tol");
  const S rtol = S(1e-5);
  for (Eigen::Index r = 0; r < M.rows(); ++r) {
    for (Eigen::Index c = 0; c < M.cols(); ++c) {
      const S x = M(r, c), y = M(c, r);
      const bool close = std::isfinite(y) ? std::abs(x - y) <= tol + rtol * std::abs(y) : x == y;
      if (!close) return false;
    }
  }
  return true;
}

/// The matrix itself if its asymmetry max |M - M^T| is at most tol, else (M + M^T) / 2 (a nan asymmetry counts as
/// above tol). `corrected`, if given, is set to whether the correction was applied. tol finite and >= 0; an empty
/// matrix is std::invalid_argument, as numpy refuses its maximum.
template <class D>
typename D::PlainObject ensure_symmetric(const Eigen::MatrixBase<D>& M, typename D::Scalar tol = typename D::Scalar(1e-10),
                                         bool* corrected = nullptr) {
  using S = typename D::Scalar;
  detail::check_square(M);
  more_transformations::detail::tolerance(tol, "tol");
  if (M.size() == 0) throw std::invalid_argument("Matrix must not be empty");
  bool bad = false;
  for (Eigen::Index r = 0; r < M.rows(); ++r)
    for (Eigen::Index c = 0; c < M.cols(); ++c) {
      const S d = std::abs(M(r, c) - M(c, r));
      if (!(d <= tol)) bad = true;  // also nan
    }
  if (corrected) *corrected = bad;
  if (!bad) return M;
  return symmetrize(M);
}

/// Whether all eigenvalues of a symmetric matrix exceed tol (only its lower triangle is read). tol finite and
/// >= 0 (tol = 0: strictly positive eigenvalues), else std::invalid_argument; the matrix must be square.
template <class D>
bool is_positive_definite(const Eigen::MatrixBase<D>& M, typename D::Scalar tol = typename D::Scalar(1e-12)) {
  using S = typename D::Scalar;
  detail::check_square(M);
  more_transformations::detail::tolerance(tol, "tol");
  if (M.size() == 0) return true;
  const Eigen::Matrix<S, D::RowsAtCompileTime, D::ColsAtCompileTime> A = M;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<S, D::RowsAtCompileTime, D::ColsAtCompileTime>> es(
      A, Eigen::EigenvaluesOnly);
  for (Eigen::Index i = 0; i < es.eigenvalues().size(); ++i)
    if (!(es.eigenvalues()(i) > tol)) return false;
  return true;
}

/// Throws std::invalid_argument("<name> is not positive definite") unless M is positive definite (tol 1e-12).
template <class D>
void assert_positive_definite(const Eigen::MatrixBase<D>& M, const std::string& name = "Matrix") {
  if (!is_positive_definite(M)) throw std::invalid_argument(name + " is not positive definite");
}

/// The inverse, or the pseudo-inverse with cut-off rcond max(s) of the singular values if M has an exactly zero pivot
/// in its LU factorisation with partial pivoting (the criterion of LAPACK's getrf, which numpy.linalg.inv follows).
/// rcond must be finite and >= 0 (0 keeps every singular value), else std::invalid_argument. Throws std::domain_error
/// (numpy's LinAlgError) if the SVD of a singular matrix fails or is not finite. Its default is 1e-12 in double and, as a tolerance tied to the
/// rounding of binary64, scaled by eps(S) / eps(double) (5.4e-4 in float).
template <class D>
typename D::PlainObject safe_inverse(const Eigen::MatrixBase<D>& M,
                                     typename D::Scalar rcond = more_transformations::detail::rounding_tol<typename D::Scalar>(1e-12)) {
  using S = typename D::Scalar;
  using Plain = typename D::PlainObject;
  more_transformations::detail::tolerance(rcond, "rcond");
  detail::check_square(M);
  const Plain A = M;
  if (A.rows() == 0) return A;  // the inverse of the empty matrix is the empty matrix (numpy.linalg.inv); Eigen's SVD cannot take it
  {
    const Eigen::PartialPivLU<Plain> lu(A);
    bool singular = false;
    for (Eigen::Index i = 0; i < A.rows(); ++i)
      if (lu.matrixLU()(i, i) == S(0)) singular = true;
    if (!singular) return lu.inverse();
  }
  // The SVD runs on a dynamic matrix: only the singular path pays the allocation, and GCC reports a false
  // maybe-uninitialized for the fixed-size solver.
  using Dyn = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  const Dyn B = A;
  Eigen::JacobiSVD<Dyn> svd(B, Eigen::ComputeFullU | Eigen::ComputeFullV);
  // numpy.linalg.pinv raises LinAlgError when the SVD fails (a nan or an infinity in M); so does this
  if (svd.info() != Eigen::Success || !svd.singularValues().allFinite() || !svd.matrixU().allFinite() ||
      !svd.matrixV().allFinite())
    throw std::domain_error("SVD did not converge");
  const Eigen::Matrix<S, Eigen::Dynamic, 1> s = svd.singularValues();
  S s_max = S(0);
  for (Eigen::Index i = 0; i < s.size(); ++i)
    if (s(i) > s_max) s_max = s(i);
  const S cutoff = rcond * s_max;
  Eigen::Matrix<S, Eigen::Dynamic, 1> inv_s(s.size());
  for (Eigen::Index i = 0; i < s.size(); ++i) inv_s(i) = s(i) > cutoff ? S(1) / s(i) : S(0);
  const Dyn pinv = svd.matrixV() * inv_s.asDiagonal() * svd.matrixU().transpose();
  Plain out = pinv;
  return out;
}

/// Covariance of a linearly transformed vector, T P T^T, symmetrised: (C + C^T) / 2 with C = T P T^T, so that
/// round-off cannot make it asymmetric (Sola et al. 2018, eqs. 54-55). P is n x n, T is m x n (a rotation, a
/// lever-arm map or a Jacobian); the result is m x m. Throws std::invalid_argument if P is not square or T does not
/// have n columns.
template <class DP, class DT>
Eigen::Matrix<typename DP::Scalar, DT::RowsAtCompileTime, DT::RowsAtCompileTime> transform_covariance(
    const Eigen::MatrixBase<DP>& P, const Eigen::MatrixBase<DT>& T) {
  using S = typename DP::Scalar;
  static_assert(std::is_same<S, typename DT::Scalar>::value, "P and T must have one scalar type");
  static_assert(static_cast<int>(DP::ColsAtCompileTime) == Eigen::Dynamic || static_cast<int>(DT::ColsAtCompileTime) == Eigen::Dynamic ||
                    static_cast<int>(DP::ColsAtCompileTime) == static_cast<int>(DT::ColsAtCompileTime),
                "T must have as many columns as P");
  detail::check_square(P);
  if (T.cols() != P.cols())
    throw std::invalid_argument("T must be a matrix with " + std::to_string(P.cols()) + " columns, got shape " +
                                std::to_string(T.rows()) + "x" + std::to_string(T.cols()));
  const Eigen::Matrix<S, DT::RowsAtCompileTime, DT::RowsAtCompileTime> C = T * P * T.transpose();
  Eigen::Matrix<S, DT::RowsAtCompileTime, DT::RowsAtCompileTime> out = S(0.5) * (C + C.transpose());
  return out;
}

}  // namespace more_transformations::linalg
