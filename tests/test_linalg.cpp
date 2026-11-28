#include <cmath>
#include <cstdlib>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/linalg.hpp"
#include "vectors.hpp"

namespace linalg = more_transformations::linalg;
using more_transformations::Mat3;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"symmetrize", [](const A& a) { return out(linalg::symmetrize(a.square(0))); }},
      {"is_symmetric", [](const A& a) { return out(S(linalg::is_symmetric(a.square(0), S(a.num("tol", 1e-10))))); }},
      {"ensure_symmetric", [](const A& a) { return out(linalg::ensure_symmetric(a.square(0), S(a.num("tol", 1e-10)))); }},
      {"is_positive_definite",
       [](const A& a) { return out(S(linalg::is_positive_definite(a.square(0), S(a.num("tol", 1e-12))))); }},
      {"assert_positive_definite",
       [](const A& a) {
         linalg::assert_positive_definite(a.square(0));
         return out(S(1));
       }},
      {"safe_inverse",
       [](const A& a) {
         return out(a.has("rcond") ? linalg::safe_inverse(a.square(0), S(a.num("rcond", 0)))
                                   : linalg::safe_inverse(a.square(0)));
       }},
      {"transform_covariance",
       [](const A& a) {
         const auto P = a.square(0);
         const auto n = static_cast<std::size_t>(P.rows());
         return out(linalg::transform_covariance(P, a.dyn(1, static_cast<Eigen::Index>(a.n(1) / n))));
       }},
  };
}

template <class S>
class LinAlg : public ::testing::Test {};
TYPED_TEST_SUITE(LinAlg, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

}  // namespace

TYPED_TEST(LinAlg, AgreeWithPython) {
  // the committed row with rcond = -1 is a Python 1.0.0 value; since 1.0.1 a negative rcond is refused
  const auto negative_rcond = [](const mt_test::Row& row) {
    return row.function == "safe_inverse" && row.options.count("rcond") && std::strtod(row.options.at("rcond").c_str(), nullptr) < 0.0;
  };
  mt_test::run_vectors<TypeParam>("linalg", table<TypeParam>(), {}, negative_rcond);
}

TYPED_TEST(LinAlg, SymmetrizeIsTheMeanWithTheTranspose) {
  using S = TypeParam;
  Mat3<S> M;
  M << S(1), S(2), S(3), S(0), S(1), S(4), S(5), S(6), S(1);
  const Mat3<S> s = linalg::symmetrize(M);
  EXPECT_EQ(s, s.transpose());
  EXPECT_EQ(s(0, 1), S(1));
  Mat3<S> copy = M;
  linalg::symmetrize_in_place(copy);
  EXPECT_EQ(copy, s);
  EXPECT_THROW(linalg::symmetrize(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(2, 3).eval()), std::invalid_argument);
}

TYPED_TEST(LinAlg, ToleranceMustBeFiniteAndNotNegative) {
  using S = TypeParam;
  const Mat3<S> I = Mat3<S>::Identity();
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  for (S tol : {S(-1), nan, inf, -inf}) {
    EXPECT_THROW(linalg::is_symmetric(I, tol), std::invalid_argument);
    EXPECT_THROW(linalg::ensure_symmetric(I, tol), std::invalid_argument);
    EXPECT_THROW(linalg::is_positive_definite(I, tol), std::invalid_argument);
  }
  EXPECT_TRUE(linalg::is_symmetric(I, S(0)));
  EXPECT_TRUE(linalg::is_positive_definite(I, S(0)));
  EXPECT_FALSE(linalg::is_positive_definite(I, S(1)));  // eigenvalue 1 is not greater than tol 1
  EXPECT_THROW(linalg::safe_inverse(I, nan), std::invalid_argument);
  EXPECT_THROW(linalg::safe_inverse(I, S(-1)), std::invalid_argument);  // rcond: finite and >= 0
}

TYPED_TEST(LinAlg, EnsureSymmetricReportsTheCorrection) {
  using S = TypeParam;
  Mat3<S> M = Mat3<S>::Identity();
  bool corrected = true;
  EXPECT_EQ(linalg::ensure_symmetric(M, S(1e-10), &corrected), M);
  EXPECT_FALSE(corrected);
  M(0, 1) = S(2);
  const Mat3<S> s = linalg::ensure_symmetric(M, S(1e-10), &corrected);
  EXPECT_TRUE(corrected);
  EXPECT_EQ(s(0, 1), S(1));
  EXPECT_EQ(s(1, 0), S(1));
  M(0, 1) = std::numeric_limits<S>::quiet_NaN();  // a nan asymmetry counts as above tol
  linalg::ensure_symmetric(M, S(1e-10), &corrected);
  EXPECT_TRUE(corrected);
  EXPECT_THROW(linalg::ensure_symmetric(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>(0, 0).eval()), std::invalid_argument);
}

TYPED_TEST(LinAlg, PositiveDefiniteness) {
  using S = TypeParam;
  EXPECT_TRUE(linalg::is_positive_definite(Mat3<S>(S(2) * Mat3<S>::Identity())));
  EXPECT_FALSE(linalg::is_positive_definite(Mat3<S>(-Mat3<S>::Identity())));
  EXPECT_NO_THROW(linalg::assert_positive_definite(Mat3<S>::Identity()));
  EXPECT_THROW(linalg::assert_positive_definite(Mat3<S>::Zero(), "P"), std::invalid_argument);
  try {
    linalg::assert_positive_definite(Mat3<S>::Zero(), "P");
  } catch (const std::invalid_argument& e) {
    EXPECT_STREQ(e.what(), "P is not positive definite");
  }
  EXPECT_THROW(linalg::is_positive_definite(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(2, 3).eval()), std::invalid_argument);
}

TYPED_TEST(LinAlg, SafeInverseIsTheInverseOrThePseudoInverse) {
  using S = TypeParam;
  Mat3<S> M;
  M << S(2), S(0), S(1), S(0), S(3), S(0), S(1), S(0), S(4);
  EXPECT_TRUE((linalg::safe_inverse(M) * M).isApprox(Mat3<S>::Identity(), S(1e3) * eps<S>()));
  Mat3<S> singular = Mat3<S>::Ones();
  const Mat3<S> p = linalg::safe_inverse(singular);  // pinv of the all-ones matrix is ones / 9
  EXPECT_TRUE(p.isApprox(Mat3<S>::Ones() / S(9), S(1e3) * eps<S>()));
  EXPECT_TRUE((singular * p * singular).isApprox(singular, S(1e3) * eps<S>()));
  EXPECT_THROW(linalg::safe_inverse(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(2, 3).eval()), std::invalid_argument);
}

TYPED_TEST(LinAlg, SafeInverseThrowsDomainErrorWhenTheSvdFailsOrIsNotFinite) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN();
  const S inf = std::numeric_limits<S>::infinity();
  Eigen::Matrix<S, 2, 2> a;
  a << S(0), nan, S(0), S(0);
  EXPECT_THROW(linalg::safe_inverse(a), std::domain_error);
  a << S(0), S(0), S(0), nan;
  EXPECT_THROW(linalg::safe_inverse(a), std::domain_error);
  a << S(0), inf, S(0), S(0);
  EXPECT_THROW(linalg::safe_inverse(a), std::domain_error);
}

TYPED_TEST(LinAlg, SafeInverseRefusesANegativeOrNonFiniteRcondAndAllowsZero) {
  using S = TypeParam;
  const Mat3<S> id = Mat3<S>::Identity();
  for (const S bad : {S(-1e-12), S(-1), std::numeric_limits<S>::quiet_NaN(), std::numeric_limits<S>::infinity(),
                      -std::numeric_limits<S>::infinity()})
    EXPECT_THROW(linalg::safe_inverse(id, bad), std::invalid_argument);
  Mat3<S> singular = Mat3<S>::Zero();
  singular(0, 0) = S(1);
  EXPECT_EQ(linalg::safe_inverse(singular, S(0)), singular);  // rcond = 0 keeps every singular value above 0
  EXPECT_TRUE(linalg::safe_inverse(Mat3<S>(Mat3<S>::Identity() * S(2)), S(0)).isApprox(id * S(0.5)));
}

TYPED_TEST(LinAlg, IsSymmetricRefusesAMatrixThatIsNotSquare) {
  using S = TypeParam;
  using Dyn = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  EXPECT_THROW(linalg::is_symmetric(Dyn::Ones(2, 3).eval()), std::invalid_argument);
  EXPECT_THROW(linalg::is_symmetric(Dyn::Ones(3, 2).eval()), std::invalid_argument);
  EXPECT_TRUE(linalg::is_symmetric(Dyn::Ones(3, 3).eval()));
}

TYPED_TEST(LinAlg, SafeInverseOfTheEmptyMatrixIsTheEmptyMatrix) {
  using S = TypeParam;
  using Dyn = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  const Dyn inverse = linalg::safe_inverse(Dyn(0, 0));
  EXPECT_EQ(inverse.rows(), 0);
  EXPECT_EQ(inverse.cols(), 0);
}

TYPED_TEST(LinAlg, TransformCovarianceIsSymmetricAndRotatesTheAxes) {
  using S = TypeParam;
  Eigen::Matrix<S, 2, 2> P, T;
  P << S(4), S(0), S(0), S(1);
  T << S(0), S(-1), S(1), S(0);
  const Eigen::Matrix<S, 2, 2> r = linalg::transform_covariance(P, T);
  EXPECT_EQ(r(0, 0), S(1));
  EXPECT_EQ(r(1, 1), S(4));
  EXPECT_EQ(r, r.transpose());
  Eigen::Matrix<S, 1, 3> row;
  row << S(1), S(1), S(1);
  const Eigen::Matrix<S, 1, 1> v = linalg::transform_covariance(Mat3<S>::Identity().eval(), row);  // 1 x 3 maps to a variance
  EXPECT_EQ(v(0, 0), S(3));
  EXPECT_THROW(linalg::transform_covariance(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Identity(2, 2).eval(),
                                            Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(2, 3).eval()),
               std::invalid_argument);
}
