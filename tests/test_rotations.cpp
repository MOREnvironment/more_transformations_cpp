#include <cmath>
#include <limits>
#include <optional>

#include <gtest/gtest.h>

#include "more_transformations/rotations.hpp"
#include "vectors.hpp"

namespace rotations = more_transformations::rotations;
using more_transformations::Mat3;
using more_transformations::Vec3;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"Rx", [](const A& a) { return out(rotations::Rx(a.s(0))); }},
      {"Ry", [](const A& a) { return out(rotations::Ry(a.s(0))); }},
      {"Rz", [](const A& a) { return out(rotations::Rz(a.s(0))); }},
      {"skew", [](const A& a) { return out(rotations::skew(a.template v<3>(0))); }},
      {"vex", [](const A& a) { return out(rotations::vex(a.template m<3, 3>(0), S(a.num("tol", 1e-9)))); }},
      {"H_matrix", [](const A& a) { return out(rotations::H_matrix(a.template v<3>(0))); }},
      {"from_rotation_vector", [](const A& a) { return out(rotations::from_rotation_vector(a.template v<3>(0))); }},
      {"to_rotation_vector", [](const A& a) { return out(rotations::to_rotation_vector(a.template m<3, 3>(0))); }},
      {"angle_axis",
       [](const A& a) {
         const auto r = rotations::angle_axis(a.template m<3, 3>(0));
         return out(r.theta, r.axis);
       }},
      {"normalize",
       [](const A& a) {
         std::optional<long> step;
         if (a.has("step")) step.emplace(static_cast<long>(a.num("step", 0)));
         return out(rotations::normalize(a.template m<3, 3>(0), step, static_cast<long>(a.num("every", 50)),
                                         S(a.num("tol", 1e-6))));
       }},
  };
}

template <class S>
class Rotations : public ::testing::Test {};
TYPED_TEST_SUITE(Rotations, mt_test::Scalars, mt_test::ScalarNames);

TYPED_TEST(Rotations, AgreeWithPython) { mt_test::run_vectors<TypeParam>("rotations", table<TypeParam>()); }

TYPED_TEST(Rotations, SkewIsTheCrossProductAndVexInvertsIt) {
  using S = TypeParam;
  const Vec3<S> a(S(1), S(2), S(3)), b(S(-4), S(5), S(0.5));
  EXPECT_TRUE((rotations::skew(a) * b).isApprox(a.cross(b)));
  EXPECT_EQ(rotations::vex(rotations::skew(a)), a);
  EXPECT_THROW(rotations::vex(Mat3<S>::Identity()), std::invalid_argument);
  EXPECT_THROW(rotations::vex(rotations::skew(a), std::numeric_limits<S>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(rotations::vex(rotations::skew(a), S(-1)), std::invalid_argument);  // the 1.0 tol rule: finite and >= 0
  EXPECT_NO_THROW(rotations::vex(rotations::skew(a), S(0)));
}

TYPED_TEST(Rotations, ElementaryRotationsAreOrthogonal) {
  using S = TypeParam;
  for (const Mat3<S>& R : {rotations::Rx(S(0.3)), rotations::Ry(S(-1.2)), rotations::Rz(S(2.0))}) {
    EXPECT_TRUE((R * R.transpose()).isApprox(Mat3<S>::Identity()));
    EXPECT_NEAR(R.determinant(), S(1), S(10) * std::numeric_limits<S>::epsilon());
  }
  const Vec3<S> east = rotations::Rz(more_transformations::detail::pi<S>() / S(2)) * Vec3<S>::UnitX();
  EXPECT_LT((east - Vec3<S>::UnitY()).norm(), S(4) * std::numeric_limits<S>::epsilon());  // x north turns east
}

TYPED_TEST(Rotations, ExponentialAndLogarithmRoundTrip) {
  using S = TypeParam;
  for (const Vec3<S>& w : {Vec3<S>(S(0.1), S(-0.2), S(0.3)), Vec3<S>(S(0), S(2), S(0.5)), Vec3<S>(S(1e-14), S(0), S(0)),
                           Vec3<S>(S(0), S(0), S(3.1))}) {
    const Mat3<S> R = rotations::from_rotation_vector(w);
    EXPECT_TRUE((R.transpose() * R).isApprox(Mat3<S>::Identity(), S(10) * std::numeric_limits<S>::epsilon()));
    EXPECT_LE((rotations::to_rotation_vector(R) - w).norm(), S(20) * std::numeric_limits<S>::epsilon());
  }
  const auto aa = rotations::angle_axis(Mat3<S>::Identity());
  EXPECT_EQ(aa.theta, S(0));
  EXPECT_EQ(aa.axis, Vec3<S>::UnitX());
}

TYPED_TEST(Rotations, NormalizeProjectsOntoSO3AndChecksItsOptions) {
  using S = TypeParam;
  const Mat3<S> R = rotations::Rz(S(0.3)) * rotations::Ry(S(0.2)) * rotations::Rx(S(0.1));
  EXPECT_TRUE(rotations::normalize(Mat3<S>(R * S(1.001)), 0L).isApprox(R, S(1e-5)));
  Mat3<S> reflection = Mat3<S>::Identity();
  reflection(2, 2) = S(-1);
  EXPECT_GT(rotations::normalize(reflection, 0L).determinant(), S(0));
  EXPECT_THROW(rotations::normalize(R, -1L), std::invalid_argument);
  EXPECT_THROW(rotations::normalize(R, std::nullopt, 50, S(-1e-6)), std::invalid_argument);
  EXPECT_THROW(rotations::normalize(R, std::nullopt, 0), std::invalid_argument);
  EXPECT_THROW(rotations::normalize(R, std::nullopt, 50, std::numeric_limits<S>::infinity()), std::invalid_argument);
}

TYPED_TEST(Rotations, NormalizeRefusesAFailedDecompositionButPropagatesNanWithoutOne) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  // numpy.linalg.svd raises LinAlgError: the SVD runs for step % every == 0 or a drifted matrix
  EXPECT_THROW(rotations::normalize(Mat3<S>::Constant(nan).eval(), 0L), std::domain_error);
  EXPECT_THROW(rotations::normalize(Mat3<S>::Constant(inf).eval(), 0L), std::domain_error);
  EXPECT_THROW(rotations::normalize(Mat3<S>::Constant(inf).eval()), std::domain_error);
  Mat3<S> one_entry = Mat3<S>::Identity();
  one_entry(0, 0) = nan;
  EXPECT_THROW(rotations::normalize(one_entry, 0L), std::domain_error);
  // no SVD is run, as in Python: nan goes through
  EXPECT_TRUE(rotations::normalize(Mat3<S>::Constant(nan).eval()).array().isNaN().all());
  EXPECT_TRUE(rotations::normalize(one_entry).array().isNaN().any());
}

TEST(RotationsDynamic, WrongSizesThrow) {
  EXPECT_THROW(rotations::skew(Eigen::VectorXd::Ones(2)), std::invalid_argument);
  EXPECT_THROW(rotations::from_rotation_vector(Eigen::VectorXd::Ones(4)), std::invalid_argument);
  EXPECT_THROW(rotations::vex(Eigen::MatrixXd::Zero(2, 3)), std::invalid_argument);
  EXPECT_NO_THROW(rotations::skew(Eigen::RowVector3d(1.0, 2.0, 3.0)));
}

}  // namespace
