#include <cmath>
#include <limits>
#include <optional>

#include <gtest/gtest.h>

#include "more_transformations/euler.hpp"
#include "vectors.hpp"

namespace euler = more_transformations::euler;
using more_transformations::Mat3;
using more_transformations::Vec3;
using more_transformations::Vec6;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"R_bn", [](const A& a) { return out(euler::R_bn(a.s(0), a.s(1), a.s(2))); }},
      {"R_nb", [](const A& a) { return out(euler::R_nb(a.s(0), a.s(1), a.s(2))); }},
      {"R_bn_row3", [](const A& a) { return out(euler::R_bn_row3(a.s(0), a.s(1))); }},
      {"from_R_bn",
       [](const A& a) {
         const auto e = euler::from_R_bn(a.template m<3, 3>(0));
         return out(e.phi, e.theta, e.psi);
       }},
      {"body_to_ned", [](const A& a) { return out(euler::body_to_ned(a.template v<3>(0), a.s(1), a.s(2), a.s(3))); }},
      {"ned_to_body", [](const A& a) { return out(euler::ned_to_body(a.template v<3>(0), a.s(1), a.s(2), a.s(3))); }},
      {"T_euler", [](const A& a) { return out(euler::T_euler(a.s(0), a.s(1))); }},
      {"T_euler_inv", [](const A& a) { return out(euler::T_euler_inv(a.s(0), a.s(1))); }},
      {"J_body_to_eta", [](const A& a) { return out(euler::J_body_to_eta(a.s(0), a.s(1), a.s(2))); }},
      {"J_eta_to_body", [](const A& a) { return out(euler::J_eta_to_body(a.s(0), a.s(1), a.s(2))); }},
      {"eta_dot", [](const A& a) { return out(euler::eta_dot(a.template v<6>(0), a.template v<6>(1))); }},
      {"nu_from_eta_dot", [](const A& a) { return out(euler::nu_from_eta_dot(a.template v<6>(0), a.template v<6>(1))); }},
      {"R_bn_dot", [](const A& a) { return out(euler::R_bn_dot(a.template v<6>(0), a.template v<6>(1))); }},
      {"integrate_R_bn",
       [](const A& a) {
         std::optional<long> step;
         if (a.has("step")) step.emplace(static_cast<long>(a.num("step", 0)));
         return out(euler::integrate_R_bn(a.template m<3, 3>(0), a.x(1), a.s(2), step));
       }},
      {"R_bn_jacobian",
       [](const A& a) { return out(euler::R_bn_jacobian(a.template v<3>(0), a.s(1), a.s(2), a.s(3))); }},
      {"R_nb_jacobian",
       [](const A& a) { return out(euler::R_nb_jacobian(a.template v<3>(0), a.s(1), a.s(2), a.s(3))); }},
      {"T_euler_jacobian", [](const A& a) { return out(euler::T_euler_jacobian(a.template v<3>(0), a.s(1), a.s(2))); }},
      {"relative_velocity",
       [](const A& a) {
         return out(euler::relative_velocity(a.template v<6>(0), a.template v<3>(1), a.s(2), a.s(3), a.s(4)));
       }},
  };
}

template <class S>
class Euler : public ::testing::Test {};
TYPED_TEST_SUITE(Euler, mt_test::Scalars, mt_test::ScalarNames);

TYPED_TEST(Euler, AgreeWithPython) { mt_test::run_vectors<TypeParam>("euler", table<TypeParam>()); }

TYPED_TEST(Euler, RbnIsTheProductOfTheElementaryRotations) {
  using S = TypeParam;
  namespace rotations = more_transformations::rotations;
  const Mat3<S> R = rotations::Rz(S(0.3)) * rotations::Ry(S(0.2)) * rotations::Rx(S(0.1));
  EXPECT_TRUE(R.isApprox(euler::R_bn(S(0.1), S(0.2), S(0.3))));
}

TYPED_TEST(Euler, YawNinetyDegreesTurnsNorthIntoBodyMinusY) {
  using S = TypeParam;
  const S pi = more_transformations::detail::pi<S>();
  const Mat3<S> R = euler::R_bn(S(0), S(0), pi / S(2));
  EXPECT_TRUE((R * Vec3<S>::UnitX()).isApprox(Vec3<S>::UnitY()));
  EXPECT_TRUE(euler::ned_to_body(Vec3<S>::UnitX(), S(0), S(0), pi / S(2)).isApprox(Vec3<S>(S(0), S(-1), S(0))));
  EXPECT_EQ(euler::R_nb(S(0), S(0), pi / S(2)), R.transpose());
}

TYPED_TEST(Euler, ExtractionIsFiniteAtTheGimbalAndForAnOvershootingEntry) {
  using S = TypeParam;
  const S pi = more_transformations::detail::pi<S>();
  Mat3<S> R = euler::R_bn(S(0.1), pi / S(2), S(0.2));
  R(2, 0) = S(-1) - std::numeric_limits<S>::epsilon();  // an asin form would give nan here
  const auto e = euler::from_R_bn(R);
  EXPECT_TRUE(std::isfinite(e.theta));
  EXPECT_NEAR(e.theta, pi / S(2), S(1e-6));
  const S psi = euler::from_R_bn(euler::R_bn(S(0), S(0.3), -pi)).psi;
  if (std::is_same<S, double>::value) {
    EXPECT_EQ(psi, pi);  // sin(-pi) rounds to -1.2e-16: atan2 gives -pi, wrapped to +pi
  } else {
    EXPECT_NEAR(psi, pi, S(4) * std::numeric_limits<S>::epsilon());  // sin(-pi_f) = +8.7e-8: just below pi
  }
  for (const S sign : {S(1), S(-1)}) {
    const Mat3<S> G = euler::R_bn(S(0.1), sign * pi / S(2), S(0.2));
    const auto g = euler::from_R_bn(G);
    EXPECT_LT((euler::R_bn(g.phi, g.theta, g.psi) - G).cwiseAbs().maxCoeff(), S(4) * euler::detail::gimbal_tol<S>());
  }
}

TYPED_TEST(Euler, KinematicMatricesAreInverseAndTheRatesRoundTrip) {
  using S = TypeParam;
  Vec6<S> eta, nu;
  eta << S(1), S(2), S(3), S(0.1), S(-0.2), S(1.3);
  nu << S(1), S(-0.5), S(0.2), S(0.1), S(0.2), S(-0.3);
  EXPECT_TRUE((euler::J_eta_to_body(eta(3), eta(4), eta(5)) * euler::J_body_to_eta(eta(3), eta(4), eta(5)))
                  .isApprox(Eigen::Matrix<S, 6, 6>::Identity(), S(1e-5)));
  EXPECT_TRUE(euler::nu_from_eta_dot(eta, euler::eta_dot(eta, nu)).isApprox(nu, S(1e-5)));
  EXPECT_TRUE(euler::T_euler(S(0.3), more_transformations::detail::pi<S>() / S(2)).allFinite());
}

TYPED_TEST(Euler, JacobiansMatchCentralDifferences) {
  using S = TypeParam;
  if (std::is_same<S, float>::value) GTEST_SKIP() << "central differences need double precision";
  const Vec3<S> v(S(1), S(-2), S(0.5)), w(S(0.3), S(-0.1), S(0.7)), ang(S(0.4), S(-0.6), S(1.1));
  const S h = S(1e-6);
  Mat3<S> JR, JN, JT;
  for (int k = 0; k < 3; ++k) {
    const Vec3<S> p = ang + h * Vec3<S>::Unit(k), m = ang - h * Vec3<S>::Unit(k);
    JR.col(k) = (euler::body_to_ned(v, p(0), p(1), p(2)) - euler::body_to_ned(v, m(0), m(1), m(2))) / (S(2) * h);
    JN.col(k) = (euler::ned_to_body(v, p(0), p(1), p(2)) - euler::ned_to_body(v, m(0), m(1), m(2))) / (S(2) * h);
    JT.col(k) = (euler::T_euler(p(0), p(1)) * w - euler::T_euler(m(0), m(1)) * w) / (S(2) * h);
  }
  EXPECT_LT((euler::R_bn_jacobian(v, ang(0), ang(1), ang(2)) - JR).cwiseAbs().maxCoeff(), S(1e-8));
  EXPECT_LT((euler::R_nb_jacobian(v, ang(0), ang(1), ang(2)) - JN).cwiseAbs().maxCoeff(), S(1e-8));
  EXPECT_LT((euler::T_euler_jacobian(w, ang(0), ang(1)) - JT).cwiseAbs().maxCoeff(), S(1e-8));
}

TYPED_TEST(Euler, IntegrationKeepsARotationAndTakesARateOrATwist) {
  using S = TypeParam;
  const Mat3<S> R0 = euler::R_bn(S(0.1), S(0.2), S(0.3));
  Vec6<S> nu;
  nu << S(0), S(0), S(0), S(0.1), S(0.2), S(0.3);
  const Mat3<S> R6 = euler::integrate_R_bn(R0, nu, S(0.01));
  const Mat3<S> R3 = euler::integrate_R_bn(R0, Vec3<S>(nu.template tail<3>()), S(0.01));
  EXPECT_EQ(R6, R3);
  EXPECT_TRUE((R6 * R6.transpose()).isApprox(Mat3<S>::Identity()));
  EXPECT_THROW(euler::integrate_R_bn(R0, Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(2), S(0.01)), std::invalid_argument);
}

TYPED_TEST(Euler, IntegrationRefusesAFailedNormalisation) {
  using S = TypeParam;
  const Mat3<S> R0 = euler::R_bn(S(0.1), S(0.2), S(0.3));
  const Vec3<S> omega(S(0.1), S(0.2), S(0.3));
  EXPECT_THROW(euler::integrate_R_bn(R0, omega, std::numeric_limits<S>::quiet_NaN(), 0L), std::domain_error);
}

}  // namespace
