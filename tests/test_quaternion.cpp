#include <cmath>

#include <gtest/gtest.h>

#include "more_transformations/euler.hpp"
#include "more_transformations/quaternion.hpp"
#include "vectors.hpp"

namespace quaternion = more_transformations::quaternion;
namespace euler = more_transformations::euler;
using more_transformations::Mat3;
using more_transformations::Quat;
using more_transformations::Vec3;
using more_transformations::Vec6;
using more_transformations::Vec7;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto q = [](const A& a, std::size_t i) { return a.template v<4>(i); };
  return {
      {"normalize", [q](const A& a) { return out(quaternion::normalize(q(a, 0))); }},
      {"conjugate", [q](const A& a) { return out(quaternion::conjugate(q(a, 0))); }},
      {"multiply", [q](const A& a) { return out(quaternion::multiply(q(a, 0), q(a, 1))); }},
      {"between_vectors",
       [](const A& a) { return out(quaternion::between_vectors(a.template v<3>(0), a.template v<3>(1))); }},
      {"R_bn", [q](const A& a) { return out(quaternion::R_bn(q(a, 0))); }},
      {"R_nb", [q](const A& a) { return out(quaternion::R_nb(q(a, 0))); }},
      {"from_R_bn", [](const A& a) { return out(quaternion::from_R_bn(a.template m<3, 3>(0))); }},
      {"from_euler", [](const A& a) { return out(quaternion::from_euler(a.s(0), a.s(1), a.s(2))); }},
      {"to_euler",
       [q](const A& a) {
         const auto e = quaternion::to_euler(q(a, 0));
         return out(e.phi, e.theta, e.psi);
       }},
      {"body_to_ned", [q](const A& a) { return out(quaternion::body_to_ned(a.template v<3>(0), q(a, 1))); }},
      {"ned_to_body", [q](const A& a) { return out(quaternion::ned_to_body(a.template v<3>(0), q(a, 1))); }},
      {"T_quat", [q](const A& a) { return out(quaternion::T_quat(q(a, 0))); }},
      {"q_dot", [q](const A& a) { return out(quaternion::q_dot(q(a, 0), a.template v<3>(1))); }},
      {"integrate", [q](const A& a) { return out(quaternion::integrate(q(a, 0), a.template v<3>(1), a.s(2))); }},
      {"from_rotation_vector", [](const A& a) { return out(quaternion::from_rotation_vector(a.template v<3>(0))); }},
      {"to_rotation_vector", [q](const A& a) { return out(quaternion::to_rotation_vector(q(a, 0))); }},
      {"from_double_gibbs", [](const A& a) { return out(quaternion::from_double_gibbs(a.template v<3>(0))); }},
      {"to_double_gibbs", [q](const A& a) { return out(quaternion::to_double_gibbs(q(a, 0))); }},
      {"slerp", [q](const A& a) { return out(quaternion::slerp(q(a, 0), q(a, 1), a.s(2))); }},
      {"mean",
       [](const A& a) {
         return out(a.count() == 1 ? quaternion::mean(a.template rows<4>(0))
                                   : quaternion::mean(a.template rows<4>(0), a.x(1)));
       }},
      {"J_body_to_eta", [q](const A& a) { return out(quaternion::J_body_to_eta(q(a, 0))); }},
      {"J_eta_to_body", [q](const A& a) { return out(quaternion::J_eta_to_body(q(a, 0))); }},
      {"eta_dot", [](const A& a) { return out(quaternion::eta_dot(a.x(0), a.template v<6>(1))); }},
      {"nu_from_eta_dot", [](const A& a) { return out(quaternion::nu_from_eta_dot(a.x(0), a.template v<7>(1))); }},
      {"normalization_feedback",
       [q](const A& a) {
         return out(quaternion::normalization_feedback(q(a, 0), a.template v<3>(1), S(a.num("gamma", 100.0))));
       }},
      {"to_xyzw", [q](const A& a) { return out(quaternion::to_xyzw(q(a, 0))); }},
      {"from_xyzw", [q](const A& a) { return out(quaternion::from_xyzw(q(a, 0))); }},
      {"angle_between", [q](const A& a) { return out(quaternion::angle_between(q(a, 0), q(a, 1))); }},
      {"error", [q](const A& a) { return out(quaternion::error(q(a, 0), q(a, 1))); }},
      {"omega_matrix", [](const A& a) { return out(quaternion::omega_matrix(a.template v<3>(0))); }},
  };
}

// The mean is an eigenvector: its accuracy is that of the eigen solver, eps / (eigenvalue gap).
template <class S>
std::map<std::string, double> tolerances() {
  return {{"mean", std::is_same<S, float>::value ? 1e-4 : 1e-10}};
}

template <class S>
class Quaternion : public ::testing::Test {};
TYPED_TEST_SUITE(Quaternion, mt_test::Scalars, mt_test::ScalarNames);

TYPED_TEST(Quaternion, AgreeWithPython) {
  mt_test::run_vectors<TypeParam>("quaternion", table<TypeParam>(), tolerances<TypeParam>());
}

TYPED_TEST(Quaternion, EulerRoundTripAndPitchNinety) {
  using S = TypeParam;
  const auto e = quaternion::to_euler(quaternion::from_euler(S(0.3), S(-0.2), S(2.5)));
  EXPECT_NEAR(e.phi, S(0.3), S(1e-5));
  EXPECT_NEAR(e.theta, S(-0.2), S(1e-5));
  EXPECT_NEAR(e.psi, S(2.5), S(1e-5));
  const S pi = more_transformations::detail::pi<S>();
  const auto g = quaternion::to_euler(quaternion::from_euler(S(0.1), pi / S(2), S(0.2)));
  EXPECT_TRUE(std::isfinite(g.theta));
  EXPECT_NEAR(g.theta, pi / S(2), S(1e-3));
  Quat<S> big = quaternion::from_euler(S(0.1), pi / S(2), S(0.2)) * (S(1) + S(1e-7));  // a norm above 1
  EXPECT_TRUE(std::isfinite(quaternion::to_euler(big).theta));
}

TYPED_TEST(Quaternion, ToEulerRejectsAZeroNormQuaternion) {
  using S = TypeParam;
  EXPECT_THROW(quaternion::to_euler(Quat<S>::Zero().eval()), std::invalid_argument);
  EXPECT_THROW(quaternion::to_euler(Quat<S>(S(1e-16), S(0), S(0), S(0))), std::invalid_argument);
  EXPECT_NO_THROW(quaternion::to_euler(Quat<S>(S(1e-14), S(0), S(0), S(0))));
}

TYPED_TEST(Quaternion, RosOrderAndEigenAdapters) {
  using S = TypeParam;
  const Quat<S> q = quaternion::normalize(Quat<S>(S(0.9), S(0.1), S(-0.3), S(0.2)));
  EXPECT_EQ(quaternion::to_xyzw(q), more_transformations::Vec4<S>(q(1), q(2), q(3), q(0)));
  EXPECT_EQ(quaternion::from_xyzw(quaternion::to_xyzw(q)), q);
  struct Msg {
    double x = 0, y = 0, z = 0, w = 0;
  } msg;
  quaternion::to_xyzw(q, msg);
  EXPECT_EQ(msg.w, static_cast<double>(q(0)));
  EXPECT_EQ(msg.x, static_cast<double>(q(1)));
  EXPECT_EQ(quaternion::from_xyzw(msg).template cast<S>(), q);
  const auto qe = quaternion::to_eigen(q);
  EXPECT_EQ(qe.w(), q(0));
  EXPECT_EQ(qe.x(), q(1));
  EXPECT_TRUE(qe.toRotationMatrix().isApprox(quaternion::R_bn(q)));
  EXPECT_EQ(quaternion::from_eigen(qe), q);
}

TYPED_TEST(Quaternion, ProductConjugateAndErrors) {
  using S = TypeParam;
  const Quat<S> q = quaternion::normalize(Quat<S>(S(0.9), S(0.1), S(-0.3), S(0.2)));
  EXPECT_TRUE(quaternion::multiply(q, quaternion::conjugate(q)).isApprox(Quat<S>(S(1), S(0), S(0), S(0))));
  EXPECT_THROW(quaternion::normalize(Quat<S>::Zero()), std::invalid_argument);
  EXPECT_THROW(quaternion::R_bn(Quat<S>::Zero()), std::invalid_argument);
  EXPECT_THROW(quaternion::between_vectors(Vec3<S>::Zero(), Vec3<S>::UnitX()), std::invalid_argument);
  EXPECT_THROW(quaternion::normalization_feedback(q, Vec3<S>::Zero(), std::numeric_limits<S>::infinity()),
               std::invalid_argument);
  Eigen::Matrix<S, 2, 4> two;
  two << S(1), S(0), S(0), S(0), S(0), S(0), S(0), S(0);
  EXPECT_THROW(quaternion::mean(two), std::domain_error);
  EXPECT_THROW(quaternion::mean(Eigen::Matrix<S, Eigen::Dynamic, 4>(0, 4)), std::invalid_argument);
}

TYPED_TEST(Quaternion, SlerpEndpointsAndShorterArc) {
  using S = TypeParam;
  const Quat<S> q0 = quaternion::from_rotation_vector(Vec3<S>(S(0.3), S(-0.2), S(0.5)));
  const Quat<S> q1 = quaternion::from_rotation_vector(Vec3<S>(S(-0.4), S(0.1), S(0.9)));
  const S tol = S(10) * std::numeric_limits<S>::epsilon();
  EXPECT_LT((quaternion::slerp(q0, q1, S(0)) - q0).norm(), tol);
  EXPECT_LT((quaternion::slerp(q0, q1, S(1)) - q1).norm(), tol);
  EXPECT_LT((quaternion::slerp(q0, Quat<S>(-q1), S(1)) - q1).norm(), tol);
  EXPECT_LT((quaternion::slerp(q0, q0, S(3)) - q0).norm(), tol);
}

TYPED_TEST(Quaternion, KinematicPairIsAPseudoInverse) {
  using S = TypeParam;
  const Quat<S> q = quaternion::normalize(Quat<S>(S(0.9), S(0.1), S(-0.3), S(0.2)));
  Vec7<S> eta;
  eta << S(1), S(2), S(3), q;
  Vec6<S> nu;
  nu << S(1), S(-0.5), S(0.2), S(0.1), S(0.2), S(-0.3);
  EXPECT_TRUE(quaternion::nu_from_eta_dot(eta, quaternion::eta_dot(eta, nu)).isApprox(nu, S(1e-5)));
  EXPECT_EQ(quaternion::eta_dot(q, nu), quaternion::eta_dot(eta, nu));
  EXPECT_TRUE((quaternion::J_eta_to_body(q) * quaternion::J_body_to_eta(q)).isApprox(Eigen::Matrix<S, 6, 6>::Identity(), S(1e-5)));
}

}  // namespace
