#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/rigid_body.hpp"
#include "vectors.hpp"

namespace rigid_body = more_transformations::rigid_body;
using more_transformations::Vec3;
using more_transformations::Vec6;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"transfer_velocity", [](const A& a) { return out(rigid_body::transfer_velocity(a.x(0), a.x(1), a.x(2))); }},
      {"transfer_acceleration",
       [](const A& a) { return out(rigid_body::transfer_acceleration(a.x(0), a.x(1), a.x(2), a.x(3))); }},
      {"transfer_twist", [](const A& a) { return out(rigid_body::transfer_twist(a.x(0), a.x(1))); }},
      {"transfer_wrench", [](const A& a) { return out(rigid_body::transfer_wrench(a.x(0), a.x(1))); }},
  };
}

template <class S>
class RigidBody : public ::testing::Test {};
TYPED_TEST_SUITE(RigidBody, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

}  // namespace

TYPED_TEST(RigidBody, AgreeWithPython) { mt_test::run_vectors<TypeParam>("rigid_body", table<TypeParam>()); }

TYPED_TEST(RigidBody, DocumentedExamples) {
  using S = TypeParam;
  const Vec3<S> z = Vec3<S>::Zero(), w(S(0), S(0), S(2)), r(S(3), S(0), S(0));
  EXPECT_EQ(rigid_body::transfer_velocity(z, w, r), Vec3<S>(S(0), S(6), S(0)));
  EXPECT_EQ(rigid_body::transfer_acceleration(z, w, z, r), Vec3<S>(S(-12), S(0), S(0)));  // centripetal -omega^2 r
  Vec6<S> nu;
  nu << S(0), S(0), S(0), S(0), S(0), S(2);
  Vec6<S> twist;
  twist << S(0), S(6), S(0), S(0), S(0), S(2);
  EXPECT_EQ(rigid_body::transfer_twist(nu, r), twist);
  Vec6<S> tau, wrench;
  tau << S(0), S(10), S(0), S(0), S(0), S(0);
  wrench << S(0), S(10), S(0), S(0), S(0), S(-30);
  EXPECT_EQ(rigid_body::transfer_wrench(tau, r), wrench);
}

TYPED_TEST(RigidBody, PowerIsInvariantAndTheTwistIsTheVelocityTransfer) {
  using S = TypeParam;
  Vec6<S> nu, tau;
  nu << S(1), S(-2), S(0.5), S(0.3), S(-0.7), S(1.1);
  tau << S(2), S(1), S(-3), S(0.4), S(0.9), S(-0.2);
  const Vec3<S> r(S(0.8), S(-1.5), S(0.3));
  const Vec6<S> np = rigid_body::transfer_twist(nu, r), tp = rigid_body::transfer_wrench(tau, r);
  EXPECT_NEAR(np.dot(tp), nu.dot(tau), S(100) * eps<S>());
  const Vec3<S> v = rigid_body::transfer_velocity(Vec3<S>(nu.template head<3>()), Vec3<S>(nu.template tail<3>()), r);
  EXPECT_TRUE(Vec3<S>(np.template head<3>()).isApprox(v, S(10) * eps<S>()));
  EXPECT_EQ(Vec3<S>(np.template tail<3>()), Vec3<S>(nu.template tail<3>()));
  EXPECT_EQ(Vec3<S>(tp.template head<3>()), Vec3<S>(tau.template head<3>()));
}

TYPED_TEST(RigidBody, WrongSizesThrow) {
  using S = TypeParam;
  using Dyn = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  EXPECT_THROW(rigid_body::transfer_velocity(Dyn::Ones(2).eval(), Vec3<S>::Zero().eval(), Vec3<S>::Zero().eval()),
               std::invalid_argument);
  EXPECT_THROW(rigid_body::transfer_twist(Dyn::Ones(3).eval(), Vec3<S>::Zero().eval()), std::invalid_argument);
  EXPECT_THROW(rigid_body::transfer_wrench(Vec6<S>::Zero().eval(), Dyn::Ones(6).eval()), std::invalid_argument);
}
