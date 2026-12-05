#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/angles.hpp"
#include "vectors.hpp"

namespace angles = more_transformations::angles;
using more_transformations::Frame;
using more_transformations::Unit;
using more_transformations::Wrap;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"ssa", [](const A& a) { return out(angles::ssa(a.s(0), a.unit())); }},
      {"wrap_0_2pi", [](const A& a) { return out(angles::wrap_0_2pi(a.s(0), a.unit())); }},
      {"unwrap", [](const A& a) { return out(angles::unwrap(a.s(0), a.s(1), a.unit())); }},
      {"unwrap_sequence", [](const A& a) { return out(angles::unwrap_sequence(a.x(0), a.unit())); }},
      {"circular_mean",
       [](const A& a) {
         return out(a.count() == 1 ? angles::circular_mean(a.x(0)) : angles::circular_mean(a.x(0), a.x(1)));
       }},
      {"course_of", [](const A& a) { return out(angles::course_of(a.x(0), a.frame(), a.wrap())); }},
      {"bearing_and_range",
       [](const A& a) {
         const auto r = angles::bearing_and_range(a.x(0), a.x(1), a.frame(), a.wrap());
         return out(r.bearing, r.range);
       }},
      {"flow_angles",
       [](const A& a) {
         const auto r = angles::flow_angles(a.template v<3>(0));
         return out(r.speed, r.alpha, r.beta);
       }},
      {"from_flow_angles", [](const A& a) { return out(angles::from_flow_angles(a.s(0), a.s(1), a.s(2))); }},
      {"azimuth_elevation",
       [](const A& a) {
         const auto r = angles::azimuth_elevation(a.template v<3>(0), a.frame());
         return out(r.azimuth, r.elevation, r.range);
       }},
      {"from_azimuth_elevation",
       [](const A& a) { return out(angles::from_azimuth_elevation(a.s(0), a.s(1), a.s(2), a.frame())); }},
      {"path_error",
       [](const A& a) {
         if (a.n(0) == 2) {
           const auto r = angles::path_error(a.template v<2>(0), a.template v<2>(1), a.template v<2>(2), a.frame());
           return out(r.along, r.cross);
         }
         const auto r = angles::path_error(a.template v<3>(0), a.template v<3>(1), a.template v<3>(2), a.frame());
         return out(r.along, r.cross, r.vertical);
       }},
      {"destination",
       [](const A& a) {
         if (a.n(0) == 2) return out(angles::destination(a.template v<2>(0), a.s(1), a.s(2), a.frame()));
         return out(angles::destination(a.template v<3>(0), a.s(1), a.s(2), a.frame()));
       }},
  };
}

template <class S>
class Angles : public ::testing::Test {};
TYPED_TEST_SUITE(Angles, mt_test::Scalars, mt_test::ScalarNames);

TYPED_TEST(Angles, AgreeWithPython) { mt_test::run_vectors<TypeParam>("angles", table<TypeParam>()); }

TYPED_TEST(Angles, SsaIncludesPiAndExcludesMinusPi) {
  using S = TypeParam;
  const S pi = more_transformations::detail::pi<S>();
  EXPECT_EQ(angles::ssa(pi), pi);
  EXPECT_EQ(angles::ssa(-pi), pi);
  EXPECT_EQ(angles::ssa(S(-180), Unit::deg), S(180));
  EXPECT_EQ(angles::ssa(S(190), Unit::deg), S(-170));
  EXPECT_EQ(angles::ssa(S(1e-17)), S(1e-17));
  EXPECT_TRUE(std::signbit(angles::ssa(S(-0.0))));
  EXPECT_TRUE(std::isnan(angles::ssa(std::numeric_limits<S>::infinity())));
}

TYPED_TEST(Angles, UnwrapSequenceRemovesJumpsAndKeepsTheFirstSample) {
  using S = TypeParam;
  using VX = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  const S pi = more_transformations::detail::pi<S>();
  VX x(3);
  x << S(170), S(-170), S(-160);
  VX u = angles::unwrap_sequence(x, Unit::deg);
  EXPECT_EQ(u(0), S(170));
  EXPECT_EQ(u(1), S(190));
  EXPECT_EQ(u(2), S(200));
  // a long wrapped ramp becomes the ramp, and every step of the result is within half a turn
  VX ramp(200), wrapped(200);
  for (int k = 0; k < 200; ++k) {
    ramp(k) = S(0.9) * S(k);
    wrapped(k) = angles::ssa(ramp(k));
  }
  u = angles::unwrap_sequence(wrapped);
  EXPECT_LT((u - ramp).cwiseAbs().maxCoeff(), S(2e-4));
  for (int k = 1; k < 200; ++k) EXPECT_LE(std::abs(u(k) - u(k - 1)), pi);
  // a one-sample and an empty sequence; a row vector is accepted; a matrix is refused
  EXPECT_EQ(angles::unwrap_sequence(VX::Constant(1, S(4))).size(), 1);
  EXPECT_EQ(angles::unwrap_sequence(VX::Constant(1, S(4)))(0), S(4));
  EXPECT_EQ(angles::unwrap_sequence(VX(0)).size(), 0);
  // the first sample is returned as it is, the sign of a zero too (Python keeps out[0] = x[0])
  VX z(2);
  z << S(-0.0), S(1);
  EXPECT_TRUE(std::signbit(angles::unwrap_sequence(z)(0)));
  EXPECT_TRUE(std::signbit(angles::unwrap_sequence(VX::Constant(1, S(-0.0)))(0)));
  Eigen::Matrix<S, 1, Eigen::Dynamic> row(2);
  row << S(170), S(-170);
  EXPECT_EQ(angles::unwrap_sequence(row, Unit::deg)(1), S(190));
  EXPECT_THROW(angles::unwrap_sequence(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(2, 2).eval()),
               std::invalid_argument);
}

TYPED_TEST(Angles, UnwrapSequenceStepOfMinusPiCountsAsPlusPi) {
  using S = TypeParam;
  using VX = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  const S pi = more_transformations::detail::pi<S>();
  VX x(2);
  x << S(0), -pi;  // numpy.unwrap keeps -pi; the package wrap (-pi, pi] makes the step +pi
  EXPECT_EQ(angles::unwrap_sequence(x)(1), pi);
  x << S(0), S(-180);
  EXPECT_EQ(angles::unwrap_sequence(x, Unit::deg)(1), S(180));
  x << S(0), pi;  // a step of +pi is kept
  EXPECT_EQ(angles::unwrap_sequence(x)(1), pi);
  // the sum of the corrections carries on after a nan step
  VX y(3);
  y << S(0), std::numeric_limits<S>::quiet_NaN(), S(1);
  const VX v = angles::unwrap_sequence(y);
  EXPECT_EQ(v(0), S(0));
  EXPECT_TRUE(std::isnan(v(1)));
  EXPECT_TRUE(std::isnan(v(2)));
}

TYPED_TEST(Angles, WrapNeverReturnsThePeriod) {
  using S = TypeParam;
  EXPECT_EQ(angles::wrap_0_2pi(S(-1e-20)), S(0));
  EXPECT_EQ(angles::wrap_0_2pi(S(-1e-20), Unit::deg), S(0));
  EXPECT_EQ(angles::wrap_0_2pi(S(-90), Unit::deg), S(270));
  EXPECT_FALSE(std::signbit(angles::wrap_0_2pi(S(-0.0))));
  EXPECT_TRUE(std::isnan(angles::wrap_0_2pi(std::numeric_limits<S>::quiet_NaN())));
}

TYPED_TEST(Angles, CourseOfSignedZerosAndTheBranchCut) {
  using S = TypeParam;
  using V2 = more_transformations::Vec2<S>;
  EXPECT_EQ(angles::course_of(V2(S(-1), S(-0.0))), more_transformations::detail::pi<S>());
  EXPECT_EQ(angles::course_of(V2(S(-0.0), S(-0.0))), S(0));
  EXPECT_EQ(angles::course_of(V2(S(0), S(-1)), Frame::NED, Wrap::positive),
            S(3) * more_transformations::detail::pi<S>() / S(2));
}

TYPED_TEST(Angles, CircularMeanAcrossTheWrapAndItsErrors) {
  using S = TypeParam;
  using VX = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  const S pi = more_transformations::detail::pi<S>();
  VX x(2), w(2);
  x << pi - S(0.1), -pi + S(0.1);
  EXPECT_NEAR(angles::circular_mean(x), pi, 4 * std::numeric_limits<S>::epsilon());
  x << S(0), pi;
  EXPECT_EQ(angles::circular_mean(x), S(0));  // undefined direction
  w << S(1), S(-1);
  EXPECT_THROW(angles::circular_mean(x, w), std::invalid_argument);
  EXPECT_THROW(angles::circular_mean(VX(0)), std::invalid_argument);
  EXPECT_THROW(angles::circular_mean(x, VX::Ones(3)), std::invalid_argument);
  std::vector<S> samples{S(0.1), S(0.2), S(0.3)};
  EXPECT_NEAR(angles::circular_mean(Eigen::Map<const VX>(samples.data(), 3)), S(0.2), S(1e-6));
}

TYPED_TEST(Angles, PlanarRoundTrips) {
  using S = TypeParam;
  using V3 = more_transformations::Vec3<S>;
  const V3 p0(S(1), S(-2), S(7)), p(S(4), S(-6), S(7));
  const auto br = angles::bearing_and_range(p, p0);
  EXPECT_TRUE(angles::destination(p0, br.bearing, br.range).isApprox(p, S(1e-5)));
  const auto ae = angles::azimuth_elevation(V3(S(3), S(4), S(-12)));
  EXPECT_TRUE(angles::from_azimuth_elevation(ae.azimuth, ae.elevation, ae.range).isApprox(V3(S(3), S(4), S(-12)), S(1e-5)));
  const auto fa = angles::flow_angles(V3(S(2), S(1), S(0.5)));
  EXPECT_TRUE(angles::from_flow_angles(fa.speed, fa.alpha, fa.beta).isApprox(V3(S(2), S(1), S(0.5)), S(1e-5)));
  EXPECT_THROW(angles::path_error(V3(S(1), S(2), S(3)), p0, p0), std::invalid_argument);
}

TEST(AnglesDynamic, WrongSizesThrow) {
  volatile int size = 1;  // a size the optimiser cannot see, so it does not warn about the unreachable read
  const Eigen::VectorXd one = Eigen::VectorXd::Ones(size);
  EXPECT_THROW(angles::course_of(one), std::invalid_argument);
  EXPECT_THROW(angles::flow_angles(Eigen::VectorXd::Ones(2)), std::invalid_argument);
  EXPECT_THROW(angles::bearing_and_range(Eigen::VectorXd::Ones(2), Eigen::VectorXd::Ones(3)), std::invalid_argument);
  EXPECT_THROW(angles::destination(Eigen::VectorXd::Ones(4), 0.0, 1.0), std::invalid_argument);
}

}  // namespace
