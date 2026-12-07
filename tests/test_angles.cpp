#include <cmath>
#include <limits>
#include <random>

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
         return out(a.count() == 1 ? angles::circular_mean(a.x(0))
                                   : angles::circular_mean(a.x(0), a.x(1), a.opt("signed_weights", "False") == "True"));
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

// The reduction by the true 2 pi (Cody and Waite 1980). Each value is the exact x - 2 pi k rounded to the nearest number
// of the type, computed with 200-bit arithmetic (mpmath); a reduction by the number 2 pi of the type alone differs at
// every row. The double rows are those of the Python 1.1.2 tests (_SSA_EXACT, _WRAP_EXACT).
struct Exact {
  double x, want;
};

TEST(AnglesTrueTwoPi, SsaDoubleIsTheNearestNumberOfTheExactReduction) {
  const Exact rows[] = {
      {3.529911371762259, -2.7532739354173277},  // 0.55 ulp off with the reduction by fl(2 pi) alone
      {7.0, 0.7168146928204135},
      {-7.0, -0.7168146928204135},
      {6.283185307179586, -2.4492935982947064e-16},  // fl(2 pi) is below 2 pi: 0 with fl(2 pi) alone
      {-6.283185307179586, 2.4492935982947064e-16},
      {6.283185307179587, 6.432490598706546e-16},
      {-6.283185307179587, -6.432490598706546e-16},
      {12.566370614459172, 9.999951841531744e-11},
      {-9.42477796076938, -3.1415926535897927},
      {9.42477796076938, 3.1415926535897927},
      {4.71238898038469, -1.5707963267948968},
      {3.1415926535898, -3.1415926535897865},
      {1000.0, 0.9735361584457501},
      {-123456.789, 1.5191007716903777},
      {500000000.0, -2.8528949418391005},
      // near k 2 pi with k above 3e7: the second part of the low period needs its own two-sum
      {660701904.4283442, -1.1407718289762035e-14},
      {-472500618.1968184, -8.84673839361998e-15},
      {200617928.54001492, 8.356487156563457e-10},
      {330350952.2141721, -5.7038591448810174e-15},
      {-802471714.1600597, -3.3425948626253826e-09},
  };
  for (const Exact& r : rows) EXPECT_EQ(angles::ssa(r.x), r.want) << "x = " << r.x;
  // the sign of zero: kept in range, and -0 for an exact multiple of fl(2 pi) beyond 2^27 periods (as in 1.1.0)
  EXPECT_TRUE(std::signbit(angles::ssa(-0.0)));
  EXPECT_TRUE(std::signbit(angles::ssa(-134217728.0 * 6.283185307179586)));
}

TEST(AnglesTrueTwoPi, WrapDoubleIsTheNearestNumberOfTheExactReduction) {
  const Exact rows[] = {
      {3.529911371762259, 3.529911371762259},
      {7.0, 0.7168146928204135},
      {-7.0, 5.566370614359173},
      {6.283185307179586, 6.283185307179586},  // fl(2 pi) < 2 pi is in [0, 2 pi)
      {-6.283185307179586, 2.4492935982947064e-16},
      {6.283185307179587, 6.432490598706546e-16},
      {-6.283185307179587, 6.283185307179586},
      {12.566370614459172, 9.999951841531744e-11},
      {-9.42477796076938, 3.1415926535897936},
      {9.42477796076938, 3.1415926535897927},
      {1000.0, 0.9735361584457501},
      {-123456.789, 1.5191007716903777},
      {500000000.0, 3.4302903653404857},
      {-3.141592653589793, 3.1415926535897936},
      {-1e-20, 0.0},  // nearer 2 pi (= 0) than fl(2 pi)
  };
  for (const Exact& r : rows) EXPECT_EQ(angles::wrap_0_2pi(r.x), r.want) << "x = " << r.x;
}

TEST(AnglesTrueTwoPi, SsaDoubleEdgeAtMinusPi) {
  const double pi = more_transformations::detail::pi<double>();
  // an exact result that rounds to -fl(pi): the point of the range nearest it on the circle
  EXPECT_EQ(angles::ssa(std::nextafter(pi, 9.0)), -3.1415926535897927);
  EXPECT_EQ(angles::ssa(std::nextafter(-pi, -9.0)), 3.141592653589793);
  EXPECT_EQ(angles::ssa(-pi), pi);
  EXPECT_EQ(angles::wrap_0_2pi(2.0 * pi), 2.0 * pi);
}

struct ExactF {
  float x, ssa, wrap;
};

// float: x - 2 pi k to the nearest binary32 (200-bit values; the range of ssa holds the numbers above -fl32(pi) up to
// fl32(pi), as ssa(+-fl32(pi)) = fl32(pi) is the half turn; the range of wrap_0_2pi ends at 6.283185 (fl32(2 pi) is
// above 2 pi, so out), and an exact value nearer 2 pi than that is 0)
TEST(AnglesTrueTwoPi, FloatIsTheNearestNumberOfTheExactReduction) {
  const ExactF rows[] = {
      {3.5f, -2.78318524f, 3.5f},
      {7.0f, 0.716814697f, 0.716814697f},
      {-7.0f, -0.716814697f, 5.56637049f},
      {6.28318548f, 1.74845553e-07f, 1.74845553e-07f},  // fl32(2 pi) is above 2 pi
      {-6.28318548f, -1.74845553e-07f, 6.28318501f},
      {6.28318596f, 6.5168274e-07f, 6.5168274e-07f},
      {-6.28318596f, -6.5168274e-07f, 6.28318453f},
      {1000.0f, 0.973536134f, 0.973536134f},
      {-1000.0f, -0.973536134f, 5.30964899f},
      {4000.0f, -2.38904071f, 3.89414454f},
      {-25000.0f, 0.794337273f, 0.794337273f},
      {25000.0f, -0.794337273f, 5.48884821f},
      {10.0f, -2.56637073f, 3.71681476f},
      {9.42477798f, 3.14159274f, 3.14159274f},
      {4.71238899f, -1.57079637f, 4.71238899f},
      {3.14159298f, -3.14159226f, 3.14159298f},
      {-3.14159298f, 3.14159226f, 3.14159226f},
      {12.566371f, 3.49691106e-07f, 3.49691106e-07f},
      {100.5f, -0.0309649147f, 6.25222063f},
      {-100.5f, 0.0309649147f, 0.0309649147f},
      {-1e-20f, -1e-20f, 0.0f},
      {6.28318501f, -3.01991605e-07f, 6.28318501f},
      {-6.76963e-08f, -6.76963e-08f, 0.0f},  // 2 pi - 6.8e-8 is nearer 2 pi (= 0) than 6.283185
      {3.1415925f, 3.1415925f, 3.1415925f},
  };
  for (const ExactF& r : rows) {
    EXPECT_EQ(angles::ssa(r.x), r.ssa) << "x = " << r.x;
    EXPECT_EQ(angles::wrap_0_2pi(r.x), r.wrap) << "x = " << r.x;
  }
  const float pi = more_transformations::detail::pi<float>();
  EXPECT_EQ(angles::ssa(pi), pi);
  EXPECT_EQ(angles::ssa(-pi), pi);
}

TYPED_TEST(Angles, AnAngleInRangeIsReturnedUnchanged) {
  using S = TypeParam;
  const S pi = more_transformations::detail::pi<S>();
  std::mt19937_64 gen(21);
  std::uniform_real_distribution<double> in_pi(-3.1, 3.1), in_2pi(0.0, 6.2);
  for (int i = 0; i < 2000; ++i) {
    const S a = static_cast<S>(in_pi(gen)), b = static_cast<S>(in_2pi(gen));
    EXPECT_EQ(angles::ssa(a), a);
    EXPECT_EQ(angles::wrap_0_2pi(b), b);
  }
  EXPECT_TRUE(std::signbit(angles::ssa(S(-0.0))));
  EXPECT_FALSE(std::signbit(angles::wrap_0_2pi(S(-0.0))));
  EXPECT_EQ(angles::ssa(pi), pi);
  EXPECT_EQ(angles::ssa(S(1e-30)), S(1e-30));
  EXPECT_EQ(angles::ssa(S(-1e-30)), S(-1e-30));
}

// Beyond 2^27 periods (double) or 2^12 (float) the reduction is by the period of the type alone (as before 1.1.2).
TYPED_TEST(Angles, ALargeAngleIsReducedByThePeriodOfTheTypeAlone) {
  using S = TypeParam;
  const S T = S(2) * more_transformations::detail::pi<S>();
  const S big[] = {std::is_same<S, double>::value ? S(1e9) : S(3e4), S(-1e16), S(1e18), S(-1e30), S(1e37)};
  for (const S x : big) {
    S r = std::fmod(x, T);
    r = r - (S(0) - (r <= -T / S(2) ? T : S(0)));
    r = r - (r > T / S(2) ? T : S(0));
    EXPECT_EQ(angles::ssa(x), r) << "x = " << x;
    S w = std::fmod(x, T);
    w = w + (w < S(0) ? T : S(0));
    w = (w + S(0)) * static_cast<S>(w < T);
    EXPECT_EQ(angles::wrap_0_2pi(x), w) << "x = " << x;
  }
  EXPECT_TRUE(std::isnan(angles::ssa(std::numeric_limits<S>::quiet_NaN())));
  EXPECT_TRUE(std::isnan(angles::wrap_0_2pi(-std::numeric_limits<S>::infinity())));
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

TYPED_TEST(Angles, CircularMeanWithSignedWeightsIsTheDirectionOfTheSignedWeightedResultant) {
  using S = TypeParam;
  using VX = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  const S pi = more_transformations::detail::pi<S>();
  // the scaled unscented transform, n = 3, alpha = 0.5, kappa = 0: lambda = alpha^2 n - n = -2.25, so
  // W0 = lambda / (n + lambda) = -3 and Wi = 1 / (2 (n + lambda)) = 2/3 for the six other points
  VX w(7), x(7);
  w << S(-3), S(2) / S(3), S(2) / S(3), S(2) / S(3), S(2) / S(3), S(2) / S(3), S(2) / S(3);
  const S mu = S(3.0), d1 = S(0.2), d2 = S(0.35), d3 = S(0.1);
  x << mu, mu + d1, mu - d1, mu + d2, mu - d2, mu + d3, mu - d3;
  for (Eigen::Index i = 0; i < x.size(); ++i) x(i) = angles::ssa(x(i));
  const S m = angles::circular_mean(x, w, true);
  EXPECT_NEAR(m, mu, S(64) * std::numeric_limits<S>::epsilon());  // symmetric points: the centre, across the wrap
  // rotation equivariance: turning every angle by c turns the mean by c
  for (double c : {-2.0, 0.5, 1.7}) {
    VX xc(7);
    for (Eigen::Index i = 0; i < x.size(); ++i) xc(i) = angles::ssa(x(i) + S(c));
    EXPECT_NEAR(angles::ssa(angles::circular_mean(xc, w, true) - (m + S(c))), S(0), S(64) * std::numeric_limits<S>::epsilon());
  }
  // non-negative weights: the same bits as without the option
  VX wp(7);
  wp << S(1), S(0.5), S(2), S(0), S(3), S(0.25), S(1);
  EXPECT_EQ(angles::circular_mean(x, wp, true), angles::circular_mean(x, wp));
  // all weights negative: the resultant points the other way
  VX z = VX::Zero(2), wn(2);
  wn << S(-1), S(-1);
  EXPECT_EQ(angles::circular_mean(z, wn, true), pi);
  EXPECT_THROW(angles::circular_mean(x, w), std::invalid_argument);  // a negative weight needs the option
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
