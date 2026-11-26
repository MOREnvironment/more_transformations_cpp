#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/attitude_determination.hpp"
#include "more_transformations/euler.hpp"
#include "more_transformations/rotations.hpp"
#include "vectors.hpp"

namespace ad = more_transformations::attitude_determination;
namespace euler = more_transformations::euler;
namespace rotations = more_transformations::rotations;
using more_transformations::Mat3;
using more_transformations::Vec3;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"quest",
       [](const A& a) {
         const auto r = ad::quest(a.dyn(0, 3), a.dyn(1, 3));
         return out(r.R, r.q);
       }},
      {"pose_from_markers",
       [](const A& a) {
         const auto r = ad::pose_from_markers(a.x(0), a.x(1), a.x(2));
         return out(r.eta, r.q, r.R);
       }},
      {"roll_pitch_from_acc",
       [](const A& a) {
         const auto r = a.count() == 2 ? ad::roll_pitch_from_acc(a.x(0), a.x(1)) : ad::roll_pitch_from_acc(a.x(0));
         return out(r.phi, r.theta);
       }},
      {"roll_pitch_yaw_static",
       [](const A& a) {
         if (a.count() == 1) {
           const auto r = ad::roll_pitch_yaw_static(a.x(0));
           return out(r.phi, r.theta);
         }
         const auto r = ad::roll_pitch_yaw_static(a.x(0), a.x(1), S(a.num("declination", 0.0)));
         return out(r.phi, r.theta, r.psi);
       }},
      {"tilt_compensated_heading",
       [](const A& a) {
         return out(ad::tilt_compensated_heading(a.x(0), a.s(1), a.s(2), S(a.num("declination", 0.0))));
       }},
      {"pitch_heading_from_baseline",
       [](const A& a) {
         const auto r = ad::pitch_heading_from_baseline(a.x(0), a.x(1));
         return out(r.theta, r.psi);
       }},
  };
}

template <class S>
class Attitude : public ::testing::Test {};
TYPED_TEST_SUITE(Attitude, mt_test::Scalars);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

}  // namespace

TYPED_TEST(Attitude, AgreeWithPython) {
  mt_test::run_vectors<TypeParam>("attitude_determination", table<TypeParam>());
}

TYPED_TEST(Attitude, StaticRollPitchYawRoundTrip) {
  using S = TypeParam;
  const S tol = S(200) * eps<S>();
  for (double phi : {-1.2, 0.0, 0.1, 1.0})
    for (double theta : {-1.0, -0.2, 0.0, 0.9})
      for (double psi : {-3.0, -0.5, 0.7, 3.1}) {
        const Mat3<S> R = euler::R_bn(S(phi), S(theta), S(psi));
        const Vec3<S> f = R.transpose() * Vec3<S>(S(0), S(0), S(-9.81));
        const Vec3<S> m = R.transpose() * Vec3<S>(S(1), S(0), S(0.5));
        const auto e = ad::roll_pitch_yaw_static(f, m);
        EXPECT_NEAR(e.phi, S(phi), tol);
        EXPECT_NEAR(e.theta, S(theta), tol);
        EXPECT_NEAR(e.psi, S(psi), tol);
        EXPECT_NEAR(ad::tilt_compensated_heading(m, e.phi, e.theta), e.psi, tol);
        const auto rp = ad::roll_pitch_yaw_static(f);
        EXPECT_EQ(rp.phi, e.phi);
        EXPECT_EQ(rp.theta, e.theta);
      }
}

TYPED_TEST(Attitude, DeclinationRotatesMagneticToTrueHeadingAndBiasIsRemoved) {
  using S = TypeParam;
  const Vec3<S> f(S(0), S(0), S(-9.81)), east(S(0), S(-1), S(0.5));  // level, field to the east: nose east reads 90 deg
  EXPECT_NEAR(ad::roll_pitch_yaw_static(f, east).psi, S(1.5707963267948966), S(10) * eps<S>());
  EXPECT_NEAR(ad::roll_pitch_yaw_static(f, east, S(0.25)).psi, S(1.5707963267948966 + 0.25), S(10) * eps<S>());
  // the pi boundary: ssa includes +pi
  EXPECT_NEAR(ad::tilt_compensated_heading(Vec3<S>(S(1), S(0), S(0)), S(0), S(0), S(3.141592653589793)), S(3.141592653589793),
              S(10) * eps<S>());
  const Vec3<S> bias(S(0.1), S(-0.2), S(0.05));
  const auto a = ad::roll_pitch_from_acc(Vec3<S>(f + bias), bias);
  const auto b = ad::roll_pitch_from_acc(f);
  EXPECT_NEAR(a.phi, b.phi, S(10) * eps<S>());
  EXPECT_NEAR(a.theta, b.theta, S(10) * eps<S>());
  EXPECT_THROW(ad::roll_pitch_yaw_static(f, east, std::numeric_limits<S>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(ad::tilt_compensated_heading(east, S(0), S(0), std::numeric_limits<S>::infinity()), std::invalid_argument);
}

TYPED_TEST(Attitude, QuestRecoversTheRotationAndPoseFromMarkersThePose) {
  using S = TypeParam;
  const S tol = S(2000) * eps<S>();
  const Mat3<S> R = euler::R_bn(S(0.2), S(-0.1), S(1.0));
  Eigen::Matrix<S, 3, 4> V;
  V << S(1), S(0), S(0), S(0.3), S(0), S(1), S(0), S(-0.5), S(0), S(0), S(1), S(0.8);
  const Eigen::Matrix<S, 3, 4> W = R * V;
  const auto r = ad::quest(W, V);
  EXPECT_TRUE(r.R.isApprox(R, tol));
  EXPECT_GE(r.q(0), S(0));
  EXPECT_NEAR(r.q.norm(), S(1), tol);
  // dynamic and fixed sizes agree
  const auto rd = ad::quest(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>(W), Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>(V));
  EXPECT_EQ(rd.q, r.q);

  const Mat3<S> Rm = euler::R_bn(S(0.1), S(0.2), S(0.3));
  Eigen::Matrix<S, 9, 1> mb, y;
  mb << S(1), S(0), S(0), S(0), S(1), S(0), S(0), S(0), S(1);
  const Vec3<S> r_cg(S(5), S(1), S(-2)), r_cam(S(0.5), S(-1), S(2));
  for (int i = 0; i < 3; ++i) y.template segment<3>(3 * i) = r_cg - r_cam + Rm * Vec3<S>(mb.template segment<3>(3 * i));
  const auto p = ad::pose_from_markers(y, mb, r_cam);
  EXPECT_NEAR(p.eta(0), S(5), tol);
  EXPECT_NEAR(p.eta(1), S(1), tol);
  EXPECT_NEAR(p.eta(2), S(-2), tol);
  EXPECT_NEAR(p.eta(3), S(0.1), tol);
  EXPECT_NEAR(p.eta(4), S(0.2), tol);
  EXPECT_NEAR(p.eta(5), S(0.3), tol);
  EXPECT_TRUE(p.R.isApprox(Rm, tol));
}

TYPED_TEST(Attitude, QuestErrors) {
  using S = TypeParam;
  using M = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  EXPECT_THROW(ad::quest(M::Ones(3, 1).eval(), M::Ones(3, 1).eval()), std::invalid_argument);  // N < 2
  EXPECT_THROW(ad::quest(M::Ones(4, 3).eval(), M::Ones(4, 3).eval()), std::invalid_argument);  // not 3 x N
  EXPECT_THROW(ad::quest(M::Ones(3, 3).eval(), M::Ones(3, 4).eval()), std::invalid_argument);  // shapes differ
  EXPECT_THROW(ad::pose_from_markers(Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(8).eval(), Eigen::Matrix<S, 9, 1>::Ones().eval(),
                                     Vec3<S>::Zero().eval()),
               std::invalid_argument);
}

TYPED_TEST(Attitude, QuestAndPoseFromMarkersRefuseWhatTheEigenSolverCannotTake) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  const Eigen::Matrix<S, 3, 2> ones = Eigen::Matrix<S, 3, 2>::Ones();
  for (const S bad : {nan, inf}) {  // numpy.linalg.eigh raises LinAlgError for both
    EXPECT_THROW(ad::quest(Eigen::Matrix<S, 3, 2>::Constant(bad).eval(), ones), std::domain_error);
    Eigen::Matrix<S, 3, 2> one_entry = ones;
    one_entry(1, 0) = bad;
    EXPECT_THROW(ad::quest(one_entry, ones), std::domain_error);
    Eigen::Matrix<S, 9, 1> y = Eigen::Matrix<S, 9, 1>::Ones();
    y(4) = bad;
    Eigen::Matrix<S, 9, 1> mb;
    mb << S(1), S(0), S(0), S(0), S(1), S(0), S(0), S(0), S(1);
    EXPECT_THROW(ad::pose_from_markers(y, mb, Vec3<S>::Zero().eval()), std::domain_error);
  }
}

TYPED_TEST(Attitude, BaselinePitchAndHeadingRoundTrip) {
  using S = TypeParam;
  const S tol = S(500) * eps<S>();
  for (double theta : {-1.0, -0.3, 0.0, 0.4, 1.2})
    for (double psi : {-3.0, -1.0, 0.5, 2.5}) {
      const Vec3<S> bb(S(2), S(0.3), S(-0.4));
      const Vec3<S> bn = rotations::Rz(S(psi)) * rotations::Ry(S(theta)) * bb;
      const auto r = ad::pitch_heading_from_baseline(bn, bb);
      // the smaller-|theta| solution of the two that fit the vertical component: it reproduces the baseline
      const Vec3<S> back = rotations::Rz(r.psi) * rotations::Ry(r.theta) * bb;
      EXPECT_TRUE(back.isApprox(bn, tol));
      EXPECT_LE(std::abs(r.theta), std::abs(S(theta)) + tol);
    }
  EXPECT_THROW(ad::pitch_heading_from_baseline(Vec3<S>::Ones().eval(), Vec3<S>(S(0), S(1), S(0)).eval()), std::invalid_argument);
}
