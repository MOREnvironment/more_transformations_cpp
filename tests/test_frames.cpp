#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/frames.hpp"
#include "vectors.hpp"

namespace frames = more_transformations::frames;
namespace quaternion = more_transformations::quaternion;
namespace rotations = more_transformations::rotations;
namespace euler = more_transformations::euler;
using more_transformations::Frame;
using more_transformations::Mat3;
using more_transformations::Mat6;
using more_transformations::Quat;
using more_transformations::Unit;
using more_transformations::Vec3;
using more_transformations::Vec6;

namespace {

template <class S>
frames::Triad world_of(const mt_test::Args<S>& a) {
  return frames::world_triad(a.opt("frame", "NED"));
}
template <class S>
frames::Triad body_of(const mt_test::Args<S>& a) {
  return frames::body_triad(a.opt("body", "FRD"));
}

template <class S>
frames::Kind kind_of(const mt_test::Args<S>& a) {
  const std::string k = a.opt("kind", "");
  if (k == "world") return frames::Kind::world;
  if (k == "body") return frames::Kind::body;
  if (k == "rotation") return frames::Kind::rotation;
  if (k == "quat") return frames::Kind::quat;
  return frames::Kind::euler;
}

template <class S>
std::vector<double> convert(const mt_test::Args<S>& a, bool to) {
  using mt_test::out;
  const std::string kind = a.opt("kind", "");
  const auto w = world_of(a);
  const auto b = body_of(a);
  if (kind == "world") return out(to ? frames::to_frame_world(a.x(0), w, b) : frames::from_frame_world(a.x(0), w, b));
  if (kind == "body") return out(to ? frames::to_frame_body(a.x(0), w, b) : frames::from_frame_body(a.x(0), w, b));
  if (kind == "rotation")
    return out(to ? frames::to_frame_rotation(a.template m<3, 3>(0), w, b)
                  : frames::from_frame_rotation(a.template m<3, 3>(0), w, b));
  if (kind == "quat")
    return out(to ? frames::to_frame_quat(a.x(0), w, b) : frames::from_frame_quat(a.x(0), w, b));
  return out(to ? frames::to_frame_euler(a.x(0), w, b) : frames::from_frame_euler(a.x(0), w, b));
}

template <class S>
std::vector<double> covariance(const mt_test::Args<S>& a, bool to) {
  using mt_test::out;
  const auto w = world_of(a);
  const auto b = body_of(a);
  const auto k = kind_of(a);
  const auto P = a.square(0);
  return out(to ? frames::covariance_to_frame(P, k, w, b) : frames::covariance_from_frame(P, k, w, b));
}

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {
      {"frame_name", [](const A& a) { return out(S(frames::frame_name(a.opt("frame", "")) == Frame::ENU ? 1 : 0)); }},
      {"R_world", [](const A& a) { return out(frames::R_world<S>(a.opt("frame", ""))); }},
      {"R_body", [](const A& a) { return out(frames::R_body<S>(a.opt("body", ""))); }},
      {"ned_to_enu", [](const A& a) { return out(frames::ned_to_enu(a.template v<3>(0))); }},
      {"enu_to_ned", [](const A& a) { return out(frames::enu_to_ned(a.template v<3>(0))); }},
      {"frd_to_flu", [](const A& a) { return out(frames::frd_to_flu(a.template v<3>(0))); }},
      {"flu_to_frd", [](const A& a) { return out(frames::flu_to_frd(a.template v<3>(0))); }},
      {"R_to_enu_flu", [](const A& a) { return out(frames::R_to_enu_flu(a.template m<3, 3>(0))); }},
      {"R_from_enu_flu", [](const A& a) { return out(frames::R_from_enu_flu(a.template m<3, 3>(0))); }},
      {"q_to_enu_flu", [](const A& a) { return out(frames::q_to_enu_flu(a.template v<4>(0))); }},
      {"q_from_enu_flu", [](const A& a) { return out(frames::q_from_enu_flu(a.template v<4>(0))); }},
      {"to_frame", [](const A& a) { return convert<S>(a, true); }},
      {"from_frame", [](const A& a) { return convert<S>(a, false); }},
      {"covariance_to_frame", [](const A& a) { return covariance<S>(a, true); }},
      {"covariance_from_frame", [](const A& a) { return covariance<S>(a, false); }},
      {"yaw_to_enu", [](const A& a) { return out(frames::yaw_to_enu(a.s(0), a.unit())); }},
      {"yaw_from_enu", [](const A& a) { return out(frames::yaw_from_enu(a.s(0), a.unit())); }},
      {"euler_to_enu_flu",
       [](const A& a) {
         const auto r = frames::euler_to_enu_flu(a.s(0), a.s(1), a.s(2), a.unit());
         return out(r.phi, r.theta, r.psi);
       }},
      {"euler_from_enu_flu",
       [](const A& a) {
         const auto r = frames::euler_from_enu_flu(a.s(0), a.s(1), a.s(2), a.unit());
         return out(r.phi, r.theta, r.psi);
       }},
  };
}

template <class S>
class Frames : public ::testing::Test {};
TYPED_TEST_SUITE(Frames, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

}  // namespace

TYPED_TEST(Frames, AgreeWithPython) { mt_test::run_vectors<TypeParam>("frames", table<TypeParam>()); }

TYPED_TEST(Frames, TriadsAreSignedPermutationsOfNedAndFrd) {
  using S = TypeParam;
  EXPECT_EQ(frames::R_world<S>("NED"), Mat3<S>::Identity());
  EXPECT_EQ(frames::R_body<S>("FRD"), Mat3<S>::Identity());
  EXPECT_EQ(frames::R_world<S>(Frame::ENU), frames::R_NED_ENU<S>());
  EXPECT_EQ(frames::R_body<S>(more_transformations::Body::FLU), frames::R_FRD_FLU<S>());
  EXPECT_EQ(frames::R_world<S>(" nWu "), frames::R_world<S>("NWU"));
  EXPECT_EQ(frames::triad("nwu").name(), "NWU");
  EXPECT_TRUE(frames::triad("NWU").is_world());
  EXPECT_TRUE(frames::triad("RDF").is_body());
  for (const char* name : {"NED", "ENU", "NWU", "SWD", "EUS", "UEN"}) {
    const Mat3<S> R = frames::R_world<S>(name);
    EXPECT_EQ(R * R.transpose(), Mat3<S>::Identity()) << name;
    EXPECT_EQ(R.determinant(), S(1)) << name;
  }
}

TYPED_TEST(Frames, TriadErrors) {
  EXPECT_THROW(frames::world_triad("NEU"), std::invalid_argument);   // left-handed
  EXPECT_THROW(frames::world_triad("NNE"), std::invalid_argument);   // one axis line twice
  EXPECT_THROW(frames::world_triad("NS"), std::invalid_argument);    // too short
  EXPECT_THROW(frames::world_triad("NEDX"), std::invalid_argument);  // too long
  EXPECT_THROW(frames::world_triad("XYZ"), std::invalid_argument);
  EXPECT_THROW(frames::world_triad("FLU"), std::invalid_argument);  // body letters
  EXPECT_THROW(frames::body_triad("ENU"), std::invalid_argument);
  EXPECT_THROW(frames::body_triad("FRU"), std::invalid_argument);
  EXPECT_THROW(frames::triad("UDU"), std::invalid_argument);   // neither world nor body
  EXPECT_THROW(frames::triad("NFR"), std::invalid_argument);   // both
  EXPECT_THROW(frames::R_world<TypeParam>(frames::Triad(more_transformations::Body::FRD)), std::invalid_argument);
  EXPECT_THROW(frames::R_body<TypeParam>(frames::Triad(Frame::NED)), std::invalid_argument);
  EXPECT_THROW(frames::frame_name("NWU"), std::invalid_argument);
  EXPECT_EQ(frames::frame_name(" enu "), Frame::ENU);
}

TYPED_TEST(Frames, GltfEusIsTheEnuMatrixTurnedAboutX) {
  using S = TypeParam;  // docs/conventions.rst, the glTF example: x east, y up, z south
  const Mat3<S> R = frames::R_world<S>("EUS");
  EXPECT_TRUE(R.isApprox(rotations::Rx(S(-1.5707963267948966)) * frames::R_world<S>("ENU"), S(10) * eps<S>()));
  Mat3<S> expected;
  expected << S(0), S(1), S(0), S(0), S(0), S(-1), S(-1), S(0), S(0);
  EXPECT_EQ(R, expected);
  const Vec3<S> north_east_down(S(1), S(2), S(3));  // 1 north, 2 east, 3 down
  EXPECT_EQ(frames::to_frame_world(north_east_down, frames::world_triad("EUS")), Vec3<S>(S(2), S(-3), S(-1)));  // east, up, south
}

TYPED_TEST(Frames, SwapsAreTheirOwnInverse) {
  using S = TypeParam;
  const Vec3<S> v(S(1), S(2), S(3));
  EXPECT_EQ(frames::ned_to_enu(v), Vec3<S>(S(2), S(1), S(-3)));
  EXPECT_EQ(frames::enu_to_ned(frames::ned_to_enu(v)), v);
  EXPECT_EQ(frames::frd_to_flu(v), Vec3<S>(S(1), S(-2), S(-3)));
  EXPECT_EQ(frames::flu_to_frd(frames::frd_to_flu(v)), v);
  const Mat3<S> R = euler::R_bn(S(0.3), S(-0.2), S(2.5));
  EXPECT_TRUE(frames::R_from_enu_flu(frames::R_to_enu_flu(R)).isApprox(R, S(10) * eps<S>()));
  Mat3<S> level;  // a vehicle level and heading north is a +90 degree yaw about the ENU z axis
  level << S(0), S(-1), S(0), S(1), S(0), S(0), S(0), S(0), S(1);
  EXPECT_EQ(frames::R_to_enu_flu(Mat3<S>::Identity().eval()) + Mat3<S>::Zero(), level);
}

TYPED_TEST(Frames, QuaternionToEnuFluIsTheConversionOfTheRotation) {
  using S = TypeParam;
  const Quat<S> q = quaternion::normalize(Quat<S>(S(0.9), S(0.1), S(-0.3), S(0.2)).eval());
  const Quat<S> a = frames::q_to_enu_flu(q);
  const Quat<S> b = frames::to_frame_quat(q, Frame::ENU, more_transformations::Body::FLU);
  EXPECT_EQ(a, b);
  EXPECT_GE(a(0), S(0));
  EXPECT_LE((frames::q_from_enu_flu(a) - q).norm(), S(20) * eps<S>());
  const Quat<S> id = frames::q_to_enu_flu(Quat<S>(S(1), S(0), S(0), S(0)).eval());
  EXPECT_NEAR(id(0), S(0.70710678118654757), S(2) * eps<S>());
  EXPECT_NEAR(id(3), S(0.70710678118654757), S(2) * eps<S>());
  EXPECT_THROW(frames::q_to_enu_flu(Quat<S>::Zero().eval()), std::invalid_argument);
}

TYPED_TEST(Frames, ToAndFromFrameAreInverse) {
  using S = TypeParam;
  const S tol = S(50) * eps<S>();
  const Vec6<S> twist = (Vec6<S>() << S(1), S(-2), S(3), S(0.1), S(0.2), S(-0.3)).finished();
  const Mat3<S> R = euler::R_bn(S(0.3), S(-0.2), S(2.5));
  const Quat<S> q = quaternion::from_R_bn(R);
  const Vec3<S> e(S(0.3), S(-0.2), S(2.5));
  for (const auto& pair : {std::pair<const char*, const char*>{"ENU", "FLU"}, {"NWU", "FRD"}, {"EUS", "RDF"}, {"SWD", "BLD"}}) {
    const auto w = frames::world_triad(pair.first);
    const auto b = frames::body_triad(pair.second);
    EXPECT_TRUE(frames::from_frame_world(frames::to_frame_world(twist, w, b), w, b).isApprox(twist, tol));
    EXPECT_TRUE(frames::from_frame_body(frames::to_frame_body(twist, w, b), w, b).isApprox(twist, tol));
    EXPECT_TRUE(frames::from_frame_rotation(frames::to_frame_rotation(R, w, b), w, b).isApprox(R, tol));
    const Quat<S> back = frames::from_frame_quat(frames::to_frame_quat(q, w, b), w, b);
    EXPECT_TRUE(back.isApprox(q, tol) || back.isApprox(-q, tol));
    EXPECT_TRUE(frames::from_frame_euler(frames::to_frame_euler(e, w, b), w, b).isApprox(e, S(1e3) * eps<S>()));
  }
}

TYPED_TEST(Frames, VectorsOfThreeAndSixAndTheirSizeErrors) {
  using S = TypeParam;
  const Eigen::Matrix<S, Eigen::Dynamic, 1> six = (Eigen::Matrix<S, Eigen::Dynamic, 1>(6) << S(1), S(2), S(3), S(4), S(5), S(6)).finished();
  const auto r = frames::to_frame_world(six, Frame::ENU);
  ASSERT_EQ(r.size(), 6);
  EXPECT_EQ(r.template head<3>(), Vec3<S>(S(2), S(1), S(-3)));
  EXPECT_EQ(r.template tail<3>(), Vec3<S>(S(5), S(4), S(-6)));
  EXPECT_THROW(frames::to_frame_world(Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(4).eval()), std::invalid_argument);
  EXPECT_THROW(frames::to_frame_euler(Eigen::Matrix<S, Eigen::Dynamic, 1>::Ones(4).eval()), std::invalid_argument);
  EXPECT_THROW(frames::to_frame_world(six, more_transformations::Body::FLU), std::invalid_argument);  // a body triad as the world
  EXPECT_THROW(frames::to_frame_world(six, Frame::NED, Frame::ENU), std::invalid_argument);            // a world triad as the body
}

TYPED_TEST(Frames, EulerThroughTheRotationAgreesWithTheClosedFormExceptAtGimbalLock) {
  using S = TypeParam;
  const Vec3<S> e(S(10), S(20), S(30));
  const auto d = e * (S(3.141592653589793238) / S(180));
  const auto a = frames::to_frame_euler(d, Frame::ENU, more_transformations::Body::FLU);
  const auto b = frames::euler_to_enu_flu(d(0), d(1), d(2));
  EXPECT_NEAR(a(0), b.phi, S(100) * eps<S>());
  EXPECT_NEAR(a(1), b.theta, S(100) * eps<S>());
  EXPECT_NEAR(a(2), b.psi, S(100) * eps<S>());
  const auto deg = frames::euler_to_enu_flu(S(10), S(20), S(30), Unit::deg);
  EXPECT_NEAR(deg.phi, S(10), S(100) * eps<S>());
  EXPECT_NEAR(deg.theta, S(-20), S(100) * eps<S>());
  EXPECT_NEAR(deg.psi, S(60), S(100) * eps<S>());
  const auto back = frames::euler_from_enu_flu(deg.phi, deg.theta, deg.psi, Unit::deg);
  EXPECT_NEAR(back.psi, S(30), S(100) * eps<S>());
  EXPECT_EQ(frames::yaw_to_enu(S(90), Unit::deg), S(0));
  EXPECT_EQ(frames::yaw_to_enu(S(0), Unit::deg), S(90));
  EXPECT_EQ(frames::yaw_from_enu(S(90), Unit::deg), S(0));
  // pitch +90 degrees: the closed form stays continuous
  const auto g = frames::euler_to_enu_flu(S(0.1), more_transformations::detail::pi<S>() / S(2), S(0.2));
  EXPECT_EQ(g.theta, -more_transformations::detail::pi<S>() / S(2));
}

TYPED_TEST(Frames, CovarianceIsTPTt) {
  using S = TypeParam;
  Mat3<S> P;
  P << S(1), S(0.5), S(0), S(0.5), S(2), S(0), S(0), S(0), S(3);
  Mat3<S> expected;
  expected << S(2), S(0.5), S(0), S(0.5), S(1), S(0), S(0), S(0), S(3);
  EXPECT_EQ(frames::covariance_to_frame(P, frames::Kind::world, Frame::ENU), expected);
  EXPECT_EQ(frames::covariance_from_frame(expected, frames::Kind::world, Frame::ENU), P);
  const Mat6<S> P6 = (Mat6<S>::Identity() * S(2)).eval();
  EXPECT_EQ(frames::covariance_to_frame(P6, frames::Kind::body, Frame::NED, more_transformations::Body::FLU), P6);
  for (auto kind : {frames::Kind::rotation, frames::Kind::quat, frames::Kind::euler})
    EXPECT_THROW(frames::covariance_to_frame(P, kind), std::invalid_argument);
  EXPECT_THROW(frames::covariance_to_frame(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Identity(4, 4).eval(), frames::Kind::world),
               std::invalid_argument);
  EXPECT_THROW(frames::covariance_to_frame(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(3, 6).eval(), frames::Kind::world),
               std::invalid_argument);
}
