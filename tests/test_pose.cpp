#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/euler.hpp"
#include "more_transformations/pose.hpp"
#include "vectors.hpp"

namespace pose = more_transformations::pose;
namespace rotations = more_transformations::rotations;
using more_transformations::Mat3;
using more_transformations::Mat4;
using more_transformations::Mat6;
using more_transformations::Vec3;
using more_transformations::Vec6;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto v = [](const A& a, std::size_t i) { return a.x(i); };
  auto R = [](const A& a, std::size_t i) { return a.dyn(i, 3); };
  return {
      {"compose",
       [=](const A& a) {
         const auto r = pose::compose(v(a, 0), R(a, 1), v(a, 2), R(a, 3));
         return out(r.p, r.R);
       }},
      {"invert",
       [=](const A& a) {
         const auto r = pose::invert(v(a, 0), R(a, 1));
         return out(r.p, r.R);
       }},
      {"transform_point", [=](const A& a) { return out(pose::transform_point(v(a, 0), v(a, 1), R(a, 2))); }},
      {"interpolate",
       [=](const A& a) {
         const auto r = pose::interpolate(v(a, 0), R(a, 1), v(a, 2), R(a, 3), a.s(4));
         return out(r.p, r.R);
       }},
      {"exp",
       [=](const A& a) {
         const auto r = pose::exp(v(a, 0));
         return out(r.p, r.R);
       }},
      {"log", [=](const A& a) { return out(pose::log(v(a, 0), R(a, 1))); }},
      {"to_matrix", [=](const A& a) { return out(pose::to_matrix(v(a, 0), R(a, 1))); }},
      {"from_matrix",
       [=](const A& a) {
         const auto r = pose::from_matrix(a.dyn(0, 4));
         return out(r.p, r.R);
       }},
      {"adjoint", [=](const A& a) { return out(pose::adjoint(v(a, 0), R(a, 1))); }},
  };
}

template <class S>
class Pose : public ::testing::Test {};
TYPED_TEST_SUITE(Pose, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

template <class S>
Mat3<S> some_R(S a, S b, S c) {
  return more_transformations::euler::R_bn(a, b, c);
}

}  // namespace

TYPED_TEST(Pose, AgreeWithPython) { mt_test::run_vectors<TypeParam>("pose", table<TypeParam>()); }

TYPED_TEST(Pose, ComposeAndInvertAreAGroup) {
  using S = TypeParam;
  const Vec3<S> p1(S(1), S(-2), S(3)), p2(S(0.5), S(4), S(-1));
  const Mat3<S> R1 = some_R<S>(0.1f, 0.2f, 0.3f), R2 = some_R<S>(-0.4f, 0.5f, 1.2f);
  const auto c = pose::compose(p1, R1, p2, R2);
  EXPECT_TRUE(c.p.isApprox(p1 + R1 * p2, S(10) * eps<S>()));
  EXPECT_TRUE(c.R.isApprox(R1 * R2, S(10) * eps<S>()));
  const auto i = pose::invert(p1, R1);
  const auto id = pose::compose(p1, R1, i.p, i.R);
  EXPECT_NEAR(id.p.norm(), S(0), S(50) * eps<S>());
  EXPECT_TRUE(id.R.isApprox(Mat3<S>::Identity(), S(50) * eps<S>()));
  // x -> p + R x, and the sensor lever arm
  const Vec3<S> x(S(1), S(0), S(0));
  EXPECT_TRUE(pose::transform_point(x, p1, R1).isApprox(p1 + R1 * x, S(10) * eps<S>()));
  const auto q = pose::compose(p1, R1, x, Mat3<S>::Identity());
  EXPECT_TRUE(q.p.isApprox(pose::transform_point(x, p1, R1), S(10) * eps<S>()));
}

TYPED_TEST(Pose, InterpolateEndsAndMidpoint) {
  using S = TypeParam;
  const Vec3<S> p1 = Vec3<S>::Zero(), p2(S(2), S(0), S(0));
  const Mat3<S> R1 = Mat3<S>::Identity(), R2 = rotations::Rz(S(1.5707963267948966));
  const auto a = pose::interpolate(p1, R1, p2, R2, S(0));
  const auto b = pose::interpolate(p1, R1, p2, R2, S(1));
  EXPECT_TRUE(a.R.isApprox(R1, S(10) * eps<S>()));
  EXPECT_TRUE(b.R.isApprox(R2, S(10) * eps<S>()));
  EXPECT_EQ(a.p, p1);
  EXPECT_TRUE(b.p.isApprox(p2, S(10) * eps<S>()));
  const auto m = pose::interpolate(p1, R1, p2, R2, S(0.5));
  EXPECT_NEAR(m.p(0), S(1), S(10) * eps<S>());
  EXPECT_NEAR(m.R(1, 0) * m.R(1, 0), S(0.5), S(10) * eps<S>());
}

TYPED_TEST(Pose, ExpAndLogAreInverse) {
  using S = TypeParam;
  const S tol = std::is_same<S, float>::value ? S(2e-5) : S(1e-11);
  for (double angle : {0.0, 1e-4, 0.03, 0.0501, 0.7, 2.0, 3.0}) {
    Vec6<S> xi;
    xi << S(1), S(-2), S(0.5), S(angle * 0.48), S(angle * -0.6), S(angle * 0.64);
    const auto g = pose::exp(xi);
    const Vec6<S> back = pose::log(g.p, g.R);
    EXPECT_TRUE(back.isApprox(xi, tol)) << "angle " << angle;
  }
  // pure translation: V = I
  Vec6<S> t;
  t << S(1), S(2), S(3), S(0), S(0), S(0);
  EXPECT_TRUE(pose::exp(t).p.isApprox(Vec3<S>(S(1), S(2), S(3)), S(10) * eps<S>()));
  // a quarter turn about z while moving along x for a unit time
  Vec6<S> q;
  q << S(1), S(0), S(0), S(0), S(0), S(1.5707963267948966);
  const auto e = pose::exp(q);
  EXPECT_NEAR(e.p(0), S(0.6366197723675814), S(10) * eps<S>());
  EXPECT_NEAR(e.p(1), S(0.6366197723675814), S(10) * eps<S>());
}

TYPED_TEST(Pose, MatrixFormAndItsChecks) {
  using S = TypeParam;
  const Vec3<S> p(S(1), S(2), S(3));
  const Mat3<S> R = some_R<S>(0.3f, -0.2f, 2.0f);
  Mat4<S> T = pose::to_matrix(p, R);
  EXPECT_EQ(T(3, 3), S(1));
  EXPECT_EQ(T.row(3).head(3).norm(), S(0));
  const auto back = pose::from_matrix(T);
  EXPECT_EQ(back.p, p);
  EXPECT_EQ(back.R, R);
  // T [x; 1] = [p + R x; 1] and T1 T2 is compose
  const auto c = pose::compose(p, R, p, R);
  const Mat4<S> TT = T * T;
  const Vec3<S> TTp = TT.template topRightCorner<3, 1>();
  EXPECT_TRUE(TTp.isApprox(c.p, S(10) * eps<S>()));
  Mat4<S> bad = T;
  bad(3, 0) = S(1e-3);
  EXPECT_THROW(pose::from_matrix(bad), std::invalid_argument);
  bad = T;
  bad.template topLeftCorner<3, 3>() *= S(1.01);
  EXPECT_THROW(pose::from_matrix(bad), std::invalid_argument);
  bad = T;
  bad(0, 0) = std::numeric_limits<S>::quiet_NaN();
  EXPECT_THROW(pose::from_matrix(bad), std::invalid_argument);
  bad = T;
  bad.template topLeftCorner<3, 3>().row(2) *= S(-1);  // a reflection
  EXPECT_THROW(pose::from_matrix(bad), std::invalid_argument);
  EXPECT_THROW(pose::from_matrix(Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Ones(3, 4).eval()), std::invalid_argument);
}

TYPED_TEST(Pose, AdjointTransfersTwistsAndObeysTheGroupLaws) {
  using S = TypeParam;
  const Vec3<S> p1(S(1), S(-2), S(3)), p2(S(0.5), S(4), S(-1));
  const Mat3<S> R1 = some_R<S>(0.1f, 0.2f, 0.3f), R2 = some_R<S>(-0.4f, 0.5f, 1.2f);
  const Mat6<S> A1 = pose::adjoint(p1, R1), A2 = pose::adjoint(p2, R2);
  const auto c = pose::compose(p1, R1, p2, R2);
  EXPECT_TRUE(pose::adjoint(c.p, c.R).isApprox(A1 * A2, S(1e3) * eps<S>()));
  const auto i = pose::invert(p1, R1);
  EXPECT_TRUE((pose::adjoint(i.p, i.R) * A1).isApprox(Mat6<S>::Identity(), S(1e3) * eps<S>()));
  const Mat3<S> top = A1.template topLeftCorner<3, 3>(), lower = A1.template bottomLeftCorner<3, 3>();
  EXPECT_TRUE(top.isApprox(R1, S(10) * eps<S>()));
  EXPECT_EQ(lower.norm(), S(0));
  // the wrench example of the documentation: a unit force along the body x axis, R = Rz(pi / 2), p = (1, 2, 3)
  const Mat3<S> Rz = rotations::Rz(S(1.5707963267948966));
  const Vec3<S> p(S(1), S(2), S(3));
  const auto inv = pose::invert(p, Rz);
  Vec6<S> w;
  w << S(1), S(0), S(0), S(0), S(0), S(0);
  const Vec6<S> W = pose::adjoint(inv.p, inv.R).transpose() * w;
  Vec6<S> expect;
  expect << S(0), S(1), S(0), S(-3), S(0), S(1);
  EXPECT_LT((W - expect).norm(), S(50) * eps<S>());
  // exp(Ad xi) = X exp(xi) X^-1: the rotation part is R Exp(phi) R^T
  Vec6<S> xi;
  xi << S(0.1), S(0.2), S(0.3), S(0.2), S(-0.1), S(0.4);
  const auto e = pose::exp(A1 * xi);
  const auto conj = pose::compose(p1, R1, pose::exp(xi).p, pose::exp(xi).R);
  const auto full = pose::compose(conj.p, conj.R, i.p, i.R);
  EXPECT_TRUE(e.R.isApprox(full.R, S(1e3) * eps<S>()));
  EXPECT_TRUE(e.p.isApprox(full.p, S(1e4) * eps<S>()));
}

TYPED_TEST(Pose, WrongSizesThrowAndFixedSizesWork) {
  using S = TypeParam;
  using Dyn = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  using DynM = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  EXPECT_THROW(pose::invert(Dyn::Ones(4).eval(), Mat3<S>::Identity().eval()), std::invalid_argument);
  EXPECT_THROW(pose::invert(Vec3<S>::Zero().eval(), DynM::Identity(2, 3).eval()), std::invalid_argument);
  EXPECT_THROW(pose::exp(Dyn::Ones(5).eval()), std::invalid_argument);
  EXPECT_NO_THROW(pose::adjoint(Dyn::Zero(3).eval(), DynM::Identity(3, 3).eval()));
}
