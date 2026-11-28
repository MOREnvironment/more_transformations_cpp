#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <stdexcept>

#include <gtest/gtest.h>

#include "more_transformations/constants.hpp"
#include "more_transformations/ecef.hpp"
#include "vectors.hpp"

namespace ecef = more_transformations::ecef;
namespace constants = more_transformations::constants;
using more_transformations::Mat3;
using more_transformations::Unit;
using more_transformations::Vec3;
using more_transformations::Wrap;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto unit = [](const A& a) { return a.geodetic_unit(); };
  // the optional tolerance of the three functions that iterate: Python's default (1e-12) unless the row has one
  auto tol = [](const A& a) {
    return a.has("tol") ? static_cast<S>(a.num("tol", 0.0)) : more_transformations::detail::rounding_tol<S>(1e-12);
  };
  auto wrap = [](const A& a) { return a.wrap(); };
  return {
      {"llh_to_ecef", [=](const A& a) { return out(ecef::llh_to_ecef(a.s(0), a.s(1), a.s(2), unit(a))); }},
      {"ecef_to_llh",
       [=](const A& a) {
         const auto r = ecef::ecef_to_llh(a.s(0), a.s(1), a.s(2), tol(a), unit(a));
         return out(r.lat, r.lon, r.h);
       }},
      {"R_ecef_ned", [=](const A& a) { return out(ecef::R_ecef_ned(a.s(0), a.s(1), unit(a))); }},
      {"R_ned_ecef", [=](const A& a) { return out(ecef::R_ned_ecef(a.s(0), a.s(1), unit(a))); }},
      {"ecef_to_ned",
       [=](const A& a) { return out(ecef::ecef_to_ned(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"ned_to_ecef",
       [=](const A& a) { return out(ecef::ned_to_ecef(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"llh_to_ned",
       [=](const A& a) { return out(ecef::llh_to_ned(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"ned_to_llh",
       [=](const A& a) {
         const auto r = ecef::ned_to_llh(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), tol(a), unit(a));
         return out(r.lat, r.lon, r.h);
       }},
      {"llh_to_enu",
       [=](const A& a) { return out(ecef::llh_to_enu(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"enu_to_llh",
       [=](const A& a) {
         const auto r = ecef::enu_to_llh(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), tol(a), unit(a));
         return out(r.lat, r.lon, r.h);
       }},
      {"bearing_and_range",
       [=](const A& a) {
         const auto r = ecef::bearing_and_range(a.s(0), a.s(1), a.s(2), a.s(3), unit(a), wrap(a));
         return out(r.bearing, r.range);
       }},
      {"geocentric_latitude",
       [=](const A& a) {
         return out(a.count() > 1 ? ecef::geocentric_latitude(a.s(0), a.s(1), unit(a))
                                  : ecef::geocentric_latitude(a.s(0), S(0), unit(a)));
       }},
      {"gravity", [=](const A& a) { return out(ecef::gravity(a.s(0), unit(a))); }},
      {"earth_rate_ned", [=](const A& a) { return out(ecef::earth_rate_ned(a.s(0), unit(a))); }},
      {"radii_of_curvature",
       [=](const A& a) {
         const auto r = ecef::radii_of_curvature(a.s(0), unit(a));
         return out(r.Rn, r.Rm);
       }},
  };
}

template <class S>
class Ecef : public ::testing::Test {};
TYPED_TEST_SUITE(Ecef, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr S eps() {
  return std::numeric_limits<S>::epsilon();
}

}  // namespace

TYPED_TEST(Ecef, AgreeWithPython) {
  // rows of ecef_to_llh with a coordinate beyond 1e100 m or nan: 1.0.0 returned a value or another error, 1.0.1 refuses
  const auto overflowing = [](const mt_test::Row& row) {
    if (row.function != "ecef_to_llh" || row.args.size() < 3) return false;
    for (int i = 0; i < 3; ++i)
      if (!row.args[i].empty() && !(std::abs(row.args[i][0]) <= 1e100)) return true;
    return false;
  };
  mt_test::run_vectors<TypeParam>("ecef", table<TypeParam>(), {}, overflowing);
}

TYPED_TEST(Ecef, EquatorAndPoleClosedForms) {
  using S = TypeParam;
  const Vec3<S> eq = ecef::llh_to_ecef(S(0), S(0), S(0));
  EXPECT_EQ(eq(0), S(constants::WGS84_A));
  EXPECT_EQ(eq(1), S(0));
  EXPECT_EQ(eq(2), S(0));
  const Vec3<S> pole = ecef::llh_to_ecef(S(90), S(0), S(0));
  const double single = std::is_same<S, float>::value ? 1.0 : 0.0;
  EXPECT_NEAR(pole(0), S(0), S(single ? 1.0 : 1e-6));  // cos(pi/2) is 6e-17 (binary32: -4e-8), times 6.4e6 m
  EXPECT_NEAR(pole(2), S(constants::WGS84_B), S(single ? 1.0 : 1e-6));
}

TYPED_TEST(Ecef, RoundTripsAndTheDirectionOfNorth) {
  using S = TypeParam;
  const S tol_m = std::is_same<S, float>::value ? S(8) : S(1e-6);
  const S lat0 = S(63.4), lon0 = S(10.4), h0 = S(20);
  const Vec3<S> ned(S(1000), S(-500), S(30));
  const auto llh = ecef::ned_to_llh(ned(0), ned(1), ned(2), lat0, lon0, h0);
  const Vec3<S> back = ecef::llh_to_ned(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  EXPECT_NEAR(back(0), ned(0), tol_m);
  EXPECT_NEAR(back(1), ned(1), tol_m);
  EXPECT_NEAR(back(2), ned(2), tol_m);
  // 1000 m north is a latitude increase, and the first row of R_ecef_ned (north in ECEF) has no component against it
  EXPECT_GT(ecef::ned_to_llh(S(1000), S(0), S(0), lat0, lon0, h0).lat, lat0);
  const Mat3<S> R = ecef::R_ecef_ned(lat0, lon0);
  EXPECT_TRUE((R * R.transpose()).isApprox(Mat3<S>::Identity(), S(10) * eps<S>()));
  EXPECT_NEAR(R.determinant(), S(1), S(10) * eps<S>());
  EXPECT_EQ(ecef::R_ned_ecef(lat0, lon0), R.transpose());
  // ENU is the NED swap
  const Vec3<S> enu = ecef::llh_to_enu(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  const Vec3<S> ned2 = ecef::llh_to_ned(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  EXPECT_EQ(enu(0), ned2(1));
  EXPECT_EQ(enu(1), ned2(0));
  EXPECT_EQ(enu(2), -ned2(2));
}

TYPED_TEST(Ecef, EarthCentreAndPolarAxis) {
  using S = TypeParam;
  const auto c = ecef::ecef_to_llh(S(0), S(0), S(0));
  EXPECT_EQ(c.lat, S(0));
  EXPECT_EQ(c.lon, S(0));
  EXPECT_EQ(c.h, -S(constants::WGS84_A));
  const S b = S(constants::WGS84_B);
  const auto n = ecef::ecef_to_llh(S(0), S(0), b + S(1000));
  EXPECT_NEAR(n.lat, S(90), S(1e-4));
  EXPECT_EQ(n.lon, S(0));
  EXPECT_NEAR(n.h, S(1000), S(2));
  const auto s = ecef::ecef_to_llh(S(0), S(0), -(b + S(1000)));
  EXPECT_NEAR(s.lat, S(-90), S(1e-4));
}

TYPED_TEST(Ecef, HeightDomainAndTolerance) {
  using S = TypeParam;
  const Vec3<S> p = ecef::llh_to_ecef(S(10), S(20), S(-1.5e5));
  EXPECT_THROW(ecef::ecef_to_llh(p(0), p(1), p(2)), std::domain_error);
  const Vec3<S> q = ecef::llh_to_ecef(S(63.4), S(10.4), S(20));
  EXPECT_THROW(ecef::ecef_to_llh(q(0), q(1), q(2), S(-1e-12)), std::invalid_argument);
  EXPECT_THROW(ecef::ecef_to_llh(q(0), q(1), q(2), std::numeric_limits<S>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(ecef::ecef_to_llh(q(0), q(1), q(2), std::numeric_limits<S>::infinity()), std::invalid_argument);
  // tol = 0 asks for a step of exactly 0: it converges or reports the non-convergence, nothing else
  try {
    (void)ecef::ecef_to_llh(q(0), q(1), q(2), S(0));
  } catch (const std::domain_error&) {
  }
  EXPECT_THROW(ecef::ecef_to_llh(std::numeric_limits<S>::quiet_NaN(), S(0), S(0)), std::invalid_argument);
}

// Python 1.0.1: a coordinate that is nan or larger than 1e100 m would overflow the squares of the iteration. In float
// every finite number is inside the bound, so only an infinity or nan is refused; the decision is taken in double.
TYPED_TEST(Ecef, RefusesACoordinateThatWouldOverflowTheIteration) {
  using S = TypeParam;
  const S inf = std::numeric_limits<S>::infinity(), nan = std::numeric_limits<S>::quiet_NaN();
  const S big = S(1e30);
  for (const auto& p : {Vec3<S>(inf, S(0), S(0)), Vec3<S>(S(0), -inf, S(0)), Vec3<S>(nan, S(0), S(0)),
                        Vec3<S>(S(0), S(0), nan)})
    EXPECT_THROW(ecef::ecef_to_llh(p(0), p(1), p(2)), std::invalid_argument);
  if (std::is_same<S, double>::value) {
    EXPECT_THROW(ecef::ecef_to_llh(S(1.4e154), S(0), S(0)), std::invalid_argument);
    EXPECT_THROW(ecef::ecef_to_llh(S(0), S(-1e200), S(0)), std::invalid_argument);
    EXPECT_THROW(ecef::ecef_to_llh(S(1e101), S(0), S(0)), std::invalid_argument);
    EXPECT_THROW(ecef::ecef_to_llh(S(1), S(1), S(1e150)), std::invalid_argument);
  }
  // far inside the bound, Python returns h = x - a
  EXPECT_NEAR(static_cast<double>(ecef::ecef_to_llh(S(1e9), S(0), S(0)).h), 1e9 - 6378137.0, 1e9 * 1e-5);
  EXPECT_NO_THROW(ecef::ecef_to_llh(big, S(0), S(0)));  // inside the bound, no overflow in float either
}

TYPED_TEST(Ecef, BearingGravityAndRadii) {
  using S = TypeParam;
  const auto north = ecef::bearing_and_range(S(63.5), S(10.4), S(63.4), S(10.4));
  EXPECT_NEAR(north.bearing, S(0), S(1e-3));
  EXPECT_NEAR(north.range, S(11147), S(5));  // 0.1 degree of meridian arc at 63.4 N (R_M = 6.39e6 m)
  const auto west = ecef::bearing_and_range(S(63.4), S(10.3), S(63.4), S(10.4), Unit::deg, Wrap::positive);
  EXPECT_NEAR(west.bearing, S(270), S(0.05));
  EXPECT_NEAR(ecef::gravity(S(0)), S(constants::GRAVITY_EQUATOR), S(1e-6));
  EXPECT_NEAR(ecef::gravity(S(90)), S(9.8321849378), S(1e-5));  // WGS-84 polar normal gravity, NIMA TR8350.2
  const auto r = ecef::radii_of_curvature(S(0));
  EXPECT_NEAR(r.Rn / S(1e6), S(constants::WGS84_A) / S(1e6), S(1e-6));
  EXPECT_LT(r.Rm, r.Rn);
  const Vec3<S> w = ecef::earth_rate_ned(S(90));
  EXPECT_NEAR(w(0), S(0), S(1e-9));
  EXPECT_NEAR(w(2), -S(constants::WGS84_OMEGA_E), S(1e-9));
  EXPECT_NEAR(ecef::geocentric_latitude(S(45)), S(44.8076), S(1e-3));
  EXPECT_EQ(ecef::geocentric_latitude(S(90), S(0)), ecef::geocentric_latitude(S(90)));
}

// The refusal of a point below the height domain is a decision, taken from the exact input in double: float and double
// refuse the points Python refuses (tests/data/ecef_refusals.csv, tools/generate_ecef_refusals.py).
TYPED_TEST(Ecef, RefusesTheSamePointsAsPythonNearTheLowerHeightBound) {
  using S = TypeParam;
  std::ifstream in(std::string(MORE_TRANSFORMATIONS_TEST_DATA) + "/ecef_refusals.csv");
  ASSERT_TRUE(in.good());
  std::string line;
  int points = 0, refused = 0, wrong = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line[0] == 'x') continue;
    std::istringstream row(line);
    std::string f[4];
    for (auto& field : f) std::getline(row, field, ',');
    const S x = static_cast<S>(std::strtod(f[0].c_str(), nullptr));
    const S y = static_cast<S>(std::strtod(f[1].c_str(), nullptr));
    const S z = static_cast<S>(std::strtod(f[2].c_str(), nullptr));
    ASSERT_EQ(static_cast<double>(x), std::strtod(f[0].c_str(), nullptr));  // the file holds binary32-exact numbers
    const bool python_refuses = f[3] == "1";
    bool refuses = false;
    try {
      ecef::ecef_to_llh(x, y, z);
    } catch (const std::domain_error&) {
      refuses = true;
    }
    ++points;
    refused += python_refuses;
    wrong += refuses != python_refuses;
  }
  EXPECT_EQ(points, 1501);
  EXPECT_GT(refused, 600);
  EXPECT_LT(refused, 900);
  EXPECT_EQ(wrong, 0);
}

TYPED_TEST(Ecef, AcceptsAPointInsideTheHeightDomainThatBinary32RoundingPutsOutside) {
  using S = TypeParam;
  // Python: height -99999.88 m, 0.12 m inside the bound; the same numbers are exact in float and in double
  const auto r = ecef::ecef_to_llh(S(-5637869.5), S(1716738.125), S(2156478.5));
  EXPECT_NEAR(static_cast<double>(r.lat), 20.224634464662586, 1e-5);
  EXPECT_NEAR(static_cast<double>(r.lon), 163.06444367740627, 1e-5);
  EXPECT_NEAR(static_cast<double>(r.h), -99999.88043395057, 8.0);
}
