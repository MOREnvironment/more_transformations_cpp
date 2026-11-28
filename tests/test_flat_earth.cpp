#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "more_transformations/ecef.hpp"
#include "more_transformations/flat_earth.hpp"
#include "vectors.hpp"

namespace ecef = more_transformations::ecef;
namespace flat_earth = more_transformations::flat_earth;
using more_transformations::Unit;
using more_transformations::Vec3;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto unit = [](const A& a) { return a.geodetic_unit(); };
  return {
      {"llh_to_ned",
       [=](const A& a) { return out(flat_earth::llh_to_ned(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"ned_to_llh",
       [=](const A& a) {
         const auto r = flat_earth::ned_to_llh(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a));
         return out(r.lat, r.lon, r.h);
       }},
      {"llh_to_enu",
       [=](const A& a) { return out(flat_earth::llh_to_enu(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a))); }},
      {"enu_to_llh",
       [=](const A& a) {
         const auto r = flat_earth::enu_to_llh(a.s(0), a.s(1), a.s(2), a.s(3), a.s(4), a.s(5), unit(a));
         return out(r.lat, r.lon, r.h);
       }},
  };
}

template <class S>
class FlatEarth : public ::testing::Test {};
TYPED_TEST_SUITE(FlatEarth, mt_test::Scalars, mt_test::ScalarNames);

}  // namespace

TYPED_TEST(FlatEarth, AgreeWithPython) { mt_test::run_vectors<TypeParam>("flat_earth", table<TypeParam>()); }

TYPED_TEST(FlatEarth, DocumentedExamples) {
  using S = TypeParam;
  const auto up = flat_earth::ned_to_llh(S(1000), S(0), S(0), S(63), S(10), S(0));
  EXPECT_NEAR(up.lat, S(63.009), S(1e-4));
  EXPECT_EQ(up.lon, S(10));
  // two points either side of the date line are 222.6 m apart (0.002 degree of longitude on the equator)
  const Vec3<S> ned = flat_earth::llh_to_ned(S(0), S(-179.999), S(0), S(0), S(179.999), S(0));
  EXPECT_NEAR(ned(1), S(222.6), S(std::is_same<S, float>::value ? 3.0 : 0.1));  // binary32: 1.7 m per ulp of 179.999
  const Vec3<S> enu = flat_earth::llh_to_enu(S(63), S(10.001), S(0), S(63), S(10), S(0));
  EXPECT_NEAR(enu(0), S(51), S(0.5));
  EXPECT_NEAR(enu(1), S(0), S(1e-3));
}

TYPED_TEST(FlatEarth, RoundTripAndAgreementWithTheExactMapAtShortRange) {
  using S = TypeParam;
  const S tol_m = std::is_same<S, float>::value ? S(2) : S(1e-6);
  const S lat0 = S(63), lon0 = S(10), h0 = S(5);
  const auto llh = flat_earth::enu_to_llh(S(120), S(-80), S(7), lat0, lon0, h0);
  const Vec3<S> enu = flat_earth::llh_to_enu(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  EXPECT_NEAR(enu(0), S(120), tol_m);
  EXPECT_NEAR(enu(1), S(-80), tol_m);
  EXPECT_NEAR(enu(2), S(7), tol_m);
  // against the exact map: a few centimetres over 100 m (binary32: its metre resolution)
  const Vec3<S> exact = ecef::llh_to_ned(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  const Vec3<S> approx = flat_earth::llh_to_ned(llh.lat, llh.lon, llh.h, lat0, lon0, h0);
  const S limit = std::is_same<S, float>::value ? S(8) : S(0.05);
  EXPECT_LT((exact - approx).norm(), limit);
}

TYPED_TEST(FlatEarth, LongitudeStaysInHalfOpenInterval) {
  using S = TypeParam;
  // 2 km east of 179.999 E is past the date line: the longitude comes back near -180, never above 180
  const auto r = flat_earth::ned_to_llh(S(0), S(2000), S(0), S(0), S(179.999), S(0));
  EXPECT_LT(r.lon, S(-179));
  EXPECT_GT(r.lon, S(-180) - S(1e-3));
}
