#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "more_transformations/constants.hpp"
#include "more_transformations/geodesic.hpp"
#include "vectors.hpp"

namespace geodesic = more_transformations::geodesic;
using more_transformations::Model;
using more_transformations::Unit;
using more_transformations::Wrap;

namespace {

template <class S>
bool is_float() {
  return std::is_same<S, float>::value;
}

// The option rows of the vector file are read through Args::opt, which has the row; a small adapter keeps the table
// as short as in the other modules.
template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto model = [](const A& a) { return a.opt("model", "sphere") == "wgs84" ? Model::wgs84 : Model::sphere; };
  auto radius = [](const A& a) { return static_cast<S>(a.num("radius", more_transformations::constants::EARTH_RADIUS_M)); };
  return {
      {"bearing_and_range",
       [=](const A& a) {
         const auto r = geodesic::bearing_and_range(a.s(0), a.s(1), a.s(2), a.s(3), model(a), radius(a), a.geodetic_unit(), a.wrap());
         return out(r.bearing, r.range);
       }},
      {"destination",
       [=](const A& a) {
         const auto r = geodesic::destination(a.s(0), a.s(1), a.s(2), a.s(3), model(a), radius(a), a.geodetic_unit());
         return out(r.lat, r.lon);
       }},
      {"dms_to_decimal",
       [](const A& a) { return out(a.count() == 2 ? geodesic::dms_to_decimal(a.s(0), a.s(1)) : geodesic::dms_to_decimal(a.s(0), a.s(1), a.s(2))); }},
      {"decimal_to_dms",
       [](const A& a) {
         const auto r = geodesic::decimal_to_dms(a.s(0));
         return out(r.degrees, static_cast<S>(r.minutes), r.seconds);
       }},
      {"decimal_to_dm",
       [](const A& a) {
         const auto r = geodesic::decimal_to_dm(a.s(0));
         return out(r.degrees, r.minutes);
       }},
  };
}

template <class S>
class Geodesic : public ::testing::Test {};
TYPED_TEST_SUITE(Geodesic, mt_test::Scalars, mt_test::ScalarNames);

}  // namespace

TYPED_TEST(Geodesic, AgreeWithPython) {
  // rows with a non-finite argument or a latitude beyond 90 degrees: Python 1.0.0 gave a value (or an error of another
  // kind), release 1.0.1 refuses them in both models
  const auto refused = [](const mt_test::Row& row) {
    if (row.function == "bearing_and_range") return mt_test::non_finite_or_beyond_pole(row, 4, {0, 2}, std::is_same<TypeParam, float>::value);
    if (row.function == "destination") return mt_test::non_finite_or_beyond_pole(row, 4, {0}, std::is_same<TypeParam, float>::value);
    return false;
  };
  mt_test::run_vectors<TypeParam>("geodesic", table<TypeParam>(), {}, refused);
}

TYPED_TEST(Geodesic, CoincidentPointsHaveBearingAndRangeZeroInBothModels) {
  using S = TypeParam;
  const S cases[][4] = {{10, 20, 10, 20}, {-10, 20, -10, 20}, {90, 5, 90, -70}, {-90, 0, -90, 45}, {10, 180, 10, -180},
                        {10, 0, 10, 360}, {0, S(179.5), 0, S(-180.5)}};
  for (const auto& c : cases) {
    for (const Model m : {Model::sphere, Model::wgs84}) {
      const auto r = geodesic::bearing_and_range(c[0], c[1], c[2], c[3], m);
      EXPECT_EQ(r.bearing, S(0));
      EXPECT_EQ(r.range, S(0));
    }
  }
  const auto rad = geodesic::bearing_and_range(S(0.2), S(2 * M_PI), S(0.2), S(0), Model::sphere, S(6371000), Unit::rad);
  EXPECT_EQ(rad.range, S(0));
}

TYPED_TEST(Geodesic, MeridianArcsOfWgs84) {
  using S = TypeParam;
  const S tol = is_float<S>() ? S(20) : S(1e-3);
  // the quarter meridian of WGS-84 is 10 001 965.729 m, and the half meridian 20 003 931.459 m (Torge and Mueller,
  // Geodesy, 4th ed., 2012, table of the reference ellipsoids)
  const auto pole = geodesic::bearing_and_range(S(90), S(0), S(0), S(0), Model::wgs84);
  EXPECT_NEAR(pole.range, S(10001965.729), tol);
  EXPECT_EQ(pole.bearing, S(0));
  const auto half = geodesic::bearing_and_range(S(-90), S(0), S(90), S(0), Model::wgs84);
  EXPECT_NEAR(half.range, S(20003931.459), tol * 2);
  // one degree of latitude at the equator is 110 574.3 m on the ellipsoid
  const auto deg = geodesic::bearing_and_range(S(1), S(0), S(0), S(0), Model::wgs84);
  EXPECT_NEAR(deg.range, S(110574.3), is_float<S>() ? S(1) : S(0.1));
  // the equator: a lambda_12 (the geodesic runs along it)
  const auto eq = geodesic::bearing_and_range(S(0), S(90), S(0), S(0), Model::wgs84);
  EXPECT_NEAR(eq.range, S(6378137.0 * M_PI / 2), is_float<S>() ? S(2) : S(1e-6));
  EXPECT_NEAR(eq.bearing, S(90), S(1e-4));
}

TYPED_TEST(Geodesic, VincentyFlindersPeakToBuninyong) {
  using S = TypeParam;
  // Vincenty (1975), Survey Review 23(176), 88-93: Flinders Peak to Buninyong, 54 972.271 m, azimuth
  // 306 deg 52' 05.37''. Karney (2013) solves the same inverse problem; the two agree to the 1 mm of the printed value.
  const S lat1 = S(-(37.0 + 57.0 / 60 + 3.72030 / 3600)), lon1 = S(144.0 + 25.0 / 60 + 29.52440 / 3600);
  const S lat2 = S(-(37.0 + 39.0 / 60 + 10.15610 / 3600)), lon2 = S(143.0 + 55.0 / 60 + 35.38390 / 3600);
  const auto r = geodesic::bearing_and_range(lat2, lon2, lat1, lon1, Model::wgs84, S(0) + S(6371000), Unit::deg, Wrap::positive);
  EXPECT_NEAR(r.range, S(54972.271), is_float<S>() ? S(2) : S(2e-3));
  EXPECT_NEAR(r.bearing, S(306.0 + 52.0 / 60 + 5.37 / 3600), is_float<S>() ? S(2e-3) : S(2e-5));
}

TYPED_TEST(Geodesic, DirectAndInverseAreInverses) {
  using S = TypeParam;
  const double tol_m = is_float<S>() ? 30.0 : 1e-6;
  const double tol_deg = is_float<S>() ? 3e-4 : 1e-9;
  const S pts[][4] = {{63.4f, 10.4f, 63.5f, 10.9f}, {-33.9f, 151.2f, 35.7f, 139.7f}, {0, 0, 10, 100}, {80, 20, 80, -160},
                      {-60, 150, 60, -30}, {10, 179, -10, -178}};
  for (const auto& p : pts) {
    const auto br = geodesic::bearing_and_range(p[2], p[3], p[0], p[1], Model::wgs84, S(6371000), Unit::deg, Wrap::positive);
    const auto ll = geodesic::destination(p[0], p[1], br.bearing, br.range, Model::wgs84);
    EXPECT_NEAR(ll.lat, p[2], tol_deg);
    double dlon = std::fmod(static_cast<double>(ll.lon) - p[3], 360.0);
    if (dlon > 180) dlon -= 360;
    if (dlon < -180) dlon += 360;
    EXPECT_NEAR(dlon, 0.0, tol_deg);
    const auto back = geodesic::bearing_and_range(ll.lat, ll.lon, p[0], p[1], Model::wgs84);
    EXPECT_NEAR(back.range, br.range, tol_m);
  }
}

TYPED_TEST(Geodesic, DestinationLongitudeIsInHalfOpenInterval) {
  using S = TypeParam;
  const auto east = geodesic::destination(S(0), S(179.9), S(90), S(50000), Model::wgs84);
  EXPECT_LT(east.lon, S(0));
  EXPECT_GE(east.lon, S(-180));
  const auto edge = geodesic::destination(S(0), S(180), S(0), S(0), Model::wgs84);
  EXPECT_EQ(edge.lon, S(-180));
  const auto sph = geodesic::destination(S(0), S(0), S(90), S(0), Model::sphere);
  EXPECT_EQ(sph.lat, S(0));
  EXPECT_EQ(sph.lon, S(0));
}

TYPED_TEST(Geodesic, SphereDocumentedExamples) {
  using S = TypeParam;
  const auto r = geodesic::bearing_and_range(S(1), S(0), S(0), S(0));
  EXPECT_NEAR(r.bearing, S(0), S(1e-5));
  EXPECT_NEAR(r.range, S(111195), S(1));
  const auto e = geodesic::bearing_and_range(S(0), S(-1), S(0), S(0));
  EXPECT_EQ(e.bearing, S(-90));
  EXPECT_EQ(geodesic::bearing_and_range(S(0), S(-1), S(0), S(0), Model::sphere, S(6371000), Unit::deg, Wrap::positive).bearing, S(270));
  EXPECT_EQ(geodesic::bearing_and_range(S(0), S(1), S(0), S(0), Model::wgs84).bearing, S(90));
  const auto d = geodesic::destination(S(0), S(0), S(90), S(111194.93));
  EXPECT_NEAR(d.lat, S(0), S(1e-5));
  EXPECT_NEAR(d.lon, S(1), S(1e-4));
}

TYPED_TEST(Geodesic, NonPositiveRadiusAndNonFiniteAnglesThrow) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  for (const S radius : {S(0), S(-1), nan, inf}) {
    EXPECT_THROW(geodesic::destination(S(0), S(0), S(0), S(1), Model::sphere, radius), std::invalid_argument);
    EXPECT_THROW(geodesic::bearing_and_range(S(0), S(0), S(1), S(1), Model::sphere, radius), std::invalid_argument);
    EXPECT_NO_THROW(geodesic::bearing_and_range(S(0), S(0), S(1), S(1), Model::wgs84, radius));
  }
  EXPECT_THROW(geodesic::bearing_and_range(nan, S(0), S(1), S(1), Model::wgs84), std::invalid_argument);
  EXPECT_THROW(geodesic::bearing_and_range(S(0), inf, S(1), S(1), Model::wgs84), std::invalid_argument);
  EXPECT_THROW(geodesic::destination(S(0), S(0), nan, S(1), Model::wgs84), std::invalid_argument);
  EXPECT_THROW(geodesic::bearing_and_range(nan, S(0), S(1), S(1)), std::invalid_argument);  // the sphere refuses nan too (1.0.1)
  EXPECT_THROW(geodesic::decimal_to_dms(nan), std::invalid_argument);
  EXPECT_THROW(geodesic::decimal_to_dm(inf), std::invalid_argument);
}

TYPED_TEST(Geodesic, DegreeFormats) {
  using S = TypeParam;
  EXPECT_EQ(geodesic::dms_to_decimal(S(-0.0), S(30)), S(-0.5));
  EXPECT_EQ(geodesic::dms_to_decimal(S(0.0), S(30)), S(0.5));
  EXPECT_NEAR(geodesic::dms_to_decimal(S(63), S(25), S(48)), S(63.43), S(1e-5));
  const auto neg = geodesic::decimal_to_dms(S(-63.5));
  EXPECT_EQ(neg.degrees, S(-63));
  EXPECT_EQ(neg.minutes, 30);
  EXPECT_EQ(neg.seconds, S(0));
  const auto half = geodesic::decimal_to_dms(S(-0.5));
  EXPECT_TRUE(std::signbit(half.degrees));
  EXPECT_EQ(half.minutes, 30);
  const auto dm = geodesic::decimal_to_dm(S(63.5));
  EXPECT_EQ(dm.degrees, S(63));
  EXPECT_EQ(dm.minutes, S(30));
  const auto back = geodesic::decimal_to_dms(geodesic::dms_to_decimal(S(63), S(25), S(48)));
  EXPECT_EQ(back.degrees, S(63));
  EXPECT_EQ(back.minutes, 25);
  EXPECT_NEAR(back.seconds, S(48), S(is_float<S>() ? 6e-3 : 1e-9));
}

// Python 1.0.1, both models: a latitude, longitude, bearing or distance that is nan or infinite, or a latitude beyond
// 90 degrees (pi / 2 radians), is refused, the poles are accepted.
TYPED_TEST(Geodesic, RefuseNonFiniteInputAndALatitudeBeyondNinetyDegrees) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  for (const Model model : {Model::sphere, Model::wgs84}) {
    const S base[4] = {S(10), S(20), S(30), S(40)};  // lat, lon, lat0, lon0
    const struct { int index; S value; } bad[] = {{0, nan}, {0, S(90.1)}, {0, -inf}, {1, nan}, {1, inf}, {2, S(91)}, {3, -inf}};
    for (const auto& b : bad) {
      S a[4] = {base[0], base[1], base[2], base[3]};
      a[b.index] = b.value;
      EXPECT_THROW(geodesic::bearing_and_range(a[0], a[1], a[2], a[3], model), std::invalid_argument);
    }
    const S dbase[4] = {S(10), S(20), S(30), S(1000)};  // lat0, lon0, bearing, distance
    const struct { int index; S value; } dbad[] = {{0, nan}, {0, S(-90.5)}, {1, inf}, {2, nan}, {2, inf}, {3, nan}, {3, -inf}};
    for (const auto& b : dbad) {
      S a[4] = {dbase[0], dbase[1], dbase[2], dbase[3]};
      a[b.index] = b.value;
      EXPECT_THROW(geodesic::destination(a[0], a[1], a[2], a[3], model), std::invalid_argument);
    }
    // the limit is the binary64 pi / 2 in radians: a number above it is refused, the poles in degrees are accepted
    EXPECT_THROW(geodesic::destination(S(1.5707965), S(0), S(0), S(1), model, S(6371000), Unit::rad), std::invalid_argument);
    EXPECT_THROW(geodesic::bearing_and_range(S(1.5707965), S(0), S(0), S(0), model, S(6371000), Unit::rad), std::invalid_argument);
    EXPECT_GT(geodesic::bearing_and_range(S(90), S(0), S(-90), S(0), model).range, S(1.9e7));
    EXPECT_NEAR(geodesic::destination(S(90), S(0), S(0), S(1), model).lat, S(90), S(1e-3));
    EXPECT_NO_THROW(geodesic::destination(S(1.5707), S(0), S(0), S(1), model, S(6371000), Unit::rad));
  }
}
