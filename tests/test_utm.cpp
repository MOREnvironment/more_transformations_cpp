#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

#include "more_transformations/utm.hpp"
#include "vectors.hpp"

namespace utm = more_transformations::utm;
using more_transformations::Unit;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto zone = [](const A& a) { return a.has("zone") ? std::optional<int>(static_cast<int>(a.num("zone", 0.0))) : std::nullopt; };
  return {
      {"from_llh",
       [=](const A& a) {
         const auto r = utm::from_llh(a.s(0), a.s(1), a.geodetic_unit(), zone(a));
         return out(r.northing, r.easting, static_cast<double>(r.zone), static_cast<double>(r.north));
       }},
      {"to_llh",
       [=](const A& a) {
         const auto r = utm::to_llh(a.s(0), a.s(1), static_cast<int>(a.s(2)), a.s(3) != S(0), a.geodetic_unit());
         return out(r.lat, r.lon);
       }},
      {"distance",
       [=](const A& a) {
         return out(utm::distance(a.s(0), a.s(1), static_cast<int>(a.s(2)), a.s(3) != S(0), a.s(4), a.s(5),
                                  static_cast<int>(a.s(6)), a.s(7) != S(0)));
       }},
  };
}

template <class S>
class Utm : public ::testing::Test {};
TYPED_TEST_SUITE(Utm, mt_test::Scalars, mt_test::ScalarNames);

/// Clarke 1866, the ellipsoid of Snyder's worked example (1987, Appendix A, p. 269): a = 6378206.4 m, e^2 = 0.00676866.
template <class S>
utm::Ellipsoid<S> clarke_1866() {
  return {S(6378206.4), S(0.00676866)};
}

template <class S>
constexpr bool single() {
  return std::is_same<S, float>::value;
}

}  // namespace

TYPED_TEST(Utm, AgreeWithPython) {
  // rows of from_llh with a longitude that is nan or infinite: 1.0.0 returned a value or another error, 1.0.1 refuses
  const auto non_finite_longitude = [](const mt_test::Row& row) {
    return row.function == "from_llh" && row.args.size() >= 2 && !row.args[1].empty() && !std::isfinite(row.args[1][0]);
  };
  mt_test::run_vectors<TypeParam>("utm", table<TypeParam>(), {}, non_finite_longitude);
}

// Snyder (1987), Appendix A, Transverse Mercator (ellipsoid), forward equations, pp. 269-270: Clarke 1866, 40 30' N,
// 73 30' W gives x = 127,106.5 m and y = 4,484,124.4 m, with the UTM zone-18 parameters (origin 75 W, k0 = 0.9996);
// the false easting of 500,000 m is added by the projection. In binary32 the northing has a resolution of 0.5 m.
TYPED_TEST(Utm, ForwardMatchesSnydersWorkedExample) {
  using S = TypeParam;
  const auto r = utm::from_llh(S(40.5), S(-73.5), Unit::deg, std::nullopt, clarke_1866<S>());
  const double atol = single<S>() ? 1.0 : 0.06;
  EXPECT_EQ(r.zone, 18);
  EXPECT_TRUE(r.north);
  EXPECT_NEAR(static_cast<double>(r.easting) - 500000.0, 127106.5, atol);
  EXPECT_NEAR(static_cast<double>(r.northing), 4484124.4, atol);
}

// Snyder (1987), Appendix A, inverse equations, pp. 270-271: x = 127,106.5 m, y = 4,484,124.4 m give 40 30' N and
// 73 30' W (printed to seven decimals as 40.5000000 and -73.5).
TYPED_TEST(Utm, InverseMatchesSnydersWorkedExample) {
  using S = TypeParam;
  const auto r = utm::to_llh(S(4484124.4), S(500000.0 + 127106.5), 18, true, Unit::deg, clarke_1866<S>());
  const double atol = single<S>() ? 1e-4 : 1e-6;  // binary32: 0.5 m of northing is 4.5e-6 degrees
  EXPECT_NEAR(static_cast<double>(r.lat), 40.5, atol);
  EXPECT_NEAR(static_cast<double>(r.lon), -73.5, atol);
}

TYPED_TEST(Utm, WgsIsTheDefaultEllipsoid) {
  using S = TypeParam;
  const auto a = utm::from_llh(S(63.4), S(10.4));
  const auto b = utm::from_llh(S(63.4), S(10.4), Unit::deg, std::nullopt, utm::wgs84<S>());
  EXPECT_EQ(a.northing, b.northing);
  EXPECT_EQ(a.easting, b.easting);
  // the documented example: 63.4 N, 10.4 E is zone 32 north, 7030921.4 m, 569937.4 m
  EXPECT_EQ(a.zone, 32);
  EXPECT_TRUE(a.north);
  EXPECT_NEAR(static_cast<double>(a.northing), 7030921.4, single<S>() ? 1.0 : 0.1);
  EXPECT_NEAR(static_cast<double>(a.easting), 569937.4, single<S>() ? 1.0 : 0.1);
}

TYPED_TEST(Utm, RoundTripAndTheCentralMeridian) {
  using S = TypeParam;
  const double tol_deg = single<S>() ? 2e-4 : 1e-8;
  const auto r = utm::from_llh(S(63.4), S(10.4));
  const auto back = utm::to_llh(r.northing, r.easting, r.zone, r.north);
  EXPECT_NEAR(static_cast<double>(back.lat), 63.4, tol_deg);
  EXPECT_NEAR(static_cast<double>(back.lon), 10.4, tol_deg);
  // zone 32 has its central meridian at 9 E: the easting is the false easting
  EXPECT_NEAR(static_cast<double>(utm::from_llh(S(60), S(9)).easting), 500000.0, single<S>() ? 0.5 : 1e-6);
  // southern hemisphere: the false northing of 10 000 000 m
  const auto s = utm::from_llh(S(-33.9), S(151.2));
  EXPECT_FALSE(s.north);
  EXPECT_EQ(s.zone, 56);
  EXPECT_GT(s.northing, S(5e6));
  const auto sb = utm::to_llh(s.northing, s.easting, s.zone, s.north);
  EXPECT_NEAR(static_cast<double>(sb.lat), -33.9, tol_deg);
}

TYPED_TEST(Utm, ZonesAndTheDateLine) {
  using S = TypeParam;
  EXPECT_EQ(utm::from_llh(S(10), S(180)).zone, 1);   // 180 is -180
  EXPECT_EQ(utm::from_llh(S(10), S(-180)).zone, 1);
  EXPECT_EQ(utm::from_llh(S(10), S(179.99)).zone, 60);
  EXPECT_EQ(utm::from_llh(S(10), S(6)).zone, 32);    // a boundary belongs to the zone east of it
  // a forced zone across the date line takes the short way: 179.9 in zone 1 equals -179.9 in zone 60, mirrored
  const auto n1 = utm::from_llh(S(10), S(179.9), Unit::deg, 1);
  const auto n60 = utm::from_llh(S(10), S(-179.9), Unit::deg, 60);
  const double tol = single<S>() ? 5.0 : 1e-6;
  EXPECT_NEAR(static_cast<double>(n1.northing), static_cast<double>(n60.northing), tol);
  EXPECT_NEAR(static_cast<double>(n1.easting) - 500000.0, 500000.0 - static_cast<double>(n60.easting), tol);
  EXPECT_GT(n1.easting, S(100000));
  EXPECT_LT(n1.easting, S(200000));
}

TYPED_TEST(Utm, RadiansAgreeWithDegrees) {
  using S = TypeParam;
  const double d2r = 3.141592653589793 / 180.0;
  const auto d = utm::from_llh(S(63.4), S(10.4));
  const auto r = utm::from_llh(S(63.4 * d2r), S(10.4 * d2r), Unit::rad);
  EXPECT_EQ(d.zone, r.zone);
  EXPECT_NEAR(static_cast<double>(d.northing), static_cast<double>(r.northing), single<S>() ? 2.0 : 1e-6);
  const auto ll = utm::to_llh(d.northing, d.easting, d.zone, d.north, Unit::rad);
  EXPECT_NEAR(static_cast<double>(ll.lat), 63.4 * d2r, single<S>() ? 5e-6 : 1e-9);  // the series round trip is good to about 1e-10 rad
}

TYPED_TEST(Utm, ErrorsAndDistance) {
  using S = TypeParam;
  EXPECT_THROW(utm::from_llh(S(-80.5), S(10)), std::domain_error);
  EXPECT_THROW(utm::from_llh(S(84.5), S(10)), std::domain_error);
  EXPECT_THROW(utm::from_llh(std::numeric_limits<S>::quiet_NaN(), S(10)), std::domain_error);
  EXPECT_NO_THROW(utm::from_llh(S(-80), S(10)));
  EXPECT_NO_THROW(utm::from_llh(S(84), S(10)));
  EXPECT_THROW(utm::from_llh(S(60), S(10), Unit::deg, 0), std::invalid_argument);
  EXPECT_THROW(utm::from_llh(S(60), S(10), Unit::deg, 61), std::invalid_argument);
  EXPECT_THROW(utm::from_llh(S(60), std::numeric_limits<S>::quiet_NaN()), std::invalid_argument);
  // Python 1.0.1: a non-finite longitude is refused with or without a zone, in degrees and in radians; a non-finite
  // latitude is outside the domain
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  for (const S bad : {nan, inf, -inf}) {
    for (const std::optional<int> zone : {std::optional<int>(), std::optional<int>(32)})
      EXPECT_THROW(utm::from_llh(S(63.4), bad, Unit::deg, zone), std::invalid_argument);
    EXPECT_THROW(utm::from_llh(S(1.1), bad, Unit::rad), std::invalid_argument);
    EXPECT_THROW(utm::from_llh(bad, S(10.4)), std::domain_error);
  }
  EXPECT_EQ(utm::from_llh(S(63.4), S(10.4), Unit::deg, 32).zone, 32);
  EXPECT_THROW(utm::to_llh(S(6e6), S(5e5), 0, true), std::invalid_argument);
  EXPECT_THROW(utm::to_llh(S(6e6), S(5e5), 61, true), std::invalid_argument);
  EXPECT_NEAR(utm::distance(S(100), S(500000), 32, true, S(0), S(500300), 32, true), S(316.2277660168), S(1e-3));
  EXPECT_THROW(utm::distance(S(1), S(2), 32, true, S(1), S(2), 33, true), std::invalid_argument);
  EXPECT_THROW(utm::distance(S(1), S(2), 32, true, S(1), S(2), 32, false), std::invalid_argument);
}

// The zone is a decision, taken from the exact input in double: the binary32 neighbours of every interior zone boundary
// and of the latitude limits give the zone (or the refusal) of the Python library, exactly, with no filter for
// sensitivity (tests/data/utm_zones.csv, tools/generate_utm_zones.py; every number is exact in binary32).
TYPED_TEST(Utm, ZonesNextToTheBoundariesAreThoseOfPython) {
  using S = TypeParam;
  std::ifstream in(std::string(MORE_TRANSFORMATIONS_TEST_DATA) + "/utm_zones.csv");
  ASSERT_TRUE(in.good());
  std::string line;
  int points = 0, refused = 0, wrong = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line[0] == 'l') continue;
    std::istringstream row(line);
    std::string f[4];
    for (auto& field : f) std::getline(row, field, ',');
    const S lat = static_cast<S>(std::strtod(f[0].c_str(), nullptr));
    const S lon = static_cast<S>(std::strtod(f[1].c_str(), nullptr));
    ASSERT_EQ(static_cast<double>(lon), std::strtod(f[1].c_str(), nullptr));
    const Unit unit = f[2] == "rad" ? Unit::rad : Unit::deg;
    const int expected = std::atoi(f[3].c_str());
    int zone = -1;
    try {
      zone = utm::from_llh(lat, lon, unit).zone;
    } catch (const std::domain_error&) {
    }
    ++points;
    refused += expected == -1;
    wrong += zone != expected;
  }
  EXPECT_EQ(points, 2506);
  EXPECT_EQ(refused, 13);
  EXPECT_EQ(wrong, 0);
}

TYPED_TEST(Utm, TheZoneOfALongitudeJustWestOfABoundaryIsTheWesternZone) {
  using S = TypeParam;
  const S lon = static_cast<S>(std::nextafter(-6.f, -std::numeric_limits<float>::infinity()));  // -6.0000004768371582
  const auto u = utm::from_llh(S(0), lon);
  EXPECT_EQ(u.zone, 29);
  EXPECT_NEAR(static_cast<double>(u.easting), 833978.5036873226, 8.0);
}
