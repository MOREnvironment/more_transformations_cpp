#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>

#include <gtest/gtest.h>

#include "more_transformations/constants.hpp"
#include "vectors.hpp"

namespace c = more_transformations::constants;

namespace {

std::uint64_t bits(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

}  // namespace

// Every constant of the Python module is the same binary64 number: same bits, not within a tolerance.
TEST(Constants, EqualPythonBitForBit) {
  const std::map<std::string, double> mine = {
      {"DEG", c::DEG},
      {"EARTH_RADIUS_M", c::EARTH_RADIUS_M},
      {"GRAVITY_EQUATOR", c::GRAVITY_EQUATOR},
      {"GRAVITY_K", c::GRAVITY_K},
      {"HEIGHT_MIN", c::HEIGHT_MIN},
      {"KNOT", c::KNOT},
      {"UTM_FALSE_EASTING", c::UTM_FALSE_EASTING},
      {"UTM_FALSE_NORTHING_SOUTH", c::UTM_FALSE_NORTHING_SOUTH},
      {"UTM_K0", c::UTM_K0},
      {"WGS84_A", c::WGS84_A},
      {"WGS84_B", c::WGS84_B},
      {"WGS84_E", c::WGS84_E},
      {"WGS84_E2", c::WGS84_E2},
      {"WGS84_EP2", c::WGS84_EP2},
      {"WGS84_F", c::WGS84_F},
      {"WGS84_INV_F", c::WGS84_INV_F},
      {"WGS84_OMEGA_E", c::WGS84_OMEGA_E},
  };
  const auto rows = mt_test::load("constants");
  ASSERT_EQ(rows.size(), mine.size());
  for (const auto& row : rows) {
    const auto it = mine.find(row.function);
    ASSERT_NE(it, mine.end()) << "no C++ constant " << row.function;
    const double python = std::strtod(row.result.c_str(), nullptr);
    EXPECT_EQ(bits(it->second), bits(python)) << row.function << ": " << it->second << " vs " << python;
  }
}

TEST(Constants, WgsDefiningPairAndDerivedRelations) {
  EXPECT_EQ(c::WGS84_A, 6378137.0);
  EXPECT_EQ(c::WGS84_INV_F, 298.257223563);
  EXPECT_NEAR(c::WGS84_B, 6356752.314245, 1e-6);  // NGA WGS 84 summary, semi-minor axis
  EXPECT_NEAR(c::WGS84_E2, 0.00669437999014, 1e-14);
  EXPECT_NEAR(c::WGS84_EP2, 0.00673949674228, 1e-14);
  EXPECT_NEAR(c::WGS84_E * c::WGS84_E, c::WGS84_E2, 1e-17);
  EXPECT_NEAR(c::WGS84_EP2, c::WGS84_E2 / (1.0 - c::WGS84_E2), 1e-18);
}
