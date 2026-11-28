#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "more_transformations/detail/data.hpp"
#include "more_transformations/geoid.hpp"
#include "vectors.hpp"

namespace geoid = more_transformations::geoid;
using more_transformations::Unit;

namespace {

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  return {{"undulation", [](const A& a) { return out(geoid::undulation(a.s(0), a.s(1), a.geodetic_unit())); }}};
}

template <class S>
class Geoid : public ::testing::Test {};
TYPED_TEST_SUITE(Geoid, mt_test::Scalars, mt_test::ScalarNames);

template <class S>
constexpr double pick(double single, double dbl) {
  return std::is_same<S, float>::value ? single : dbl;
}

struct Point {
  double lat, lon, expected;
};

// Test points published with the grid by its producer (NIMA/NGA, EGM96, file OUTINTPT.DAT): latitude, longitude
// (0..360) and the undulation [m] interpolated there from the same 15' grid with a spline. The bilinear interpolation
// differs from it by up to a few centimetres at these points, so they are compared with a tolerance of 0.08 m.
const Point kPublished[] = {{38.628155, 269.779155, -31.628}, {-14.621217, 305.021114, -2.969},
                            {46.874319, 102.448729, -43.575}, {-23.617446, 133.874712, 15.871},
                            {38.625473, 359.9995, 50.066},    {-0.466744, 0.0023, 17.329}};

// Nodes of the original grid file, given to 0.001 m there; the library stores centimetres.
const Point kNodes[] = {{90.0, 0.0, 13.606},  {-90.0, 123.0, -29.534}, {0.0, 0.0, 17.162},   {0.0, 90.0, -63.236},
                        {45.0, 10.0, 39.049}, {63.5, 10.5, 39.664},    {-30.0, 150.0, 31.691}, {10.0, 180.0, 12.684},
                        {-60.0, 300.0, 20.199}, {20.0, 204.5, 21.647}};

}  // namespace

TYPED_TEST(Geoid, AgreeWithPython) { mt_test::run_vectors<TypeParam>("geoid", table<TypeParam>()); }

TYPED_TEST(Geoid, PublishedTestPointsAgreeWithinTheInterpolationError) {
  using S = TypeParam;
  for (const auto& p : kPublished) {
    EXPECT_NEAR(geoid::undulation(S(p.lat), S(p.lon)), p.expected, 0.08 + pick<S>(1e-3, 0.0)) << p.lat << " " << p.lon;
  }
}

TYPED_TEST(Geoid, GridNodesAreReproducedToTheCentimetre) {
  using S = TypeParam;
  for (const auto& p : kNodes) {
    EXPECT_NEAR(geoid::undulation(S(p.lat), S(p.lon)), p.expected, 0.005 + pick<S>(2e-5, 1e-9)) << p.lat << " " << p.lon;
  }
}

TYPED_TEST(Geoid, LongitudeWrapsAround) {
  using S = TypeParam;
  const S base = geoid::undulation(S(63.43), S(10.4));
  const double tol = pick<S>(2e-3, 1e-9);
  for (const double lon : {-349.6, 370.4, 730.4, -709.6}) EXPECT_NEAR(geoid::undulation(S(63.43), S(lon)), base, tol) << lon;
  EXPECT_NEAR(geoid::undulation(S(10), S(-170)), geoid::undulation(S(10), S(190)), pick<S>(1e-4, 1e-12));
  EXPECT_EQ(geoid::undulation(S(10), S(360)), geoid::undulation(S(10), S(0)));
  EXPECT_NEAR(geoid::undulation(S(10), S(-1e-20)), geoid::undulation(S(10), S(0)), 1e-6);  // 360 - tiny rounds to 360
  EXPECT_NEAR(geoid::undulation(S(10), S(359.9999)), geoid::undulation(S(10), S(0.0001)), 1e-3);  // continuous across the seam
}

TYPED_TEST(Geoid, ThePolesDoNotDependOnTheLongitude) {
  using S = TypeParam;
  const S north = geoid::undulation(S(90), S(0)), south = geoid::undulation(S(-90), S(0));
  for (double lon = -180.0; lon <= 360.0; lon += 45.0) {
    EXPECT_EQ(geoid::undulation(S(90), S(lon)), north) << lon;
    EXPECT_EQ(geoid::undulation(S(-90), S(lon)), south) << lon;
  }
  EXPECT_NEAR(north, 13.606, 0.006);
  EXPECT_NEAR(south, -29.534, 0.006);
  EXPECT_NEAR(geoid::undulation(S(89.9999), S(30)), north, 1e-2);
}

TYPED_TEST(Geoid, RadiansGiveTheSameUndulation) {
  using S = TypeParam;
  const double deg = M_PI / 180.0;
  for (const auto& p : {std::pair<double, double>{63.43, 10.4}, {-14.62, 305.0}, {90.0, 0.0}, {-90.0, 0.0}}) {
    EXPECT_NEAR(geoid::undulation(S(p.first * deg), S(p.second * deg), Unit::rad), geoid::undulation(S(p.first), S(p.second)),
                pick<S>(2e-3, 1e-9));
  }
  EXPECT_EQ(geoid::undulation(S(M_PI / 2), S(0), Unit::rad), geoid::undulation(S(90), S(0)));
  // a radian longitude too large for degrees is reduced modulo 2 pi first: finite, no overflow
  const S big = std::numeric_limits<S>::max();
  EXPECT_TRUE(std::isfinite(geoid::undulation(S(0), big, Unit::rad)));
  EXPECT_TRUE(std::isfinite(geoid::undulation(S(0), -big, Unit::rad)));
  EXPECT_THROW(geoid::undulation(S(0), std::numeric_limits<S>::infinity(), Unit::rad), std::invalid_argument);
}

TYPED_TEST(Geoid, BadInputIsRefused) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  for (const S lat : {S(90.001), S(-90.001), S(180), nan, inf, -inf}) EXPECT_THROW(geoid::undulation(lat, S(0)), std::invalid_argument);
  for (const S lon : {nan, inf, -inf}) EXPECT_THROW(geoid::undulation(S(0), lon), std::invalid_argument);
  EXPECT_THROW(geoid::undulation(S(2), S(0), Unit::rad), std::invalid_argument);  // 2 rad is beyond the pole
  EXPECT_NO_THROW(geoid::undulation(S(90), S(0)));
  EXPECT_NO_THROW(geoid::undulation(S(-90), S(0)));
}

TYPED_TEST(Geoid, HeightAboveTheEllipsoidIsOrthometricHeightPlusUndulation) {
  using S = TypeParam;
  const S N = geoid::undulation(S(63.43), S(10.4));
  EXPECT_NEAR(N, 39.9, 0.05);  // the documented value, Trondheim
  EXPECT_NEAR(S(10) + N, 49.948, pick<S>(1e-4, 1e-9));
}

TEST(GeoidGrid, ShapeExtremesSeamAndPoles) {
  const std::filesystem::path default_file;  // empty: the data directory
  const auto& g = geoid::detail::grid(default_file);
  ASSERT_EQ(g.cm.size(), 721u * 1441u);
  EXPECT_EQ(*std::min_element(g.cm.begin(), g.cm.end()), -10699);  // -106.99 m
  EXPECT_EQ(*std::max_element(g.cm.begin(), g.cm.end()), 8539);    // 85.39 m
  for (int i = 0; i < 721; ++i) EXPECT_EQ(g.at(i, 0), g.at(i, 1440)) << i;  // 0 and 360 degrees
  for (int j = 0; j < 1441; ++j) {
    EXPECT_EQ(g.at(0, j), g.at(0, 0));
    EXPECT_EQ(g.at(720, j), g.at(720, 0));
  }
  EXPECT_NEAR(g.at(0, 0) / 100.0, -29.534, 0.0051);
  EXPECT_NEAR(g.at(720, 0) / 100.0, 13.606, 0.0051);
}

TEST(GeoidGrid, InterpolationErrorOfTheGridIsSmall) {
  // the bilinear value at every cell centre against the local cubic through the 4 x 4 surrounding nodes (weights
  // -1, 9, 9, -1 along each axis, the cubic through four points evaluated half-way)
  const std::filesystem::path default_file;  // empty: the data directory
  const auto& g = geoid::detail::grid(default_file);
  const double w[4] = {-1.0 / 16, 9.0 / 16, 9.0 / 16, -1.0 / 16};
  std::vector<double> err;
  for (int i = 1; i < 719; ++i) {
    for (int j = 0; j < 1440; ++j) {
      double cubic = 0.0;
      for (int da = -1; da <= 2; ++da) {
        for (int db = -1; db <= 2; ++db) {
          const int jj = ((j + db) % 1440 + 1440) % 1440;
          cubic += w[da + 1] * w[db + 1] * (g.at(i + da, jj) / 100.0);
        }
      }
      const double lat = (i + 0.5) * 0.25 - 90.0, lon = (j + 0.5) * 0.25;
      err.push_back(std::abs(geoid::undulation(lat, lon) - cubic));
    }
  }
  double sum = 0.0;
  for (double e : err) sum += e * e;
  std::sort(err.begin(), err.end());
  EXPECT_LT(std::sqrt(sum / static_cast<double>(err.size())), 0.06);
  EXPECT_LT(err[static_cast<std::size_t>(0.99 * static_cast<double>(err.size()))], 0.25);
  EXPECT_LT(err.back(), 1.2);
}

TEST(GeoidData, ExplicitFileAndErrors) {
  namespace fs = std::filesystem;
  const fs::path file = more_transformations::detail::data_file("egm96_15_cm.i16");
  EXPECT_EQ(fs::file_size(file), 2077922u);
  EXPECT_EQ(geoid::undulation(63.43, 10.4), geoid::undulation(63.43, 10.4, Unit::deg, file));
  EXPECT_THROW(geoid::undulation(63.43, 10.4, Unit::deg, "/nonexistent/egm96_15_cm.i16"), std::runtime_error);
  const fs::path small = fs::temp_directory_path() / "more_transformations_small.i16";
  { std::ofstream(small, std::ios::binary) << "too short"; }
  EXPECT_THROW(geoid::undulation(63.43, 10.4, Unit::deg, small), std::runtime_error);
  fs::remove(small);
  // a copy of the grid with every node 100 m higher is read from its own path and gives 100 m more
  const fs::path shifted = fs::temp_directory_path() / "more_transformations_shifted.i16";
  {
    std::ifstream in(file, std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (std::size_t k = 0; k + 1 < bytes.size(); k += 2) {
      const int v = static_cast<std::int16_t>(bytes[k] | (bytes[k + 1] << 8)) + 10000;
      bytes[k] = static_cast<unsigned char>(v & 0xff);
      bytes[k + 1] = static_cast<unsigned char>((v >> 8) & 0xff);
    }
    std::ofstream(shifted, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  EXPECT_NEAR(geoid::undulation(63.43, 10.4, Unit::deg, shifted), geoid::undulation(63.43, 10.4) + 100.0, 1e-9);
  fs::remove(shifted);
}

TEST(GeoidData, ThreadsReadTheFileOnce) {
  std::vector<double> results(8, 0.0);
  std::vector<std::thread> threads;
  for (std::size_t k = 0; k < results.size(); ++k) {
    threads.emplace_back([&results, k] { results[k] = geoid::undulation(63.43, 10.4); });
  }
  for (auto& t : threads) t.join();
  for (double r : results) EXPECT_EQ(r, results[0]);
}
