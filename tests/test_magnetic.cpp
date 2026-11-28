#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "more_transformations/detail/data.hpp"
#include "more_transformations/magnetic.hpp"
#include "vectors.hpp"

namespace magnetic = more_transformations::magnetic;
using more_transformations::Unit;
using more_transformations::Vec3;

namespace {

using Days = std::chrono::duration<std::int64_t, std::ratio<86400>>;
using std::chrono::system_clock;
using Seconds = std::chrono::seconds;
using TimePoint = std::chrono::time_point<system_clock, Seconds>;  // seconds: the range reaches the years 1 to 9999

/// The time point of a calendar date and hour (UTC), built from the days since 1970-01-01 of the Gregorian calendar
/// (the number of days of the years before, the months of the year, the day), independently of the library.
TimePoint civil(int year, int month, int day, int hour = 0) {
  static const int cumulative[] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
  auto leap = [](int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; };
  std::int64_t days = 0;
  for (int y = 1970; y < year; ++y) days += leap(y) ? 366 : 365;
  for (int y = year; y < 1970; ++y) days -= leap(y) ? 366 : 365;
  days += cumulative[month - 1] + (month > 2 && leap(year) ? 1 : 0) + day - 1;
  return TimePoint(std::chrono::duration_cast<Seconds>(Days(days) + std::chrono::hours(hour)));
}

template <class S>
mt_test::Table<S> table() {
  using mt_test::out;
  using A = mt_test::Args<S>;
  auto hr = [](const A& a) { return a.opt("high_resolution", "False") == "True"; };
  return {
      {"declination",
       [=](const A& a) {
         return out(magnetic::declination(a.s(0), a.s(1), a.s(2), magnetic::Date(a.num("date", 0.0)), hr(a), a.geodetic_unit()));
       }},
      {"field_ned",
       [=](const A& a) {
         const auto r = magnetic::field_ned(a.s(0), a.s(1), a.s(2), magnetic::Date(a.num("date", 0.0)), hr(a), a.geodetic_unit());
         return out(r.B, r.declination, r.inclination);
       }},
      {"decimal_year",
       [=](const A& a) {
         if (a.count() == 1) return out(magnetic::decimal_year(static_cast<double>(a.s(0))));
         const auto when = civil(static_cast<int>(a.s(0)), static_cast<int>(a.s(1)), static_cast<int>(a.s(2)),
                                 static_cast<int>(a.s(3)));
         return out(magnetic::decimal_year(when));
       }},
  };
}

template <class S>
class Magnetic : public ::testing::Test {};
TYPED_TEST_SUITE(Magnetic, mt_test::Scalars, mt_test::ScalarNames);

/// The allowance of a property test: `single` for float, `dbl` for double.
template <class S>
constexpr double pick(double single, double dbl) {
  return std::is_same<S, float>::value ? single : dbl;
}

}  // namespace

TYPED_TEST(Magnetic, AgreeWithPython) {
  // rows with a non-finite position or height or a latitude beyond 90 degrees: Python 1.0.0 gave a value, 1.0.1 refuses
  const auto refused = [](const mt_test::Row& row) {
    return (row.function == "declination" || row.function == "field_ned") && mt_test::non_finite_or_beyond_pole(row, 3, {0}, std::is_same<TypeParam, float>::value);
  };
  mt_test::run_vectors<TypeParam>("magnetic", table<TypeParam>(), {}, refused);
}

TEST(MagneticTables, EqualTheCoefficientFilesBitForBit) {
  namespace d = magnetic::detail;
  const struct {
    const char* file;
    const d::StandardModel* model;
  } models[] = {{"WMM2010.COF", &d::wmm2010}, {"WMM2015v2.COF", &d::wmm2015v2}, {"WMM2020.COF", &d::wmm2020},
                {"WMM2025.COF", &d::wmm2025}};
  for (const auto& m : models) {
    const auto file = d::read_cof(more_transformations::detail::data_file(m.file));
    EXPECT_EQ(file.epoch, m.model->epoch) << m.file;
    EXPECT_EQ(file.nmax, m.model->nmax) << m.file;
    ASSERT_EQ(file.c.size(), m.model->c.size()) << m.file;
    for (std::size_t k = 0; k < file.c.size(); ++k) {
      EXPECT_EQ(file.c[k].g, m.model->c[k].g) << m.file << " line " << k;
      EXPECT_EQ(file.c[k].h, m.model->c[k].h) << m.file << " line " << k;
      EXPECT_EQ(file.c[k].gd, m.model->c[k].gd) << m.file << " line " << k;
      EXPECT_EQ(file.c[k].hd, m.model->c[k].hd) << m.file << " line " << k;
    }
  }
  const auto hr = d::read_cof(more_transformations::detail::data_file("WMMHR2025.COF"));
  EXPECT_EQ(hr.epoch, 2025.0);
  EXPECT_EQ(hr.nmax, 133);
  EXPECT_EQ(hr.c.size(), 9044u);  // degrees 1..133 with n + 1 orders each
}

TEST(MagneticDate, CalendarDates) {
  EXPECT_EQ(magnetic::decimal_year(civil(2026, 7, 2)), 2026.4986301369863);  // the Python docstring value
  EXPECT_EQ(magnetic::decimal_year(civil(2026, 1, 1)), 2026.0);
  EXPECT_EQ(magnetic::decimal_year(civil(2026, 12, 31)), 2026.0 + 364.0 / 365.0);
  EXPECT_EQ(magnetic::decimal_year(civil(2024, 12, 31)), 2024.0 + 365.0 / 366.0);  // a leap year
  EXPECT_EQ(magnetic::decimal_year(civil(2024, 3, 1)), 2024.0 + 60.0 / 366.0);
  EXPECT_EQ(magnetic::decimal_year(civil(1900, 3, 1)), 1900.0 + 59.0 / 365.0);  // not a leap year (divisible by 100)
  EXPECT_EQ(magnetic::decimal_year(civil(2000, 3, 1)), 2000.0 + 60.0 / 366.0);  // a leap year (divisible by 400)
  EXPECT_EQ(magnetic::decimal_year(civil(1969, 12, 31)), 1969.0 + 364.0 / 365.0);  // before the epoch of the clock
  EXPECT_EQ(magnetic::decimal_year(civil(1970, 1, 1)), 1970.0);
  // the time of day is not used, as in Python; a time point just before midnight is still that day
  EXPECT_EQ(magnetic::decimal_year(civil(2026, 7, 2, 23)), magnetic::decimal_year(civil(2026, 7, 2)));
  const auto last_second = civil(2026, 7, 3) - Seconds(1);
  EXPECT_EQ(magnetic::decimal_year(last_second), magnetic::decimal_year(civil(2026, 7, 2)));
  // every day of two years, in seconds and in the resolution of the system clock
  for (int year : {2023, 2024}) {
    const int length = year == 2024 ? 366 : 365;
    for (int d = 0; d < length; ++d) {
      const auto tp = civil(year, 1, 1) + std::chrono::duration_cast<Seconds>(Days(d));
      EXPECT_EQ(magnetic::decimal_year(tp), year + static_cast<double>(d) / length);
      const system_clock::time_point fine(std::chrono::duration_cast<system_clock::duration>(tp.time_since_epoch()));
      EXPECT_EQ(magnetic::decimal_year(fine), year + static_cast<double>(d) / length);  // the clock's own resolution
    }
  }
  EXPECT_EQ(magnetic::decimal_year(2026.25), 2026.25);
  EXPECT_EQ(magnetic::Date(2026).year, 2026.0);  // an int converts
}

TEST(MagneticDate, NowReadsTheSystemClock) {
  const double before = magnetic::decimal_year(system_clock::now());
  const double now = magnetic::decimal_year();
  const double after = magnetic::decimal_year(system_clock::now());
  EXPECT_GE(now, before);
  EXPECT_LE(now, after);
  EXPECT_EQ(magnetic::Date().year >= before, true);
  EXPECT_GT(now, 2026.0);
  if (now <= 2030.0) {  // a call without a date uses today
    EXPECT_NEAR(magnetic::declination(63.43, 10.4), magnetic::declination(63.43, 10.4, 0.0, now), 1e-3);
  } else {
    EXPECT_THROW(magnetic::declination(63.43, 10.4), std::invalid_argument);
  }
}

TYPED_TEST(Magnetic, DocumentedExample) {
  using S = TypeParam;
  const auto r = magnetic::field_ned(S(63.43), S(10.40), S(0), 2026.5);
  EXPECT_GT(r.declination, S(0));
  EXPECT_LT(r.declination, S(10));
  EXPECT_GT(r.inclination, S(70));
  EXPECT_LT(r.inclination, S(85));
  EXPECT_EQ(r.declination, magnetic::declination(S(63.43), S(10.40), S(0), 2026.5));
  // the field is about 51 uT at Trondheim and mostly down
  const double total = r.B.template cast<double>().norm();
  EXPECT_GT(total, 45e3);
  EXPECT_LT(total, 56e3);
  EXPECT_GT(r.B(2), S(40e3));
}

TYPED_TEST(Magnetic, AnglesAreThoseOfTheVector) {
  using S = TypeParam;
  for (const bool hr : {false, true}) {
    for (const double lat : {-70.0, -20.0, 0.0, 35.0, 63.43, 80.0}) {
      for (const double lon : {-150.0, -10.0, 0.0, 10.4, 120.0}) {
        const auto r = magnetic::field_ned(S(lat), S(lon), S(500), 2026.5, hr);
        const double x = r.B(0), y = r.B(1), z = r.B(2);
        EXPECT_NEAR(r.declination, std::atan2(y, x) * 180.0 / M_PI, 1e-4 * (pick<S>(100, 1e-3)));
        EXPECT_NEAR(r.inclination, std::atan2(z, std::hypot(x, y)) * 180.0 / M_PI, 1e-4 * (pick<S>(100, 1e-3)));
      }
    }
  }
}

TYPED_TEST(Magnetic, RadiansGiveTheSameAnglesInRadians) {
  using S = TypeParam;
  const double tol = std::is_same<S, float>::value ? 2e-5 : 1e-12;
  const double lat = 63.43, lon = 10.4, deg = M_PI / 180.0;
  const auto d = magnetic::field_ned(S(lat), S(lon), S(0), 2026.5);
  const auto r = magnetic::field_ned(S(lat * deg), S(lon * deg), S(0), 2026.5, false, Unit::rad);
  EXPECT_NEAR(r.declination, d.declination * deg, tol);
  EXPECT_NEAR(r.inclination, d.inclination * deg, tol);
  for (int k = 0; k < 3; ++k) EXPECT_NEAR(r.B(k), d.B(k), pick<S>(2.0, 1e-6));
}

TYPED_TEST(Magnetic, LongitudeIsPeriodicAndTheDatelineIsContinuous) {
  using S = TypeParam;
  const auto a = magnetic::field_ned(S(40), S(30), S(0), 2026.5);
  const auto b = magnetic::field_ned(S(40), S(390), S(0), 2026.5);
  const auto c = magnetic::field_ned(S(40), S(-330), S(0), 2026.5);
  for (int k = 0; k < 3; ++k) {
    EXPECT_NEAR(a.B(k), b.B(k), pick<S>(5.0, 1e-6));
    EXPECT_NEAR(a.B(k), c.B(k), pick<S>(5.0, 1e-6));
  }
  const auto east = magnetic::field_ned(S(40), S(180), S(0), 2026.5);
  const auto west = magnetic::field_ned(S(40), S(-180), S(0), 2026.5);
  for (int k = 0; k < 3; ++k) EXPECT_NEAR(east.B(k), west.B(k), pick<S>(5.0, 1e-6));
}

TYPED_TEST(Magnetic, TheComponentsAreFiniteAtThePoles) {
  using S = TypeParam;
  for (const bool hr : {false, true}) {
    for (const double lat : {90.0, -90.0}) {
      const auto r = magnetic::field_ned(S(lat), S(0), S(0), 2026.5, hr);
      EXPECT_TRUE(std::isfinite(r.B(0)) && std::isfinite(r.B(1)) && std::isfinite(r.B(2)));
      EXPECT_TRUE(std::isfinite(r.declination));
      EXPECT_GT(r.B.template cast<double>().norm(), 40e3);  // the field is about 55-60 uT at the geographic poles
      EXPECT_LT(r.B.template cast<double>().norm(), 65e3);
    }
  }
}

TYPED_TEST(Magnetic, HighResolutionAddsTheCrustalFieldToTheCoreField) {
  using S = TypeParam;
  const auto std_model = magnetic::field_ned(S(63.43), S(10.4), S(0), 2026.5, false);
  const auto hr = magnetic::field_ned(S(63.43), S(10.4), S(0), 2026.5, true);
  EXPECT_NE(std_model.declination, hr.declination);
  EXPECT_LT(std::abs(std_model.declination - hr.declination), S(0.6));  // the two differ by about 0.5 degrees here
  for (int k = 0; k < 3; ++k) EXPECT_LT(std::abs(std_model.B(k) - hr.B(k)), S(2000));
}

TYPED_TEST(Magnetic, EachStandardModelServesFiveYears) {
  using S = TypeParam;
  // the model of an epoch serves [epoch, epoch + 5]; at an epoch the new model takes over (its field differs from the
  // old one extrapolated by a few nT)
  for (const double epoch : {2015.0, 2020.0, 2025.0}) {
    const auto before = magnetic::field_ned(S(63.43), S(10.4), S(0), epoch - 1e-6);
    const auto at = magnetic::field_ned(S(63.43), S(10.4), S(0), epoch);
    for (int k = 0; k < 3; ++k) EXPECT_LT(std::abs(before.B(k) - at.B(k)), S(300));
  }
  EXPECT_NO_THROW(magnetic::declination(S(10), S(10), S(0), 2010.0));
  EXPECT_NO_THROW(magnetic::declination(S(10), S(10), S(0), 2030.0));
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), std::nextafter(2010.0, 0.0)), std::invalid_argument);
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), std::nextafter(2030.0, 3000.0)), std::invalid_argument);
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
  EXPECT_NO_THROW(magnetic::declination(S(10), S(10), S(0), 2025.0, true));
  EXPECT_NO_THROW(magnetic::declination(S(10), S(10), S(0), 2030.0, true));
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), std::nextafter(2025.0, 0.0), true), std::invalid_argument);
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), std::nextafter(2030.0, 3000.0), true), std::invalid_argument);
  EXPECT_THROW(magnetic::declination(S(10), S(10), S(0), 2020.0, true), std::invalid_argument);  // no fall-back
}

TEST(MagneticData, ExplicitFileAndErrors) {
  namespace fs = std::filesystem;
  const fs::path file = more_transformations::detail::data_file("WMMHR2025.COF");
  EXPECT_EQ(magnetic::declination(63.43, 10.4, 0.0, 2026.5, true), magnetic::declination(63.43, 10.4, 0.0, 2026.5, true, Unit::deg, file));
  // the standard model needs no file and ignores a path
  EXPECT_NO_THROW(magnetic::declination(63.43, 10.4, 0.0, 2026.5, false, Unit::deg, "/nonexistent/file.COF"));
  EXPECT_THROW(magnetic::declination(63.43, 10.4, 0.0, 2026.5, true, Unit::deg, "/nonexistent/WMMHR2025.COF"), std::runtime_error);
  // a date outside the span is refused before the file is read
  EXPECT_THROW(magnetic::declination(63.43, 10.4, 0.0, 2010.0, true, Unit::deg, "/nonexistent/WMMHR2025.COF"), std::invalid_argument);
  // a file that is not a coefficient file
  const fs::path bad = fs::temp_directory_path() / "more_transformations_bad.COF";
  {
    std::ofstream(bad) << "2025.0 X 1/1/2025\n  1  0  1.0 2.0 3.0 4.0\n  2  0  1.0 2.0 3.0 4.0\n";
  }
  EXPECT_THROW(magnetic::declination(63.43, 10.4, 0.0, 2026.5, true, Unit::deg, bad), std::runtime_error);
  fs::remove(bad);
}

TEST(MagneticData, EnvironmentVariableOverridesTheDirectory) {
  namespace fs = std::filesystem;
  const char* saved = std::getenv("MORE_TRANSFORMATIONS_DATA");
  const std::string saved_value = saved ? saved : "";
  setenv("MORE_TRANSFORMATIONS_DATA", "/some/directory", 1);
  EXPECT_EQ(more_transformations::detail::data_file("WMMHR2025.COF"), fs::path("/some/directory/WMMHR2025.COF"));
  unsetenv("MORE_TRANSFORMATIONS_DATA");
  EXPECT_NE(more_transformations::detail::data_file("WMMHR2025.COF"), fs::path("/some/directory/WMMHR2025.COF"));
  if (saved) setenv("MORE_TRANSFORMATIONS_DATA", saved_value.c_str(), 1);
}

TEST(MagneticData, ThreadsReadTheFileOnce) {
  std::vector<double> results(8, 0.0);
  std::vector<std::thread> threads;
  for (std::size_t k = 0; k < results.size(); ++k) {
    threads.emplace_back([&results, k] { results[k] = magnetic::declination(63.43, 10.4, 0.0, 2027.0, true); });
  }
  for (auto& t : threads) t.join();
  for (double r : results) EXPECT_EQ(r, results[0]);
}

// Python 1.0.1: field_ned and declination refuse a nan or infinite lat, lon or h and a latitude beyond 90 degrees (pi / 2
// radians); the poles are accepted.
TYPED_TEST(Magnetic, RefuseNonFiniteInputAndALatitudeBeyondNinetyDegrees) {
  using S = TypeParam;
  const S nan = std::numeric_limits<S>::quiet_NaN(), inf = std::numeric_limits<S>::infinity();
  const magnetic::Date date(2026.5);
  const struct { int index; S value; } bad[] = {{0, nan}, {0, S(90.1)}, {0, -inf}, {1, nan}, {1, inf}, {2, nan}, {2, -inf}};
  for (const auto& b : bad) {
    S a[3] = {S(63.4), S(10.4), S(0)};
    a[b.index] = b.value;
    EXPECT_THROW(magnetic::field_ned(a[0], a[1], a[2], date), std::invalid_argument);
    EXPECT_THROW(magnetic::declination(a[0], a[1], a[2], date), std::invalid_argument);
  }
  EXPECT_THROW(magnetic::declination(S(-91), S(10.4), S(0), date), std::invalid_argument);
  EXPECT_THROW(magnetic::declination(S(1.5707965), S(0), S(0), date, false, Unit::rad), std::invalid_argument);
  EXPECT_NO_THROW(magnetic::field_ned(S(90), S(0), S(0), date));  // the poles are accepted
  EXPECT_NO_THROW(magnetic::field_ned(S(-90), S(0), S(0), date));
  EXPECT_NO_THROW(magnetic::field_ned(S(1.5707), S(0), S(0), date, false, Unit::rad));
}

// Table 6 of Chulliat, A., Brown, W., Nair, M., Gomez Perez, N., Young, L.-Y., Watson, C., Boneh, N., Beggan, C., Meyer,
// B. and Paniccia, M. (2025). The US/UK World Magnetic Model for 2025-2030: Technical Report. NOAA National Centers for
// Environmental Information, doi:10.25923/prbc-s316, p. 27: the WMM2025 test values, main field only.
// Columns: date, height [km], lat [deg], lon [deg], X, Y, Z [nT], I, D [deg].
namespace {
struct Table6Row {
  double date, h_km, lat, lon, X, Y, Z, I, D;
};
const Table6Row kTable6[] = {
    {2025.0, 0, 80, 0, 6521.6, 145.9, 54791.5, 83.21, 1.28},
    {2025.0, 0, 0, 120, 39677.8, -109.6, -10580.2, -14.93, -0.16},
    {2025.0, 0, -80, 240, 6117.5, 15751.9, -52022.5, -72.00, 68.78},
    {2025.0, 100, 80, 0, 6216.0, 92.4, 52598.8, 83.26, 0.85},
    {2025.0, 100, 0, 120, 37688.6, -96.2, -10152.1, -15.08, -0.15},
    {2025.0, 100, -80, 240, 5907.6, 14780.3, -49540.7, -72.19, 68.21},
    {2027.5, 0, 80, 0, 6500.8, 294.5, 54869.4, 83.24, 2.59},
    {2027.5, 0, 0, 120, 39701.6, -167.4, -10381.8, -14.65, -0.24},
    {2027.5, 0, -80, 240, 6200.7, 15730.3, -51783.7, -71.92, 68.49},
    {2027.5, 100, 80, 0, 6196.7, 233.8, 52670.5, 83.29, 2.16},
    {2027.5, 100, 0, 120, 37711.5, -148.7, -9969.8, -14.81, -0.23},
    {2027.5, 100, -80, 240, 5984.0, 14760.1, -49317.7, -72.10, 67.93},
};
}  // namespace

TYPED_TEST(Magnetic, ReproducesThePublishedWmm2025TestValues) {
  using S = TypeParam;
  // the table is rounded to 0.1 nT and 0.01 degrees: half a unit, with a margin for the last digit (as Python); the
  // report allows a little more for single precision, which the 0.06 nT and 0.006 degrees here also meet
  for (const auto& row : kTable6) {
    const auto f = magnetic::field_ned(S(row.lat), S(row.lon), S(row.h_km * 1000.0), magnetic::Date(row.date));
    EXPECT_NEAR(static_cast<double>(f.B(0)), row.X, 0.06) << row.date << " " << row.h_km << " " << row.lat;
    EXPECT_NEAR(static_cast<double>(f.B(1)), row.Y, 0.06) << row.date << " " << row.h_km << " " << row.lat;
    EXPECT_NEAR(static_cast<double>(f.B(2)), row.Z, 0.06) << row.date << " " << row.h_km << " " << row.lat;
    EXPECT_NEAR(static_cast<double>(f.inclination), row.I, 0.006) << row.date << " " << row.h_km << " " << row.lat;
    EXPECT_NEAR(static_cast<double>(f.declination), row.D, 0.006) << row.date << " " << row.h_km << " " << row.lat;
    EXPECT_EQ(magnetic::declination(S(row.lat), S(row.lon), S(row.h_km * 1000.0), magnetic::Date(row.date)), f.declination);
  }
}

TEST(MagneticDate, EveryDateOfYear9999IsAccepted) {
  EXPECT_EQ(magnetic::decimal_year(civil(9999, 1, 1)), 9999.0);
  EXPECT_EQ(magnetic::decimal_year(civil(9999, 12, 31)), 9999.0 + 364.0 / 365.0);
  EXPECT_EQ(magnetic::decimal_year(civil(2100, 12, 31)), 2100.0 + 364.0 / 365.0);  // 2100 is not a leap year
}
