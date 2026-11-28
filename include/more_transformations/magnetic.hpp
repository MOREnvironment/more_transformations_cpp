// Magnetic field and declination from the NOAA/BGS World Magnetic Model (WMM).
//
// The potential of the spherical-harmonic model of the main field (eq. 4 of the WMM2025 report) is summed for the
// north, east and down components (eqs. 10-12) at the geocentric position of the geodetic point (eqs. 7 and 8), and
// rotated to the geodetic frame (eqs. 17 and 18); the declination is D = atan2(Y, X) and the inclination
// I = atan2(Z, sqrt(X^2 + Y^2)) (eq. 19). The Gauss coefficients at the date are g(t) = g + (t - epoch) g' (eq. 9).
// Latitude and longitude are in degrees (radians with Unit::rad), the height is above the WGS-84 ellipsoid in metres,
// the field in nT. Single values only.
//
// Models. The standard WMM (degree 12) is chosen from the date among the epochs 2010.0, 2015.0 (WMM2015v2), 2020.0
// and 2025.0, each valid for five years: the four sets of coefficients are embedded in the library as constexpr
// tables (detail/wmm_tables.hpp, written by tools/generate_wmm_tables.py from data/WMM*.COF), so the default needs no
// file at any date. The high-resolution WMMHR2025 (degree 133, the core field plus the crustal field) is valid
// 2025.0 to 2030.0 only and is read from the data file WMMHR2025.COF (the unchanged file of NOAA NCEI), once, on the
// first call that needs it: from the explicit path argument, else from the directory named by the environment
// variable MORE_TRANSFORMATIONS_DATA, else from the data directory of the build or install (see detail/data.hpp). A
// date outside the span of the selected model throws std::invalid_argument and never falls back to another model,
// because the two differ by up to about 0.5 degrees at 63 N. A missing or malformed file throws std::runtime_error.
//
// The Schmidt semi-normalised functions of eq. 5 obey, for m >= 1, S_{m,m} = sqrt((2m-1)/(2m)) cos(phi') S_{m-1,m-1}
// and S_{n,m} = ((2n-1) sin(phi') S_{n-1,m} - sqrt((n-1)^2 - m^2) S_{n-2,m}) / sqrt(n^2 - m^2), with S_{0,0} = 1 and
// S_{1,1} = cos(phi'): the first follows from P_{m,m} = (2m-1)!! cos^m(phi') (eq. 5 and the examples of eq. 6), the
// second is the three-term recurrence of the Ferrers functions (DLMF 14.10.3) written for the normalisation of eq. 5.
// Differentiating both gives dS/dphi' without the division by cos(phi') of eq. 16, and S_{n,m} / cos(phi') obeys the
// same recurrences started from 1 at m = 1, so the components are finite at the poles. The recurrence runs over the
// degree with three rows kept, and each degree is added to the sums as soon as its row exists.
//
// Date. The decimal year is year + (day of year - 1) / days in year, the date being the calendar date (UTC for a
// time point; the time of day is not used). A decimal year is passed through. Date() is the day of the system clock
// (UTC; the Python library takes the local date).
//
// Differences from the Python library 1.0.0 (not from its numbers): `Date` is the argument of the date (Python takes a
// date, a datetime, a float or None); a time point is a std::chrono::system_clock one; the explicit path argument;
// the field and the angles are returned as `FieldNed`; a data file that cannot be read is a std::runtime_error.
//
// References:
// - Chulliat, A., Brown, W., Beggan, C., Nair, M., Young, L., Boneh, N., Watson, C., Perez, N. G., Meyer, B. and
//   Paniccia, M. (2025). The US/UK World Magnetic Model for 2025-2030: Technical Report. NOAA National Centers for
//   Environmental Information. doi:10.25923/prbc-s316. Section 1.2, eqs. 4-20 (WMM2025 and WMMHR2025).
// - Chulliat, A. et al. (2020). The US/UK World Magnetic Model for 2020-2025: Technical Report. NOAA National Centers
//   for Environmental Information and British Geological Survey. doi:10.25923/ytk1-yx35.
// - NIST Digital Library of Mathematical Functions, Release 1.2, https://dlmf.nist.gov/14.10, eq. 14.10.3.
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "more_transformations/constants.hpp"
#include "more_transformations/detail/data.hpp"
#include "more_transformations/detail/units.hpp"
#include "more_transformations/detail/wmm_tables.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::magnetic {

namespace detail {

using more_transformations::detail::cached_file;
using more_transformations::detail::data_file;

/// floor(a / b) for integers, b > 0 (also for a negative a).
constexpr std::int64_t floor_div(std::int64_t a, std::int64_t b) { return a / b - ((a % b != 0) && (a < 0) ? 1 : 0); }

/// The number of leap days of the Gregorian calendar in the years 1 to y (a year is a leap year if it is divisible by 4
/// but not by 100, or by 400).
constexpr std::int64_t leap_days_to(std::int64_t y) { return floor_div(y, 4) - floor_div(y, 100) + floor_div(y, 400); }

/// The number of days from 1970-01-01 to January 1 of the year y.
constexpr std::int64_t days_to_year_start(std::int64_t y) { return 365 * (y - 1970) + leap_days_to(y - 1) - leap_days_to(1969); }

}  // namespace detail

/// Decimal year of a decimal year: itself (passed through).
inline double decimal_year(double year) noexcept { return year; }

/// Decimal year of the calendar date (UTC) of a time point: year + (day of year - 1) / days in year.
template <class Duration>
double decimal_year(std::chrono::time_point<std::chrono::system_clock, Duration> when) {
  using days_t = std::chrono::duration<std::int64_t, std::ratio<86400>>;
  const std::int64_t day = std::chrono::floor<days_t>(when.time_since_epoch()).count();  // days since 1970-01-01
  std::int64_t year = 1970 + detail::floor_div(day * 400, 146097);  // the mean year is 365.2425 days: at most one off
  while (detail::days_to_year_start(year) > day) --year;
  while (detail::days_to_year_start(year + 1) <= day) ++year;
  const std::int64_t start = detail::days_to_year_start(year);
  const std::int64_t end = detail::days_to_year_start(year + 1);
  return static_cast<double>(year) + static_cast<double>(day - start) / static_cast<double>(end - start);
}

/// Decimal year of today (the system clock, UTC).
inline double decimal_year() { return decimal_year(std::chrono::system_clock::now()); }

/// The date of an evaluation: a decimal year (a double or an int converts to it) or a time point of the system clock;
/// `Date()` is today. Only the decimal year is kept.
struct Date {
  double year;
  Date() : year(decimal_year()) {}
  Date(double decimal) noexcept : year(decimal) {}  // NOLINT: implicit on purpose, `date = 2026.5`
  template <class Duration>
  Date(std::chrono::time_point<std::chrono::system_clock, Duration> when) : year(decimal_year(when)) {}  // NOLINT
};

/// Result of field_ned: the field in the NED axes [X, Y, Z] [nT], the declination (east positive) and the inclination
/// (positive downward), both in the unit of the call.
template <class S>
struct FieldNed {
  Vec3<S> B;
  S declination;
  S inclination;
};

namespace detail {

/// The highest degree the evaluation supports (arrays of the recurrence).
inline constexpr int kMaxDegree = 255;

/// The coefficients of one model as the evaluation reads them: n (n + 1) / 2 - 1 + m is the line of (n, m).
struct ModelView {
  double epoch;
  int nmax;
  const Coefficients* c;
};

/// A model read from a coefficient file.
struct FileModel {
  double epoch = 0.0;
  int nmax = 0;
  std::vector<Coefficients> c;
  ModelView view() const { return {epoch, nmax, c.data()}; }
};

/// Read a coefficient file of NOAA NCEI: a header line (epoch first), one line per degree n and order m (n, m, g, h, g',
/// h'), then terminator lines of nines. The lines must be degrees 1..nmax, orders 0..n, in that order.
/// std::runtime_error if the file cannot be read or is not of that form.
inline FileModel read_cof(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read the coefficient file " + path.string());
  std::string line;
  if (!std::getline(in, line)) throw std::runtime_error(path.string() + " is empty");
  FileModel model;
  {
    std::istringstream head(line);
    std::string first;
    head >> first;
    char* end = nullptr;
    model.epoch = std::strtod(first.c_str(), &end);
    if (first.empty() || *end != '\0') throw std::runtime_error(path.string() + ": the header has no epoch");
  }
  int n_last = 1, m_next = 0;
  while (std::getline(in, line)) {
    std::istringstream fields(line);
    std::string f[6];
    int count = 0;
    while (count < 6 && fields >> f[count]) ++count;
    if (count < 6) break;  // a terminator line
    const int n = std::atoi(f[0].c_str()), m = std::atoi(f[1].c_str());
    if (n != n_last || m != m_next) throw std::runtime_error(path.string() + ": the lines are not degrees 1..N, orders 0..n");
    if (n > kMaxDegree) throw std::runtime_error(path.string() + ": the degree is above " + std::to_string(kMaxDegree));
    model.c.push_back({std::strtod(f[2].c_str(), nullptr), std::strtod(f[3].c_str(), nullptr),
                       std::strtod(f[4].c_str(), nullptr), std::strtod(f[5].c_str(), nullptr)});
    model.nmax = n;
    if (m == n) {
      ++n_last;
      m_next = 0;
    } else {
      ++m_next;
    }
  }
  if (model.c.empty() || m_next != 0) throw std::runtime_error(path.string() + " has no complete coefficient lines");
  return model;
}

/// The standard model of the decimal year t: the latest epoch not after t, valid for five years (to the epoch + 5
/// inclusive). std::invalid_argument outside 2010.0 to 2030.0 (and for NaN).
inline ModelView standard_model(double t) {
  static constexpr const StandardModel* models[] = {&wmm2010, &wmm2015v2, &wmm2020, &wmm2025};
  constexpr double life_span = 5.0;  // [years]
  for (int k = 3; k >= 0; --k) {
    const StandardModel& m = *models[k];
    if (m.epoch <= t) {
      if (t - m.epoch > life_span) break;
      return {m.epoch, m.nmax, m.c.data()};
    }
  }
  throw std::invalid_argument("There are no coefficients for the date " + std::to_string(t));
}

/// WMMHR2025: the data file `file`, or WMMHR2025.COF of the data directory if `file` is empty; read once.
/// std::invalid_argument outside 2025.0 to 2030.0 (inclusive) and for NaN; std::runtime_error for a bad file.
inline ModelView high_resolution_model(double t, const std::filesystem::path& file) {
  constexpr double epoch = 2025.0, life_span = 5.0;
  if (!(epoch <= t && t <= epoch + life_span)) {
    throw std::invalid_argument("WMMHR is valid from 2025.0 to 2030.0; no high-resolution model for " + std::to_string(t));
  }
  if (file.empty()) {
    static const FileModel* const model = &cached_file<FileModel>(data_file("WMMHR2025.COF"), read_cof);
    return model->view();
  }
  return cached_file<FileModel>(file, read_cof).view();
}

/// The model of the decimal year t, standard or high resolution.
inline ModelView select_model(double t, bool high_resolution, const std::filesystem::path& file) {
  return high_resolution ? high_resolution_model(t, file) : standard_model(t);
}

/// Magnetic field vector [X, Y, Z] (north, east, down, geodetic frame) [nT] of a model at the geodetic position
/// (lat, lon in degrees, h in metres) at the decimal year t. The sums are those of eqs. 10-12 (WMM2025 report) and the
/// rotation to the geodetic frame is eq. 17.
template <class S>
Vec3<S> field(const ModelView& model, S lat, S lon, S h, double t) {
  using more_transformations::detail::K;
  constexpr int kRow = kMaxDegree + 2;
  const S phi = lat * K<S>(constants::DEG), lam = lon * K<S>(constants::DEG);
  const S sphi = std::sin(phi), cphi = std::cos(phi);
  // geodetic to geocentric spherical coordinates (eqs. 7 and 8)
  const S rc = K<S>(constants::WGS84_A) / std::sqrt(S(1) - K<S>(constants::WGS84_E2) * sphi * sphi);  // prime vertical
  const S p = (rc + h) * cphi;
  const S z = (rc * K<S>(1.0 - constants::WGS84_E2) + h) * sphi;
  const S r = std::hypot(p, z);
  const S sin_phip = z / r, cos_phip = p / r;  // sin(phi'), cos(phi')
  const double dt = t - model.epoch;           // Gauss coefficients at time t (eq. 9), formed in binary64
  const S a_over_r = K<S>(6371200.0) / r;      // a / r of eqs. 10-12, with a = 6371200 m

  std::array<S, kRow> cos_m{}, sin_m{};
  for (int m = 0; m <= model.nmax; ++m) {
    cos_m[m] = std::cos(S(m) * lam);
    sin_m[m] = std::sin(S(m) * lam);
  }
  // rows n-1 (index 1), n-2 (index 2) and the new row (index 0) of S, dS = dS/dphi' and T = S / cos(phi'), kept zero
  // beyond the diagonal
  std::array<std::array<S, kRow>, 3> s{}, ds{}, t_row{};
  s[1][0] = S(1);  // S_{0,0}
  S sum_x = S(0), sum_y = S(0), sum_z = S(0);
  for (int n = 1; n <= model.nmax; ++n) {
    auto& s0 = s[0];
    auto& d0 = ds[0];
    auto& t0 = t_row[0];
    const auto &s1 = s[1], &s2 = s[2], &d1 = ds[1], &d2 = ds[2], &t1 = t_row[1], &t2 = t_row[2];
    for (int m = 0; m < n; ++m) {  // orders below the degree: three-term recurrence (DLMF 14.10.3)
      const S den = std::sqrt(S(n * n - m * m));
      const S a = S(2 * n - 1) / den;
      const S b = std::sqrt(S((n - 1) * (n - 1) - m * m)) / den;
      s0[m] = a * sin_phip * s1[m] - b * s2[m];
      d0[m] = a * (cos_phip * s1[m] + sin_phip * d1[m]) - b * d2[m];
      t0[m] = a * sin_phip * t1[m] - b * t2[m];
    }
    if (n == 1) {  // S_{1,1} = cos(phi'), eq. 6 with eq. 5
      s0[1] = cos_phip;
      d0[1] = -sin_phip;
      t0[1] = S(1);
    } else {  // sectoral functions, from P_{n,n} = (2n-1)!! cos^n(phi')
      const S w = std::sqrt(S(static_cast<double>(2 * n - 1) / static_cast<double>(2 * n)));
      s0[n] = w * cos_phip * s1[n - 1];
      d0[n] = w * (-sin_phip * s1[n - 1] + cos_phip * d1[n - 1]);
      t0[n] = w * cos_phip * t1[n - 1];
    }
    // the degree n of the sums
    const Coefficients* line = model.c + (n * (n + 1) / 2 - 1);
    S row_x = S(0), row_y = S(0), row_z = S(0);
    for (int m = 0; m <= n; ++m) {
      const S g = static_cast<S>(line[m].g + dt * line[m].gd);
      const S hh = static_cast<S>(line[m].h + dt * line[m].hd);
      const S c = g * cos_m[m] + hh * sin_m[m];  // g cos(m lam) + h sin(m lam)
      const S d = g * sin_m[m] - hh * cos_m[m];  // g sin(m lam) - h cos(m lam)
      row_x += c * d0[m];                        // eqs. 10 and 13
      row_y += S(m) * d * t0[m];                 // eqs. 11 and 14 (S / cos(phi') = T)
      row_z += c * s0[m];                        // eqs. 12 and 15
    }
    const S ar = std::pow(a_over_r, S(n + 2));  // (a / r)^(n+2)
    sum_x += ar * row_x;
    sum_y += ar * row_y;
    sum_z += S(n + 1) * ar * row_z;
    // the new row becomes row n-1, row n-1 becomes row n-2; the old row n-2 is rewritten at the next degree
    std::swap(s[0], s[2]);
    std::swap(s[1], s[2]);
    std::swap(ds[0], ds[2]);
    std::swap(ds[1], ds[2]);
    std::swap(t_row[0], t_row[2]);
    std::swap(t_row[1], t_row[2]);
  }
  const S x = -sum_x, y = sum_y, zz = -sum_z;
  // rotation from the geocentric to the geodetic frame (eqs. 17 and 18)
  const S psi = std::atan2(z, p) - phi;  // phi' - phi
  const S cd = std::cos(psi), sd = std::sin(psi);
  return Vec3<S>(x * cd - zz * sd, y, x * sd + zz * cd);
}

}  // namespace detail

/// Magnetic field vector in NED with its declination and inclination, at a position and date.
///
/// `lat` and `lon` are WGS-84 latitude and longitude in `unit`, `h` the height above the ellipsoid [m], `date` the
/// date (a decimal year, a std::chrono::system_clock time point; the default is today). `high_resolution` selects
/// WMMHR (degree 133, 2025.0 to 2030.0) instead of the standard WMM chosen from the date; `file` is then the path of
/// WMMHR2025.COF, or empty for the data directory (ignored for the standard model). B is [X, Y, Z] (north, east, down)
/// [nT]; the declination D = atan2(Y, X) is east positive and the inclination I = atan2(Z, sqrt(X^2 + Y^2)) positive
/// downward, both in `unit`. Near the magnetic poles the horizontal field vanishes and the declination is not defined
/// to useful accuracy.
/// Throws std::invalid_argument if the date is outside the span of the model (before 2010.0 or after 2030.0, outside
/// 2025.0 to 2030.0 for WMMHR, NaN), if lat, lon or h is nan or infinite or |lat| exceeds 90 degrees (pi / 2 radians;
/// decided in double from the exact input), and std::runtime_error if the data file cannot be read. Thread-safe.
template <class S>
FieldNed<S> field_ned(S lat, S lon, S h = S(0), Date date = Date(), bool high_resolution = false,
                      Unit unit = Unit::deg, const std::filesystem::path& file = {}) {
  static_assert(std::is_floating_point<S>::value, "more_transformations works on float and double scalars");
  using more_transformations::detail::from_rad;
  const double t = date.year;
  const detail::ModelView model = detail::select_model(t, high_resolution, file);
  more_transformations::detail::check_argument(lat, "lat", true, unit);  // nan, infinity, |lat| > 90 deg (pi / 2 rad)
  more_transformations::detail::check_argument(lon, "lon", false, unit);
  more_transformations::detail::check_argument(h, "h", false, unit);
  const S la = unit == Unit::rad ? from_rad(lat, Unit::deg) : lat;
  const S lo = unit == Unit::rad ? from_rad(lon, Unit::deg) : lon;
  const Vec3<S> B = detail::field(model, la, lo, h, t);
  const S d = std::atan2(B(1), B(0));                                // eq. 19
  const S i = std::atan2(B(2), std::hypot(B(0), B(1)));              // eq. 19
  return {B, from_rad(d, unit), from_rad(i, unit)};
}

/// Magnetic declination at a position and date, east positive, in `unit`: true heading = magnetic heading +
/// declination. The arguments and errors are those of field_ned.
template <class S>
S declination(S lat, S lon, S h = S(0), Date date = Date(), bool high_resolution = false, Unit unit = Unit::deg,
              const std::filesystem::path& file = {}) {
  return field_ned(lat, lon, h, date, high_resolution, unit, file).declination;
}

}  // namespace more_transformations::magnetic
