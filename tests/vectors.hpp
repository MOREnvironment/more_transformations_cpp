// Test vectors from the Python library (tests/data/<module>.csv, written by tools/generate_vectors.py) and the
// runner that compares every C++ function with them. See tools/generate_vectors.py for the file format.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "more_transformations/options.hpp"

namespace mt_test {

using Scalars = ::testing::Types<float, double>;

/// Names the typed cases `float` and `double` (Suite/float.Case). It is also the explicit third argument that
/// TYPED_TEST_SUITE needs: without one, Clang with -Wpedantic reports the empty variadic macro argument.
struct ScalarNames {
  template <class T>
  static std::string GetName(int) {
    return std::is_same<T, float>::value ? "float" : "double";
  }
};

/// Element tolerance of the agreement with Python, |c - r| <= tol (1 + |r|): see tools/generate_vectors.py.
template <class S>
constexpr double default_tolerance() {
  return std::is_same<S, float>::value ? 1e-5 : 1e-12;
}

struct Row {
  int line = 0;
  std::string function;
  std::map<std::string, std::string> options;
  bool f32 = false;
  std::vector<std::vector<double>> args;
  std::string result;
  std::string result_f32;
};

/// The "#!" lines of a file: the absolute allowance of the geodetic modules (see FLOOR_M in the generator). An element
/// of kind 'm' (metres) gets floor_m, one of kind 'a' (a geodetic angle) the same length on the ellipsoid in radians
/// or degrees, 'b' a bearing (the metres over the range, the next element), '-' none; it is added to the relative tolerance. The numbers are the generator's, one source.
struct Meta {
  double floor_m64 = 0.0;
  double floor_m32 = 0.0;
  std::map<std::string, std::string> kinds;  // function -> one character per result element
};

inline std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string item;
  std::istringstream in(s);
  while (std::getline(in, item, sep)) out.push_back(item);
  if (!s.empty() && s.back() == sep) out.emplace_back();
  return out;
}

inline std::vector<double> numbers(const std::string& s) {
  std::vector<double> out;
  std::istringstream in(s);
  std::string token;
  while (in >> token) out.push_back(std::strtod(token.c_str(), nullptr));
  return out;
}

inline std::vector<Row> load(const std::string& module) {
  const std::string path = std::string(MORE_TRANSFORMATIONS_TEST_DATA) + "/" + module + ".csv";
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<Row> rows;
  std::string text;
  int line = 0;
  bool header = true;
  while (std::getline(in, text)) {
    ++line;
    if (text.empty() || text[0] == '#') continue;
    if (header) {
      header = false;
      continue;
    }
    const auto f = split(text, ',');
    if (f.size() != 6) throw std::runtime_error(path + ":" + std::to_string(line) + ": expected 6 fields");
    Row r;
    r.line = line;
    r.function = f[0];
    for (const auto& kv : split(f[1], ';')) {
      const auto eq = kv.find('=');
      if (eq != std::string::npos) r.options[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    r.f32 = f[2] == "1";
    for (const auto& a : split(f[3], ';')) r.args.push_back(numbers(a));
    r.result = f[4];
    r.result_f32 = f[5];
    rows.push_back(r);
  }
  return rows;
}

inline Meta load_meta(const std::string& module) {
  Meta meta;
  std::ifstream in(std::string(MORE_TRANSFORMATIONS_TEST_DATA) + "/" + module + ".csv");
  std::string text;
  while (std::getline(in, text)) {
    if (text.rfind("#! floor_m ", 0) == 0) {
      for (const auto& kv : split(text.substr(11), ' ')) {
        if (kv.rfind("f64=", 0) == 0) meta.floor_m64 = std::strtod(kv.c_str() + 4, nullptr);
        if (kv.rfind("f32=", 0) == 0) meta.floor_m32 = std::strtod(kv.c_str() + 4, nullptr);
      }
    } else if (text.rfind("#! kinds ", 0) == 0) {
      const auto f = split(text.substr(9), ' ');
      if (f.size() == 2) meta.kinds[f[0]] = f[1];
    }
  }
  return meta;
}

/// The arguments and options of one row, in the scalar type S.
template <class S>
class Args {
 public:
  explicit Args(const Row& row) : row_(row) {
    for (const auto& a : row.args) {
      std::vector<S> v;
      for (double x : a) v.push_back(static_cast<S>(x));  // round to nearest, as numpy's astype(float32)
      a_.push_back(v);
    }
  }
  std::size_t count() const { return a_.size(); }
  std::size_t n(std::size_t i) const { return a_.at(i).size(); }
  S s(std::size_t i) const { return a_.at(i).at(0); }
  template <int N>
  Eigen::Matrix<S, N, 1> v(std::size_t i) const {
    Eigen::Matrix<S, N, 1> out;
    if (n(i) != static_cast<std::size_t>(N)) throw std::runtime_error("argument size");
    for (int k = 0; k < N; ++k) out(k) = a_[i][k];
    return out;
  }
  Eigen::Matrix<S, Eigen::Dynamic, 1> x(std::size_t i) const {
    Eigen::Matrix<S, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(n(i)));
    for (std::size_t k = 0; k < n(i); ++k) out(static_cast<Eigen::Index>(k)) = a_[i][k];
    return out;
  }
  template <int R, int C>
  Eigen::Matrix<S, R, C> m(std::size_t i) const {
    Eigen::Matrix<S, R, C> out;
    if (n(i) != static_cast<std::size_t>(R * C)) throw std::runtime_error("argument size");
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) out(r, c) = a_[i][static_cast<std::size_t>(r * C + c)];
    return out;
  }
  /// An argument of N rows of `cols` numbers.
  template <int C>
  Eigen::Matrix<S, Eigen::Dynamic, C> rows(std::size_t i) const {
    const auto count = static_cast<Eigen::Index>(n(i) / C);
    Eigen::Matrix<S, Eigen::Dynamic, C> out(count, C);
    for (Eigen::Index r = 0; r < count; ++r)
      for (int c = 0; c < C; ++c) out(r, c) = a_[i][static_cast<std::size_t>(r * C + c)];
    return out;
  }
  /// An argument as a dynamic matrix of `rows` rows (row-major numbers); std::invalid_argument if the count does not
  /// divide (the shape is not in the file: a non-square matrix is a count that is not a square).
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> dyn(std::size_t i, Eigen::Index rows) const {
    if (rows == 0 || static_cast<Eigen::Index>(n(i)) % rows != 0) throw std::invalid_argument("argument shape");
    const Eigen::Index cols = static_cast<Eigen::Index>(n(i)) / rows;
    Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> out(rows, cols);
    for (Eigen::Index r = 0; r < rows; ++r)
      for (Eigen::Index c = 0; c < cols; ++c) out(r, c) = a_[i][static_cast<std::size_t>(r * cols + c)];
    return out;
  }
  /// An argument as a dynamic square matrix; std::invalid_argument if the count is not a square (every such row of the
  /// files is a non-square matrix, for which Python raises).
  Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic> square(std::size_t i) const {
    Eigen::Index k = 0;
    while (static_cast<std::size_t>((k + 1) * (k + 1)) <= n(i)) ++k;
    if (static_cast<std::size_t>(k * k) != n(i)) throw std::invalid_argument("argument is not square");
    return dyn(i, k);
  }
  bool has(const std::string& key) const { return row_.options.count(key) > 0; }
  /// The unit option of a geodetic row: Python's default there is degrees.
  more_transformations::Unit geodetic_unit() const {
    return opt("unit", "deg") == "rad" ? more_transformations::Unit::rad : more_transformations::Unit::deg;
  }
  std::string opt(const std::string& key, const std::string& fallback) const {
    const auto it = row_.options.find(key);
    return it == row_.options.end() ? fallback : it->second;
  }
  double num(const std::string& key, double fallback) const {
    return has(key) ? std::strtod(opt(key, "").c_str(), nullptr) : fallback;
  }
  more_transformations::Unit unit() const {
    return opt("unit", "rad") == "deg" ? more_transformations::Unit::deg : more_transformations::Unit::rad;
  }
  more_transformations::Frame frame() const {
    return opt("frame", "NED") == "ENU" ? more_transformations::Frame::ENU : more_transformations::Frame::NED;
  }
  more_transformations::Wrap wrap() const {
    return opt("wrap", "signed") == "positive" ? more_transformations::Wrap::positive
                                                 : more_transformations::Wrap::signed_;
  }

 private:
  const Row& row_;
  std::vector<std::vector<S>> a_;
};

inline void put(std::vector<double>& out, double x) { out.push_back(x); }
inline void put(std::vector<double>& out, float x) { out.push_back(static_cast<double>(x)); }
template <class D>
void put(std::vector<double>& out, const Eigen::MatrixBase<D>& m) {
  for (Eigen::Index r = 0; r < m.rows(); ++r)
    for (Eigen::Index c = 0; c < m.cols(); ++c) out.push_back(static_cast<double>(m(r, c)));
}

/// The flattened result: scalars and Eigen matrices (row-major), in order.
template <class... T>
std::vector<double> out(const T&... xs) {
  std::vector<double> o;
  (put(o, xs), ...);
  return o;
}

template <class S>
using Fn = std::function<std::vector<double>(const Args<S>&)>;

template <class S>
using Table = std::map<std::string, Fn<S>>;

inline std::string show(const std::vector<double>& v) {
  std::ostringstream s;
  s.precision(17);
  for (double x : v) s << x << ' ';
  return s.str();
}

/// Whether the first `n` arguments of a row hold a nan or an infinity, or one of the arguments listed in `latitudes`
/// (indices) has a magnitude beyond 90 degrees (pi / 2 radians for unit=rad): what release 1.0.1 refuses in the geodetic
/// functions that take a position, at the binary64 arguments of the row or, with `single`, at their binary32 roundings.
inline bool non_finite_or_beyond_pole(const Row& row, std::size_t n, const std::vector<std::size_t>& latitudes, bool single) {
  const bool rad = row.options.count("unit") && row.options.at("unit") == "rad";
  const double limit = rad ? 1.5707963267948966 : 90.0;
  if (row.args.size() < n) return false;
  // a float row is Python at the arguments rounded to binary32: the float pi / 2 is above the binary64 one
  const auto value = [&](std::size_t i) { return single ? static_cast<double>(static_cast<float>(row.args[i][0])) : row.args[i][0]; };
  for (std::size_t i = 0; i < n; ++i)
    if (row.args[i].empty() || !std::isfinite(value(i))) return true;
  for (const std::size_t i : latitudes)
    if (std::abs(value(i)) > limit) return true;
  return false;
}

/// Compare every row of tests/data/<module>.csv with the C++ function of the same name. In float only the rows
/// marked f32 are compared, with the Python result at the binary32-rounded arguments. `tolerance` overrides the
/// default tolerance for single functions. Every function of the file needs a dispatcher, every dispatcher a row.
/// `refused_since_1_0_1` marks rows whose Python 1.0.0 result is a value, or an error of another kind, that release
/// 1.0.1 refuses with ValueError; the library follows 1.0.1, so such a row must raise std::invalid_argument and its
/// expected result is not compared.
template <class S>
void run_vectors(const std::string& module, const Table<S>& table, const std::map<std::string, double>& tolerance = {},
                 const std::function<bool(const Row&)>& refused_since_1_0_1 = nullptr) {
  constexpr bool single = std::is_same<S, float>::value;
  const auto rows = load(module);
  const Meta meta = load_meta(module);
  ASSERT_FALSE(rows.empty());
  std::set<std::string> seen;
  int compared = 0;
  for (const auto& row : rows) {
    seen.insert(row.function);
    const auto it = table.find(row.function);
    if (it == table.end()) {
      ADD_FAILURE() << module << ".csv: no C++ function for " << row.function;
      continue;
    }
    if (single && !row.f32) continue;
    std::string expected = single ? row.result_f32 : row.result;
    if (refused_since_1_0_1 && refused_since_1_0_1(row)) expected = "raises:invalid_argument";
    const auto tol_it = tolerance.find(row.function);
    const double tol = tol_it == tolerance.end() ? default_tolerance<S>() : tol_it->second;
    const Args<S> args(row);
    std::string raised;
    std::vector<double> got;
    try {
      got = it->second(args);
    } catch (const std::invalid_argument&) {
      raised = "raises:invalid_argument";
    } catch (const std::domain_error&) {
      raised = "raises:domain_error";
    }
    ++compared;
    const std::string where = module + ".csv:" + std::to_string(row.line) + " " + row.function;
    if (expected.rfind("raises:", 0) == 0 || !raised.empty()) {
      EXPECT_EQ(raised, expected.rfind("raises:", 0) == 0 ? expected : std::string()) << where << " got " << show(got);
      continue;
    }
    const auto want = numbers(expected);
    if (want.size() != got.size()) {
      ADD_FAILURE() << where << ": " << got.size() << " values, expected " << want.size();
      continue;
    }
    const auto kinds = meta.kinds.find(row.function);
    const double metres = single ? meta.floor_m32 : meta.floor_m64;
    const double angle = metres / 6378137.0 * (row.options.count("unit") && row.options.at("unit") == "rad"
                                                   ? 1.0
                                                   : 180.0 / 3.141592653589793);
    for (std::size_t k = 0; k < want.size(); ++k) {
      const char kind = kinds != meta.kinds.end() && k < kinds->second.size() ? kinds->second[k] : '-';
      const double floor = kind == 'm'   ? metres
                           : kind == 'a' ? angle
                           : kind == 'b' && k + 1 < want.size() && std::isfinite(want[k + 1])
                               ? angle * 6378137.0 / std::max(want[k + 1], 1.0)  // metres over the range
                               : 0.0;
      const double r = want[k], c = got[k];
      const bool ok = std::isnan(r) ? std::isnan(c)
                      : std::isinf(r) ? c == r
                                      : std::abs(c - r) <= tol * (1.0 + std::abs(r)) + floor;
      if (!ok) {
        ADD_FAILURE() << where << " element " << k << ": got " << show(got) << "expected " << show(want);
        break;
      }
    }
  }
  for (const auto& entry : table) {
    if (!seen.count(entry.first)) ADD_FAILURE() << module << ".csv has no rows for " << entry.first;
  }
  std::cout << "[ vectors  ] " << module << " " << (single ? "float" : "double") << ": " << compared
            << " rows compared with Python\n";
}

}  // namespace mt_test
