// World and body frame conventions: NED/FRD (marine, Fossen) and ENU/FLU (ROS, REP-103), and every other
// right-handed triad of axes.
//
// Equations:
// - NED: x north, y east, z down; BODY: x forward, y starboard, z down (Fossen 2011, section 2.1, p. 17).
//   ENU: x east, y north, z up; FLU: x forward, y left, z up (REP-103, "Axis Orientation").
// - R_NED_ENU swaps x and y and negates z; R_FRD_FLU negates y and z; both are rotations by 180 degrees and
//   their own inverses.
// - Attitude: R_enu_flu = R_NED_ENU R_bn R_FRD_FLU (Fossen 2011, eq. 2.8, p. 20, applied to each swap); quaternions
//   through R(q) (Fossen 2011, eq. 2.56, p. 28) and Shepperd's extraction (Fossen 2011, Algorithm 2.2, p. 32).
// - Any other right-handed triad is a signed permutation of NED (world) or FRD (body): R_world and R_body give its
//   rows, v_frame = R v_ned. to_frame applies Rw, Rb to vectors, Rw R_bn Rb^T to rotations (and, through the
//   rotation matrix, to quaternions and Euler angles); covariance_to_frame gives T P T^T.
//
// Triads: a Triad is the three letters of the axes of a frame. World letters are N, E, S, W, U, D (the directions of
// the x, y and z axes: "NED", "ENU", "NWU", "EUS", ...), body letters F, B, R, L, D, U ("FRD", "FLU", "RDF", ...);
// any case and surrounding blanks. world_triad / body_triad / triad(name) build one and throw
// std::invalid_argument for a letter that is not an axis letter, an axis line (N/S, E/W, U/D or F/B, R/L, U/D) used
// twice, or a left-handed triad. triad(name) decides world or body from the letters (N, E, S or W: world; F, B, R or
// L: body); "DU?"-only names cannot be valid. Frame and Body convert to Triad implicitly.
//
// Kinds: the Python function to_frame(x, kind=..., frame=..., body=...) has one C++ function per kind, because the
// result type differs: to_frame_world, to_frame_body, to_frame_rotation, to_frame_quat, to_frame_euler, and the
// same with from_frame_. A vector of 3 or 6 elements (6: stacked [linear; angular], converted with blockdiag(R, R))
// is one vector, a 3 x 3 matrix passed to to_frame_world is NOT three row vectors (single values only). The
// covariance functions take the kind as the Kind enumerator, as Python takes a string; the kinds rotation, quat and
// euler throw std::invalid_argument there.
//
// Differences from Python: single values only (no batches); R_world, R_body and the swap matrices are functions
// returning a matrix; the output of euler_to_enu_flu is an euler::EulerAngles (roll, pitch, yaw in its three
// members); yaw functions take the Unit enumerator.
//
// References:
// - Fossen, T. I. (2011). Handbook of Marine Craft Hydrodynamics and Motion Control. Wiley. Section 2.1, p. 17;
//   eq. 2.8, p. 20; eqs. 2.16, 2.18, p. 22; eq. 2.56, p. 28; Algorithms 2.2 and 2.3, pp. 32-33.
// - Foote, T., Purvis, M. (2010). ROS Enhancement Proposal 103, "Standard Units of Measure and Coordinate
//   Conventions".
#pragma once

#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

#include <Eigen/Core>

#include "more_transformations/angles.hpp"
#include "more_transformations/detail/checks.hpp"
#include "more_transformations/euler.hpp"
#include "more_transformations/options.hpp"
#include "more_transformations/quaternion.hpp"
#include "more_transformations/types.hpp"

namespace more_transformations::frames {

/// What a quantity is, for the covariance functions: a world vector, a body vector, a rotation matrix, a
/// quaternion or Euler angles.
enum class Kind { world, body, rotation, quat, euler };

/// The three axes of a world or body frame, as a signed permutation of NED (world) or FRD (body): row k is the unit
/// vector of axis k in NED (FRD) coordinates.
class Triad {
 public:
  /// The triad of the letters of `name` (world: N E S W U D; body: F B R L U D), any case, blanks around ignored.
  /// Throws std::invalid_argument: see the header.
  Triad(std::string_view name, bool world) : world_(world) {
    const char* what = world ? "world frame" : "body frame";
    std::size_t b = 0, e = name.size();
    while (b < e && std::isspace(static_cast<unsigned char>(name[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(name[e - 1]))) --e;
    name_ = std::string(name.substr(b, e - b));
    for (char& c : name_) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (name_.size() != 3) fail(what, name, "must be three letters from");
    for (int k = 0; k < 3; ++k) {
      int axis[3];
      if (!letter(name_[static_cast<std::size_t>(k)], world, axis)) fail(what, name, "must be three letters from");
      for (int j = 0; j < 3; ++j) rows_(k, j) = axis[j];
    }
    for (int a = 0; a < 3; ++a)
      for (int b2 = a + 1; b2 < 3; ++b2)
        if ((rows_.row(a).cwiseAbs() - rows_.row(b2).cwiseAbs()).cwiseAbs().sum() == 0)
          throw std::invalid_argument(std::string(what) + " '" + name_ + "' uses one axis line twice");
    if (rows_.template cast<double>().determinant() < 0)
      throw std::invalid_argument(std::string(what) + " '" + name_ + "' is left-handed (determinant -1)");
  }
  /// NED or ENU.
  Triad(Frame frame) : Triad(frame == Frame::NED ? "NED" : "ENU", true) {}  // NOLINT: implicit by design
  /// FRD or FLU.
  Triad(Body body) : Triad(body == Body::FRD ? "FRD" : "FLU", false) {}  // NOLINT: implicit by design

  bool is_world() const noexcept { return world_; }
  bool is_body() const noexcept { return !world_; }
  /// The letters, upper case.
  const std::string& name() const noexcept { return name_; }
  /// The axis matrix, entries 0, +1, -1.
  template <class S = double>
  Mat3<S> matrix() const noexcept {
    return rows_.template cast<S>();
  }

 private:
  static bool letter(char c, bool world, int (&axis)[3]) {
    const char* set = world ? "NSEWDU" : "FBRLDU";
    const int table[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (int i = 0; i < 6; ++i) {
      if (set[i] == c) {
        for (int j = 0; j < 3; ++j) axis[j] = table[i][j];
        return true;
      }
    }
    return false;
  }
  [[noreturn]] static void fail(const char* what, std::string_view name, const char* why) {
    throw std::invalid_argument(std::string(what) + " " + why + " " + "three axis letters (any case), got '" +
                                std::string(name) + "'");
  }
  Eigen::Matrix<int, 3, 3> rows_;
  std::string name_;
  bool world_;
};

/// A world triad from its letters ("NED", "ENU", "NWU", "EUS", ...).
inline Triad world_triad(std::string_view name) { return Triad(name, true); }

/// A body triad from its letters ("FRD", "FLU", "RDF", ...).
inline Triad body_triad(std::string_view name) { return Triad(name, false); }

/// The triad of a name that is world or body by its letters: N, E, S or W make it world, F, B, R or L body.
/// Throws std::invalid_argument for a name with neither, with both, or an invalid triad.
inline Triad triad(std::string_view name) {
  bool w = false, b = false;
  for (char c : name) {
    const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    w = w || u == 'N' || u == 'E' || u == 'S' || u == 'W';
    b = b || u == 'F' || u == 'B' || u == 'R' || u == 'L';
  }
  if (w == b) throw std::invalid_argument("cannot tell a world from a body triad: '" + std::string(name) + "'");
  return Triad(name, w);
}

/// Normalised world-frame name: NED or ENU in any case. Throws std::invalid_argument for anything else.
inline Frame frame_name(std::string_view frame) {
  std::size_t b = 0, e = frame.size();
  while (b < e && std::isspace(static_cast<unsigned char>(frame[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(frame[e - 1]))) --e;
  std::string s(frame.substr(b, e - b));
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (s == "NED") return Frame::NED;
  if (s == "ENU") return Frame::ENU;
  throw std::invalid_argument("frame must be 'NED' or 'ENU' (any case), got '" + std::string(frame) + "'");
}

/// World-frame axis swap NED <-> ENU (its own inverse): v_enu = R_NED_ENU v_ned.
template <class S = double>
Mat3<S> R_NED_ENU() noexcept {
  Mat3<S> R;
  R << S(0), S(1), S(0), S(1), S(0), S(0), S(0), S(0), S(-1);
  return R;
}

/// Body-frame axis swap FRD <-> FLU (its own inverse): v_flu = R_FRD_FLU v_frd.
template <class S = double>
Mat3<S> R_FRD_FLU() noexcept {
  Mat3<S> R;
  R << S(1), S(0), S(0), S(0), S(-1), S(0), S(0), S(0), S(-1);
  return R;
}

/// World vector [n, e, d] to [e, n, u] (Fossen 2011, p. 17; REP-103). The swap is its own inverse.
template <class D>
Vec3<typename D::Scalar> ned_to_enu(const Eigen::MatrixBase<D>& v) {
  using S = typename D::Scalar;
  return R_NED_ENU<S>() * more_transformations::detail::vec<3>(v, "v");
}

/// World vector [e, n, u] to [n, e, d].
template <class D>
Vec3<typename D::Scalar> enu_to_ned(const Eigen::MatrixBase<D>& v) {
  return ned_to_enu(v);
}

/// Body vector [forward, right, down] to [forward, left, up].
template <class D>
Vec3<typename D::Scalar> frd_to_flu(const Eigen::MatrixBase<D>& v) {
  using S = typename D::Scalar;
  return R_FRD_FLU<S>() * more_transformations::detail::vec<3>(v, "v");
}

/// Body vector [forward, left, up] to [forward, right, down].
template <class D>
Vec3<typename D::Scalar> flu_to_frd(const Eigen::MatrixBase<D>& v) {
  return frd_to_flu(v);
}

/// BODY(FRD)-to-NED rotation matrix to the BODY(FLU)-to-ENU one, R_NED_ENU R_bn R_FRD_FLU (Fossen 2011, eq. 2.8,
/// p. 20). A vehicle level and heading north (R_bn = I) becomes a +90 degree yaw about the ENU z axis.
template <class D>
Mat3<typename D::Scalar> R_to_enu_flu(const Eigen::MatrixBase<D>& R_bn) {
  using S = typename D::Scalar;
  return R_NED_ENU<S>() * more_transformations::detail::mat<3, 3>(R_bn, "R_bn") * R_FRD_FLU<S>();
}

/// BODY(FLU)-to-ENU rotation matrix to the BODY(FRD)-to-NED one, the inverse of R_to_enu_flu (the same sandwich).
template <class D>
Mat3<typename D::Scalar> R_from_enu_flu(const Eigen::MatrixBase<D>& R) {
  using S = typename D::Scalar;
  return R_NED_ENU<S>() * more_transformations::detail::mat<3, 3>(R, "R") * R_FRD_FLU<S>();
}

/// BODY(FRD)-to-NED unit quaternion (w, x, y, z) to the BODY(FLU)-to-ENU one, canonical (w >= 0). Throws
/// std::invalid_argument for |q| < 1e-15.
template <class D>
Quat<typename D::Scalar> q_to_enu_flu(const Eigen::MatrixBase<D>& q) {
  return quaternion::from_R_bn(R_to_enu_flu(quaternion::R_bn(q)));
}

/// BODY(FLU)-to-ENU unit quaternion to the BODY(FRD)-to-NED one, canonical (w >= 0).
template <class D>
Quat<typename D::Scalar> q_from_enu_flu(const Eigen::MatrixBase<D>& q) {
  return quaternion::from_R_bn(R_from_enu_flu(quaternion::R_bn(q)));
}

/// Axis matrix of a world frame, v_frame = R_world(frame) v_ned: row k is the unit vector of axis k of the frame in
/// NED coordinates (N = (1, 0, 0), E = (0, 1, 0), D = (0, 0, 1), S, W, U their negatives). Orthogonal, determinant
/// +1. Throws std::invalid_argument for a body triad.
template <class S = double>
Mat3<S> R_world(const Triad& frame) {
  if (!frame.is_world()) throw std::invalid_argument("frame must be a world triad, got the body triad " + frame.name());
  return frame.matrix<S>();
}

/// R_world of the letters of a world frame ("NED", "ENU", "NWU", "EUS", ...).
template <class S = double>
Mat3<S> R_world(std::string_view frame) {
  return world_triad(frame).matrix<S>();
}

/// Axis matrix of a body frame, v_body = R_body(body) v_frd: row k is the unit vector of axis k in FRD coordinates
/// (F = (1, 0, 0), R = (0, 1, 0), D = (0, 0, 1), B, L, U their negatives). Throws std::invalid_argument for a world
/// triad.
template <class S = double>
Mat3<S> R_body(const Triad& body) {
  if (!body.is_body()) throw std::invalid_argument("body must be a body triad, got the world triad " + body.name());
  return body.matrix<S>();
}

/// R_body of the letters of a body frame ("FRD", "FLU", "RDF", ...).
template <class S = double>
Mat3<S> R_body(std::string_view body) {
  return body_triad(body).matrix<S>();
}

namespace detail {

/// The pair of axis matrices, (Rw, Rb) for a conversion to the frames, their transposes (the inverses) for the way
/// back; both triads are checked.
template <class S>
struct Pair {
  Mat3<S> Rw, Rb;
};

template <class S>
Pair<S> pair(const Triad& frame, const Triad& body, bool to) {
  const Mat3<S> Rw = R_world<S>(frame), Rb = R_body<S>(body);
  return to ? Pair<S>{Rw, Rb} : Pair<S>{Rw.transpose(), Rb.transpose()};
}

/// The matrix R (n = 3) or blockdiag(R, R) (n = 6), of the size of the argument.
template <class S, int N>
Eigen::Matrix<S, N, N> transform_of(const Mat3<S>& R, Eigen::Index n) {
  Eigen::Matrix<S, N, N> T(n, n);
  T.setZero();
  T.topLeftCorner(3, 3) = R;
  if (n == 6) T.bottomRightCorner(3, 3) = R;
  return T;
}

/// A vector of 3 or 6 elements (fixed or dynamic) as R x or blockdiag(R, R) x; the result has the argument's type.
template <class D, class S = typename D::Scalar>
Eigen::Matrix<S, D::SizeAtCompileTime, 1> apply_vector(const Mat3<S>& R, const Eigen::MatrixBase<D>& x) {
  static_assert((D::SizeAtCompileTime == 3 || D::SizeAtCompileTime == 6 || D::SizeAtCompileTime == Eigen::Dynamic) &&
                    (D::RowsAtCompileTime == 1 || D::ColsAtCompileTime == 1 || D::RowsAtCompileTime == Eigen::Dynamic ||
                     D::ColsAtCompileTime == Eigen::Dynamic),
                "a vector of 3 or 6 elements is required");  // a fixed 2 x 3 is not a vector, whatever its size
  more_transformations::detail::check_scalar<S>();
  const Eigen::Index n = x.size();
  if (D::SizeAtCompileTime == Eigen::Dynamic && ((x.rows() != 1 && x.cols() != 1) || (n != 3 && n != 6)))
    throw std::invalid_argument("the last dimension must be 3 or 6, got " + std::to_string(x.rows()) + "x" +
                                std::to_string(x.cols()));
  Eigen::Matrix<S, D::SizeAtCompileTime, 1> v(n);
  for (Eigen::Index i = 0; i < n; ++i) v(i) = x(i);
  const Eigen::Matrix<S, D::SizeAtCompileTime, D::SizeAtCompileTime> T =
      transform_of<S, D::SizeAtCompileTime>(R, n);
  return T * v;
}

/// T P T^T for a covariance of 3 or 6 rows, fixed or dynamic.
template <class D, class S = typename D::Scalar>
typename D::PlainObject apply_covariance(const Mat3<S>& R, const Eigen::MatrixBase<D>& P) {
  static_assert((D::RowsAtCompileTime == Eigen::Dynamic || D::RowsAtCompileTime == 3 || D::RowsAtCompileTime == 6) &&
                    (D::ColsAtCompileTime == Eigen::Dynamic || D::ColsAtCompileTime == D::RowsAtCompileTime ||
                     D::RowsAtCompileTime == Eigen::Dynamic),
                "a covariance of 3 x 3 or 6 x 6 is required");
  more_transformations::detail::check_scalar<S>();
  if (P.rows() != P.cols() || (P.rows() != 3 && P.rows() != 6))
    throw std::invalid_argument("a covariance must be n x n with n = 3 or 6, got " + std::to_string(P.rows()) + "x" +
                                std::to_string(P.cols()));
  const Eigen::Matrix<S, D::RowsAtCompileTime, D::RowsAtCompileTime> T =
      transform_of<S, D::RowsAtCompileTime>(R, P.rows());
  return T * P * T.transpose();
}

template <class DR, class S = typename DR::Scalar>
Mat3<S> convert_rotation(const Pair<S>& p, const Eigen::MatrixBase<DR>& R) {
  return p.Rw * more_transformations::detail::mat<3, 3>(R, "R") * p.Rb.transpose();
}

}  // namespace detail

/// A world vector of 3 elements, or of 6 (stacked [linear; angular]: converted with blockdiag(R, R)), from NED to the
/// world frame `frame`: Rw v. `body` is checked only. Throws std::invalid_argument for a triad of the wrong kind or a
/// dynamic size other than 3 and 6. A fixed matrix that is not a vector (a 2 x 3) does not compile.
template <class D>
Eigen::Matrix<typename D::Scalar, D::SizeAtCompileTime, 1> to_frame_world(const Eigen::MatrixBase<D>& v,
                                                                          const Triad& frame = Frame::NED,
                                                                          const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, true);
  return detail::apply_vector(p.Rw, v);
}

/// A body vector (3 or 6 elements) from FRD to the body frame `body`: Rb v.
template <class D>
Eigen::Matrix<typename D::Scalar, D::SizeAtCompileTime, 1> to_frame_body(const Eigen::MatrixBase<D>& v,
                                                                         const Triad& frame = Frame::NED,
                                                                         const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, true);
  return detail::apply_vector(p.Rb, v);
}

/// A rotation R_bn (body to world) of the pair (NED, FRD) as the rotation of the pair (frame, body): Rw R_bn Rb^T
/// (Fossen 2011, eq. 2.8, p. 20).
template <class D>
Mat3<typename D::Scalar> to_frame_rotation(const Eigen::MatrixBase<D>& R, const Triad& frame = Frame::NED,
                                           const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  return detail::convert_rotation(detail::pair<S>(frame, body, true), R);
}

/// A scalar-first unit quaternion of (NED, FRD) as that of (frame, body), through the rotation matrix, so that
/// frame = ENU, body = FLU equals q_to_enu_flu. Canonical (w >= 0). Throws std::invalid_argument for |q| < 1e-15.
template <class D>
Quat<typename D::Scalar> to_frame_quat(const Eigen::MatrixBase<D>& q, const Triad& frame = Frame::NED,
                                       const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, true);
  return quaternion::from_R_bn(Mat3<S>(p.Rw * quaternion::R_bn(q) * p.Rb.transpose()));
}

/// ZYX Euler angles [phi, theta, psi] of (NED, FRD) as those of (frame, body), through the rotation matrix and
/// euler::from_R_bn: theta in [-pi/2, pi/2], and at gimbal lock of the new pair phi = 0 (an equivalent set).
template <class D>
Vec3<typename D::Scalar> to_frame_euler(const Eigen::MatrixBase<D>& e, const Triad& frame = Frame::NED,
                                        const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, true);
  const Vec3<S> a = more_transformations::detail::vec<3>(e, "e");
  const auto r = euler::from_R_bn(Mat3<S>(p.Rw * euler::R_bn(a(0), a(1), a(2)) * p.Rb.transpose()));
  return Vec3<S>(r.phi, r.theta, r.psi);
}

/// A world vector from the world frame `frame` back to NED, the inverse of to_frame_world.
template <class D>
Eigen::Matrix<typename D::Scalar, D::SizeAtCompileTime, 1> from_frame_world(const Eigen::MatrixBase<D>& v,
                                                                            const Triad& frame = Frame::NED,
                                                                            const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, false);
  return detail::apply_vector(p.Rw, v);
}

/// A body vector from the body frame `body` back to FRD.
template <class D>
Eigen::Matrix<typename D::Scalar, D::SizeAtCompileTime, 1> from_frame_body(const Eigen::MatrixBase<D>& v,
                                                                           const Triad& frame = Frame::NED,
                                                                           const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, false);
  return detail::apply_vector(p.Rb, v);
}

/// A rotation of (frame, body) back to (NED, FRD).
template <class D>
Mat3<typename D::Scalar> from_frame_rotation(const Eigen::MatrixBase<D>& R, const Triad& frame = Frame::NED,
                                             const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  return detail::convert_rotation(detail::pair<S>(frame, body, false), R);
}

/// A quaternion of (frame, body) back to (NED, FRD), canonical (w >= 0): q and -q are one rotation.
template <class D>
Quat<typename D::Scalar> from_frame_quat(const Eigen::MatrixBase<D>& q, const Triad& frame = Frame::NED,
                                         const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, false);
  return quaternion::from_R_bn(Mat3<S>(p.Rw * quaternion::R_bn(q) * p.Rb.transpose()));
}

/// Euler angles of (frame, body) back to (NED, FRD): an equivalent set, re-wrapped, and near gimbal lock of the pair
/// with the rotation about the vertical moved into psi.
template <class D>
Vec3<typename D::Scalar> from_frame_euler(const Eigen::MatrixBase<D>& e, const Triad& frame = Frame::NED,
                                          const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  const auto p = detail::pair<S>(frame, body, false);
  const Vec3<S> a = more_transformations::detail::vec<3>(e, "e");
  const auto r = euler::from_R_bn(Mat3<S>(p.Rw * euler::R_bn(a(0), a(1), a(2)) * p.Rb.transpose()));
  return Vec3<S>(r.phi, r.theta, r.psi);
}

/// Covariance (3 x 3, or 6 x 6 with the order [linear; angular], the angular part a small rotation about the fixed
/// axes of the frame) from NED/FRD to the world frame (Kind::world, T = Rw) or the body frame (Kind::body, T = Rb):
/// T P T^T. Throws std::invalid_argument for the other kinds (the covariance of a rotation, quaternion or Euler
/// angles needs the Jacobian of the conversion at the state), a triad of the wrong kind or a size other than 3 and 6.
template <class D>
typename D::PlainObject covariance_to_frame(const Eigen::MatrixBase<D>& P, Kind kind, const Triad& frame = Frame::NED,
                                            const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  if (kind != Kind::world && kind != Kind::body)
    throw std::invalid_argument(
        "kind must be world or body: the covariance of a rotation, quaternion or Euler angles needs the Jacobian of "
        "the conversion at the state");
  const auto p = detail::pair<S>(frame, body, true);
  return detail::apply_covariance(kind == Kind::world ? p.Rw : p.Rb, P);
}

/// Covariance from the frames back to NED/FRD, T^T P T, the inverse of covariance_to_frame.
template <class D>
typename D::PlainObject covariance_from_frame(const Eigen::MatrixBase<D>& P, Kind kind,
                                              const Triad& frame = Frame::NED, const Triad& body = Body::FRD) {
  using S = typename D::Scalar;
  if (kind != Kind::world && kind != Kind::body)
    throw std::invalid_argument(
        "kind must be world or body: the covariance of a rotation, quaternion or Euler angles needs the Jacobian of "
        "the conversion at the state");
  const auto p = detail::pair<S>(frame, body, false);
  return detail::apply_covariance(kind == Kind::world ? p.Rw : p.Rb, P);
}

/// ENU yaw (counter-clockwise from east) of a NED heading psi (clockwise from north): ssa(pi/2 - psi), in (-pi, pi]
/// ((-180, 180] for degrees). It is the yaw of euler_to_enu_flu.
template <class S>
S yaw_to_enu(S psi, Unit unit = Unit::rad) noexcept {
  more_transformations::detail::check_scalar<S>();
  const S quarter = unit == Unit::deg ? S(90) : more_transformations::detail::pi<S>() / S(2);
  return angles::ssa(quarter - psi, unit);
}

/// NED heading of an ENU yaw, the inverse of yaw_to_enu (the map is its own inverse).
template <class S>
S yaw_from_enu(S yaw, Unit unit = Unit::rad) noexcept {
  return yaw_to_enu(yaw, unit);
}

/// ZYX Euler angles of BODY(FRD) to NED as those of BODY(FLU) to ENU: (ssa(phi), -theta, ssa(pi/2 - psi)) (members
/// phi, theta, psi of the result are the roll, pitch and yaw), derived from R_NED_ENU = Rx(pi) Rz(-pi/2) and
/// R_FRD_FLU = Rx(pi) (Fossen 2011, eqs. 2.16, 2.18, p. 22). Roll and yaw are in (-pi, pi]; no gimbal-lock case
/// arises, so the angles stay continuous through theta = +-pi/2.
template <class S>
euler::EulerAngles<S> euler_to_enu_flu(S phi, S theta, S psi, Unit unit = Unit::rad) noexcept {
  return {angles::ssa(phi, unit), -theta, yaw_to_enu(psi, unit)};
}

/// ZYX Euler angles of BODY(FLU) to ENU as those of BODY(FRD) to NED, the inverse of euler_to_enu_flu (the map is
/// its own inverse): (ssa(roll), -pitch, ssa(pi/2 - yaw)).
template <class S>
euler::EulerAngles<S> euler_from_enu_flu(S roll, S pitch, S yaw, Unit unit = Unit::rad) noexcept {
  return euler_to_enu_flu(roll, pitch, yaw, unit);
}

}  // namespace more_transformations::frames
