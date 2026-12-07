#!/usr/bin/env python3
"""Write the test vectors of more_transformations_cpp from the installed Python library more_transformations.

The C++ tests compare every function with the Python function of the same name on these vectors. Install the
Python library from a release, never from a path, a checkout or an editable install:

    python3 -m venv /tmp/vectors && /tmp/vectors/bin/pip install more-transformations==1.1.1
    /tmp/vectors/bin/python -I tools/generate_vectors.py            # all modules, into tests/data
    /tmp/vectors/bin/python -I tools/generate_vectors.py angles     # one module

File format (``tests/data/<module>.csv``): comment lines start with ``#``; then a header and one row per case,
``function,options,f32,args,result,result_f32``:

* ``options``: ``name=value`` pairs separated by ``;`` (``unit=deg;frame=ENU``), empty for the defaults.
* ``args``: the arguments separated by ``;``, each one its numbers separated by spaces, row-major for a matrix.
* ``result``: the flattened result (tuples concatenated, matrices row-major), or ``raises:invalid_argument``
  (Python ``ValueError``) or ``raises:domain_error`` (``numpy.linalg.LinAlgError``).
* ``f32``: 1 if the row is also a single-precision case. ``result_f32`` is then Python evaluated at the arguments
  rounded to binary32. A row is a single-precision case only if the rounded arguments are finite and the result is
  insensitive at that precision: arguments moved by 2 binary32 ulps (all up, all down, and two draws of random directions) move every element
  of the result by at most ``2e-6 (1 + |r|)``, and raise or not alike.

Numbers are written with ``repr`` (an exact round trip; ``nan``, ``inf`` and ``-inf`` are read by ``strtod``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

DOMAIN_ERROR_PREFIXES = ("ecef_to_llh", "Latitude")  # messages of ValueErrors that mean "outside the domain"
OVERFLOW_GUARD = "each coordinate at most"  # the ecef_to_llh overflow guard (nan or beyond 1e100 m): a wrong argument
PERTURB_DRAWS = 4
EXTRA_DRAWS = 12  # more random draws for a module whose results are differences of large numbers (see KINDS)
PERTURB_ULPS = 2
SENSITIVITY = 2e-6

# Positions in metres of the geodetic modules (ecef, flat_earth, utm). An ECEF coordinate is 6.4e6 m: one binary32 ulp
# of it is 0.5 m and one binary64 ulp 1e-9 m, so a difference of two such numbers, or a height from them, carries
# that rounding whatever the size of the result. Tolerance and sensitivity of an element of kind "m" (metres) or
# "a" (a geodetic angle: the same length on the ellipsoid, FLOOR_M / a radians) get this absolute allowance on top
# of the relative one; "-" is no allowance. The file records the numbers and the kinds (lines "#! floor_m", "#! kinds")
# for the C++ runner.
FLOOR_M = {"f64": 5e-8, "f32": 8.0}
EARTH_A = 6378137.0


def _import_installed():
    """Import more_transformations and refuse a copy that is not an installed release."""
    import more_transformations

    location = Path(more_transformations.__file__).resolve()
    if not any(part in ("site-packages", "dist-packages") for part in location.parts):
        sys.exit(f"more_transformations is imported from {location}, not from an installed package")
    dist = importlib.metadata.distribution("more-transformations")
    direct = dist.read_text("direct_url.json")
    if direct and json.loads(direct).get("dir_info", {}).get("editable", False):
        sys.exit("more_transformations is an editable install; install a release")
    return more_transformations, dist.version


@dataclass
class Case:
    function: str
    args: list[Any]
    options: dict[str, Any] = field(default_factory=dict)
    call: Callable[..., Any] | None = None  # how to call Python, when it is not module.function(*args, **options)
    single: bool = True  # False: never a single-precision row (a branch threshold that C++ scales to the precision)
    fixed: tuple[int, ...] = ()  # arguments the single-precision sensitivity test does not move (zones, flags)


def _flatten(result: Any) -> list[float]:
    if isinstance(result, tuple):
        return [x for part in result for x in _flatten(part)]
    return [float(x) for x in np.asarray(result, dtype=float).ravel()]


def _evaluate(module: Any, case: Case, args: list[Any]) -> list[float] | str:
    fn = case.call or getattr(module, case.function)
    try:
        with np.errstate(all="ignore"):
            return _flatten(fn(*[np.array(a, dtype=float) if np.ndim(a) else float(a) for a in args], **case.options))
    except np.linalg.LinAlgError:  # a subclass of ValueError: caught first
        return "raises:domain_error"
    except ValueError as err:
        # A point or latitude outside the domain of the function, not a wrong argument (design, section 4)
        message = str(err)
        if message.startswith(DOMAIN_ERROR_PREFIXES) and OVERFLOW_GUARD not in message:
            return "raises:domain_error"
        return "raises:invalid_argument"


def _round32(args: list[Any]) -> list[Any]:
    with np.errstate(over="ignore"):
        return [np.asarray(a, dtype=np.float32).astype(float) for a in args]


def _nudge(args: list[Any], rng: np.random.Generator, draw: int, fixed: tuple[int, ...] = ()) -> list[Any]:
    """The binary32 arguments moved by PERTURB_ULPS ulps: all up (draw 0), all down (draw 1), else each element in a
    random direction."""
    out = []
    for i, a in enumerate(args):
        if i in fixed:
            out.append(a)
            continue
        x = np.array(a, dtype=np.float32, ndmin=1)
        up = np.full(x.shape, draw == 0) if draw < 2 else rng.random(x.shape) < 0.5
        target = np.where(up, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32)
        for _ in range(PERTURB_ULPS):
            x = np.nextafter(x, target)
        out.append(x.astype(float).reshape(np.shape(a)))
    return out


def _floors(kinds: str | None, unit: str, which: str, reference: list[float]) -> list[float]:
    """The absolute allowance of each element of the result (see FLOOR_M); a bearing ("b") is the allowance in metres
    over the range, which is the next element."""
    n = len(reference)
    if not kinds:
        return [0.0] * n
    to_unit = 180.0 / np.pi if unit == "deg" else 1.0
    out = []
    for i, k in enumerate(kinds):
        if k == "m":
            out.append(FLOOR_M[which])
        elif k == "a":
            out.append(FLOOR_M[which] / EARTH_A * to_unit)
        elif k == "b" and i + 1 < n and np.isfinite(reference[i + 1]):
            out.append(FLOOR_M[which] / max(reference[i + 1], 1.0) * to_unit)
        else:
            out.append(0.0)
    return out + [0.0] * (n - len(kinds))


def _spread_ok(reference: list[float], other: list[float] | str, floor: list[float]) -> bool:
    if isinstance(other, str) or len(other) != len(reference):
        return False
    for i, (r, o) in enumerate(zip(reference, other)):
        if np.isnan(r) and np.isnan(o):
            continue
        if not np.isfinite(r) or not np.isfinite(o):
            if r != o:
                return False
            continue
        if abs(o - r) > SENSITIVITY * (1.0 + abs(r)) + floor[i]:
            return False
    return True


def _single_precision(
    module: Any, case: Case, rng: np.random.Generator, kinds: str | None = None, extra: np.random.Generator | None = None
) -> tuple[bool, list[float] | str]:
    if not case.single:
        return False, ""
    rounded = _round32(case.args)
    if not all(np.all(np.isfinite(a)) for a in rounded) or not all(
        np.all(np.isfinite(np.asarray(a, dtype=float))) for a in case.args
    ):
        return False, ""
    reference = _evaluate(module, case, rounded)
    if isinstance(reference, str):  # an exception: kept if every nudged input raises alike
        same = all(_evaluate(module, case, _nudge(rounded, rng, k, case.fixed)) == reference for k in range(PERTURB_DRAWS))
        return same, reference
    if any(np.isfinite(r) and abs(r) > 1e37 for r in reference):
        return False, ""
    floor = _floors(kinds, case.options.get("unit", "deg"), "f32", reference)
    for k in range(PERTURB_DRAWS):
        if not _spread_ok(reference, _evaluate(module, case, _nudge(rounded, rng, k, case.fixed)), floor):
            return False, ""
    # a second generator, so that the draws of the modules written before it are unchanged: two points moved
    # alike keep their difference, and a difference of nearby positions needs more random directions to show it
    for _ in range(EXTRA_DRAWS if extra is not None else 0):
        if not _spread_ok(reference, _evaluate(module, case, _nudge(rounded, extra, 2, case.fixed)), floor):
            return False, ""
    return True, reference


def _numbers(values: Any) -> str:
    return " ".join(repr(float(x)) for x in np.asarray(values, dtype=float).ravel())


def _options(options: dict[str, Any]) -> str:
    return ";".join(f"{k}={v!r}" if isinstance(v, float) else f"{k}={v}" for k, v in options.items())


def _result(result: list[float] | str) -> str:
    return result if isinstance(result, str) else _numbers(result)


def write(
    module_name: str,
    cases: list[Case],
    out_dir: Path,
    version: str,
    names: list[str],
    skipped: dict[str, str],
    kinds: dict[str, str] | None = None,
) -> None:
    mt, _ = _import_installed()
    module = getattr(mt, module_name)
    missing = sorted(set(names) - {c.function for c in cases} - set(skipped))
    if missing:
        sys.exit(f"{module_name}: no vectors for {missing}")
    rng = np.random.default_rng(20261124)
    extra = np.random.default_rng(20261125) if kinds else None
    lines = [
        f"# Test vectors of more_transformations.{module_name}, from the Python library more_transformations {version}.",
        "# Written by tools/generate_vectors.py; do not edit.",
        *(f"# not mirrored: {name}: {why}" for name, why in sorted(skipped.items())),
        *(["#! floor_m " + " ".join(f"{k}={v!r}" for k, v in FLOOR_M.items())] if kinds else []),
        *(f"#! kinds {fn} {k}" for fn, k in sorted((kinds or {}).items())),
        "function,options,f32,args,result,result_f32",
    ]
    for case in cases:
        result = _evaluate(module, case, case.args)
        f32, result32 = _single_precision(module, case, rng, (kinds or {}).get(case.function), extra)
        args = ";".join(_numbers(a) for a in case.args)
        lines.append(f"{case.function},{_options(case.options)},{int(f32)},{args},{_result(result)},"
                     f"{_result(result32) if f32 else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{module_name}.csv").write_text("\n".join(lines) + "\n")
    print(f"{module_name}: {len(cases)} rows")


# ----------------------------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------------------------
PI = np.pi


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def cases_angles(mt: Any) -> list[Case]:
    rng = _rng(1)
    c: list[Case] = []
    special = [0.5, -0.5, PI, -PI, 1.5 * PI, -1.5 * PI, -4049.512930477243, 1e-17, -1e-16, np.nextafter(PI, 9.0),
               np.nextafter(-PI, -9.0), 1e16, 1e18, 1e100, 7.0, -7.0, 0.0, -0.0, np.nan, np.inf, -np.inf, 2 * PI]
    for x in special + list(rng.uniform(-20.0, 20.0, 12)):
        c.append(Case("ssa", [x]))
    for x in [190.0, -180.0, 180.0, 540.0, -190.5, 1e10, 359.999, -1e-20] + list(rng.uniform(-1000, 1000, 6)):
        c.append(Case("ssa", [x], {"unit": "deg"}))
    for x in [-1e-16, -1e-20, 7.0, 2 * PI, -2 * PI, 0.0, -0.0, PI, -PI, np.nan, np.inf, 1e16] + list(rng.uniform(-20, 20, 8)):
        c.append(Case("wrap_0_2pi", [x]))
    for x in [-90.0, 360.0, -1e-20, 720.5, -360.0] + list(rng.uniform(-1000, 1000, 4)):
        c.append(Case("wrap_0_2pi", [x], {"unit": "deg"}))
    c.append(Case("unwrap", [-179.0, 179.0], {"unit": "deg"}))
    c.append(Case("unwrap", [PI, -PI]))
    for _ in range(8):
        c.append(Case("unwrap", [rng.uniform(-PI, PI), rng.uniform(-30, 30)]))
    # its own generator for the arguments: the rows below do not move the other angle functions' arguments; the f32
    # flags are drawn from the module's one generator in write(), so inserted rows do change later rows' flags
    seq = _rng(11)
    # unwrap_sequence (Python 1.1.1): steps beyond half a turn, an exact -pi (counts as +pi) and +pi (kept) step, a nan
    for x in ([0.5], [0.0, -PI], [0.0, PI], [PI, -PI, PI], [0.0, 1.0, -3.0, 2.5, -2.9], [0.0, np.nan, 1.0],
               [-PI, 0.0, -PI, 0.0], [0.1, 0.1 + PI - 1e-9, 0.1 + 2 * PI - 2e-9]):
        c.append(Case("unwrap_sequence", [np.array(x)]))
    for x in ([0.0, -180.0], [0.0, 180.0], [170.0, -170.0, -160.0, 170.0, 10.0, -170.0], [0.0, 90.0, 180.0, -90.0, 0.0],
              [-180.0, 180.0, -180.0], [10.0, 350.0, 10.0, 350.0]):
        c.append(Case("unwrap_sequence", [np.array(x)], {"unit": "deg"}))
    for n in (2, 5, 20, 100):  # wrapped angles drawn uniformly: most steps are corrected
        c.append(Case("unwrap_sequence", [seq.uniform(-PI, PI, n)]))
        c.append(Case("unwrap_sequence", [seq.uniform(-180.0, 180.0, n)], {"unit": "deg"}))
    for n in (30, 100):  # a slowly turning heading, wrapped: the output is the continuous heading
        turn = np.cumsum(seq.uniform(-0.9, 1.1, n))
        c.append(Case("unwrap_sequence", [np.array([float(mt.angles.ssa(t)) for t in turn])]))
    one = lambda x: mt.angles.circular_mean(x)  # noqa: E731 - the unweighted overload
    for x in ([PI - 0.1, -PI + 0.1], [0.0, PI], [0.3], [1.0, 2.0, 3.0]):
        c.append(Case("circular_mean", [x], call=one))
    for x, w in (([0.0, 1.0], [3.0, 1.0]), ([1.0, 1.0], [1e-200, 1e-200]), ([0.0, 0.5], [1e308, 1e308]),
                 ([0.0, PI], [1e200, 1e200]), ([0.0, 0.5], [0.0, 0.0]), ([0.0, PI - 1.5e-12], [1.0, 1.0]),
                 ([0.1, 0.2], [1.0, -1.0]), ([3.0, -3.0, 0.1], [0.0, 2.0, 0.0])):
        c.append(Case("circular_mean", [x, w]))
    for _ in range(5):
        c.append(Case("circular_mean", [rng.uniform(-PI, PI, 6), rng.uniform(0.0, 3.0, 6)]))
    signed = {"signed_weights": True}
    for x, w in (([0.0, 0.0], [-1.0, -1.0]), ([0.1, 0.2], [1.0, -1.0]), ([3.0, -3.0, 0.1], [-3.0, 2.0, 2.0]),
                 ([0.0, PI], [1.0, -1.0]), ([0.0, 0.5], [-1e308, 1e308]), ([0.0, 1.0], [3.0, 1.0])):
        c.append(Case("circular_mean", [x, w], signed))
    for _ in range(5):  # sigma-point weights of either sign
        c.append(Case("circular_mean", [rng.uniform(-PI, PI, 7), rng.uniform(-3.0, 3.0, 7)], signed))
    for v, o in (([0.0, 1.0], {}), ([1.0, 0.0], {"frame": "ENU"}), ([0.0, -1.0], {"wrap": "positive"}),
                 ([0.0, -1.0], {}), ([4.0, 3.0], {"frame": "ENU"}), ([-1.0, -0.0], {}), ([-0.0, 0.0], {}),
                 ([-0.0, -0.0], {}), ([0.0, -0.0], {}), ([1.0, 2.0, 3.0, 4.0], {}), ([2.0, 1.0, 0.5], {}),
                 ([-1.0, -1.0], {"frame": "ENU", "wrap": "positive"}), ([0.0, 0.0], {"wrap": "positive"})):
        c.append(Case("course_of", [v], o))
    for _ in range(6):
        c.append(Case("course_of", [rng.normal(size=2)]))
    for p, p0, o in (([3.0, 4.0], [0.0, 0.0], {}), ([4.0, 6.0, 0.0], [1.0, 2.0, 5.0], {}),
                     ([3e-200, 4e-200], [0.0, 0.0], {}), ([3e200, 4e200], [0.0, 0.0], {}),
                     ([4.0, -6.0, 7.0], [1.0, -2.0, 7.0], {"wrap": "positive"}),
                     ([-6.0, 4.0, 7.0], [-2.0, 1.0, 7.0], {"frame": "ENU"}), ([1.0, 1.0], [1.0, 1.0], {})):
        c.append(Case("bearing_and_range", [p, p0], o))
    for _ in range(6):
        c.append(Case("bearing_and_range", [rng.normal(size=3) * 100, rng.normal(size=3) * 100]))
    zeros = [[a, b, d] for a in (0.0, -0.0) for b in (0.0, -0.0) for d in (0.0, -0.0)]
    for v in [[1.0, 0.0, 1.0], [2.0, 1.0, 0.5], [-1.0, -0.5, 0.2], [0.0, 3.0, 0.0]] + zeros:
        c.append(Case("flow_angles", [v]))
    for _ in range(6):
        c.append(Case("flow_angles", [rng.normal(size=3)]))
    c.append(Case("from_flow_angles", [2.0, 0.0, 0.0]))
    for _ in range(6):
        c.append(Case("from_flow_angles", [rng.uniform(0, 5), rng.uniform(-PI, PI), rng.uniform(-1.5, 1.5)]))
    for v, o in (([0.0, 3.0, -4.0], {}), ([3.0, 4.0, -12.0], {}), ([-1.0, 0.5, 2.0], {}), ([4.0, 3.0, 12.0], {"frame": "ENU"}),
                 ([0.0, 0.0, 5.0], {}), ([0.0, 0.0, 0.0], {})):
        c.append(Case("azimuth_elevation", [v], o))
    for _ in range(6):
        c.append(Case("azimuth_elevation", [rng.normal(size=3) * 10]))
    c.append(Case("from_azimuth_elevation", [PI / 2, 0.0, 2.0]))
    for _ in range(4):
        args = [rng.uniform(-PI, PI), rng.uniform(-1.5, 1.5), rng.uniform(0, 100)]
        c.append(Case("from_azimuth_elevation", args))
        c.append(Case("from_azimuth_elevation", args, {"frame": "ENU"}))
    for p, p0, p1, o in (([3.0, 1.0], [1.0, 1.0], [1.0, 5.0], {}), ([3.0, 0.0], [0.0, 0.0], [10.0, 0.0], {}),
                         ([1.0, 1.0, -1.0], [0.0, 0.0, 0.0], [10.0, 0.0, -10.0], {}), ([1.0, 2.0], [0.0, 0.0], [0.0, 1.0], {}),
                         ([3.0, 4.0], [0.0, 0.0], [0.0, 1.0], {}), ([1.0, 2.0], [1.0, 1.0], [1.0, 1.0], {}),
                         ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0], {}), ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], {}),
                         ([3.0, 1.0], [1.0, 1.0], [5.0, 1.0], {"frame": "ENU"}),
                         ([1.0, 2.0, 3.0], [0.5, 0.0, 1.0], [4.0, -3.0, 2.0], {"frame": "ENU"})):
        c.append(Case("path_error", [p, p0, p1], o))
    for k in (2, 3, 3, 2, 3):
        c.append(Case("path_error", [rng.normal(size=k) * 10, rng.normal(size=k) * 10, rng.normal(size=k) * 10]))
    for p0, b, d, o in (([1.0, 1.0], PI / 2, 10.0, {}), ([1.0, -2.0, 7.0], -0.9272952180016122, 5.0, {}),
                        ([-2.0, 1.0, 7.0], -0.9272952180016122, 5.0, {"frame": "ENU"}), ([0.0, 0.0], 0.3, -4.0, {})):
        c.append(Case("destination", [p0, b, d], o))
    for k in (2, 3, 3):
        c.append(Case("destination", [rng.normal(size=k) * 10, rng.uniform(-PI, PI), rng.uniform(0, 50)]))
    return c


def cases_rotations(mt: Any) -> list[Case]:
    rng = _rng(2)
    c: list[Case] = []
    for fn in ("Rx", "Ry", "Rz"):
        for a in [0.0, 0.3, -1.2, 2.0, PI / 2, PI, -0.0, 1e-300] + list(rng.uniform(-10, 10, 3)):
            c.append(Case(fn, [a]))
    for v in ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]):
        c.append(Case("skew", [v]))
        c.append(Case("H_matrix", [v]))
    for _ in range(3):
        c.append(Case("skew", [rng.normal(size=3)]))
        c.append(Case("H_matrix", [rng.normal(size=3)]))
    S = mt.rotations.skew([1.0, 2.0, 3.0])
    c.append(Case("vex", [S]))
    c.append(Case("vex", [np.eye(3)]))
    c.append(Case("vex", [S + 1e-10 * np.eye(3)]))
    c.append(Case("vex", [S + 1e-6 * np.eye(3)], {"tol": 1e-5}))
    c.append(Case("vex", [S + 1e-6 * np.eye(3)]))
    c.append(Case("vex", [S], {"tol": float("nan")}))
    c.append(Case("vex", [mt.rotations.skew(rng.normal(size=3))]))
    phis = [[0.1, -0.2, 0.3], [0.0, 0.0, 0.0], [1e-14, 0.0, 0.0], [0.0, 2.0, 0.5], [0.0, 0.0, PI / 2], [0.0, 0.0, PI],
            [0.9e-12, 0.0, 0.0], [1.1e-12, 0.0, 0.0], [1e-6, -2e-6, 3e-6], [3.0, 0.5, -0.2]] + [rng.normal(size=3) for _ in range(4)]
    for w in phis:
        c.append(Case("from_rotation_vector", [w]))
    Rs = [mt.rotations.from_rotation_vector(w) for w in phis] + [
        mt.rotations.Rx(PI), mt.rotations.Ry(PI), mt.rotations.Rz(PI - 1e-9), mt.euler.R_bn(0.3, -0.2, 2.5)]
    for R in Rs:
        c.append(Case("to_rotation_vector", [R]))
        c.append(Case("angle_axis", [R]))
    R0 = mt.euler.R_bn(0.1, 0.2, 0.3)
    for R, o in ((R0 * 1.001, {}), (R0 * 1.001, {"step": 0}), (R0 * 1.0000001, {"step": 3}),
                 (R0 * 1.0000001, {"step": 100, "every": 50}), (R0 + 1e-4 * rng.normal(size=(3, 3)), {}),
                 (np.diag([1.0, 1.0, -1.0]), {"step": 0}), (R0 * 1.001, {"tol": 1e-2}),
                 (R0, {"step": -1}), (R0, {"every": 0}), (R0, {"tol": float("inf")})):
        c.append(Case("normalize", [R], o))
    return c


def cases_euler(mt: Any) -> list[Case]:
    rng = _rng(3)
    c: list[Case] = []
    triples = [(0.0, 0.0, PI / 2), (0.3, -0.2, 2.5), (0.1, PI / 2, 0.2), (-0.4, 1.5707963267948966, 2.0), (0.0, 0.0, 0.0),
               (0.1, -PI / 2, -3.0)] + [tuple(rng.uniform(-PI, PI, 3) * [1, 0.5, 1]) for _ in range(5)]
    for t in triples:
        c.append(Case("R_bn", list(t)))
        c.append(Case("R_nb", list(t)))
        c.append(Case("J_body_to_eta", list(t)))
        c.append(Case("J_eta_to_body", list(t)))
    for pt in ((0.3, -0.7), (-2.0, PI / 2), (0.0, 0.0)) + tuple(tuple(rng.uniform(-1.5, 1.5, 2)) for _ in range(3)):
        c.append(Case("R_bn_row3", list(pt)))
        c.append(Case("T_euler", list(pt)))
        c.append(Case("T_euler_inv", list(pt)))
    for th in (PI / 2, -PI / 2, PI / 2 - 1e-13, 3 * PI / 2):
        c.append(Case("T_euler", [0.3, th]))
        c.append(Case("T_euler_inv", [0.3, th]))
    mats = [mt.euler.R_bn(*t) for t in triples]
    # the gimbal neighbourhood: the switch c <= sqrt(eps) is 1.5e-8 in double and 3.5e-4 in float (double-only rows)
    for sign in (1.0, -1.0):
        for delta in (0.0, 1e-8, 1e-6):
            c.append(Case("from_R_bn", [mt.euler.R_bn(0.1, sign * (PI / 2 - delta), 0.2)], single=False))
    mats.append(mt.euler.R_bn(0.0, 0.3, -PI))
    over = mt.euler.R_bn(0.1, PI / 2, 0.2).copy()
    over[2, 0] = -1.0 - 2.220446049250313e-16
    mats += [over, np.zeros((3, 3)), mt.quaternion.R_bn(mt.quaternion.normalize([1.0, 0.0, 0.0, 1e-7]))]
    for R in mats:
        c.append(Case("from_R_bn", [R]))
    for _ in range(4):
        v, ang = rng.normal(size=3) * 3, rng.uniform(-PI, PI, 3)
        c.append(Case("body_to_ned", [v, *ang]))
        c.append(Case("ned_to_body", [v, *ang]))
        c.append(Case("R_bn_jacobian", [v, *ang]))
        c.append(Case("R_nb_jacobian", [v, *ang]))
        c.append(Case("T_euler_jacobian", [v, ang[0], ang[1] / 2]))
        nu6 = rng.normal(size=6)
        c.append(Case("relative_velocity", [nu6, rng.normal(size=3), *ang]))
    c.append(Case("R_bn_jacobian", [[1.0, -2.0, 0.5], 0.4, -0.6, 1.1]))
    c.append(Case("T_euler_jacobian", [[0.3, -0.1, 0.7], 0.4, -0.6]))
    for th in (PI / 2, PI / 2 - 1e-13, -PI / 2):
        c.append(Case("T_euler_jacobian", [[0.3, -0.1, 0.7], 0.4, th]))
    etas = [np.array([1.0, 2.0, 3.0, 0.1, -0.2, 1.3]), np.array([0.0, 0.0, 0.0, 0.2, PI / 2, 0.1])] + [rng.normal(size=6) for _ in range(3)]
    for eta in etas:
        nu = rng.normal(size=6)
        c.append(Case("eta_dot", [eta, nu]))
        c.append(Case("nu_from_eta_dot", [eta, nu]))
        c.append(Case("R_bn_dot", [eta, nu]))
    R0 = mt.euler.R_bn(0.1, 0.2, 0.3)
    for R, nu, dt, o in ((R0, [0.0, 0.0, 0.0, 0.1, 0.2, 0.3], 0.01, {}), (np.eye(3), [0.0, 0.0, 1.0], 0.1, {}),
                         (R0 * 1.001, [0.5, -0.2, 0.1], 0.05, {"step": 0}), (R0, [0.1, 0.2, 0.3, 1.0, -2.0, 0.5], 0.2, {"step": 7}),
                         (R0, [0.0, 0.0, 0.0], 0.0, {}), (R0, [0.1, 0.2, 0.3], 0.01, {"step": -1})):
        c.append(Case("integrate_R_bn", [R, nu, dt], o))
    return c


def _unit_q(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def cases_quaternion(mt: Any) -> list[Case]:
    rng = _rng(4)
    Q = mt.quaternion
    c: list[Case] = []
    qs = [np.array([0.9, 0.1, -0.3, 0.2]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([np.cos(PI / 4), 0.0, 0.0, np.sin(PI / 4)]),
          np.array([-0.5, 0.5, 0.5, -0.5]), np.array([2.0, 0.0, 0.0, 0.0])] + [rng.normal(size=4) for _ in range(4)]
    for q in qs:
        for fn in ("normalize", "conjugate", "R_bn", "R_nb", "T_quat", "to_euler", "to_rotation_vector", "to_double_gibbs",
                   "J_body_to_eta", "J_eta_to_body", "to_xyzw", "from_xyzw"):
            c.append(Case(fn, [q]))
    for q in (np.zeros(4), np.array([1e-16, 0.0, 0.0, 0.0])):
        for fn in ("normalize", "R_bn", "R_nb", "to_euler", "to_rotation_vector", "J_body_to_eta"):
            c.append(Case(fn, [q]))
    c.append(Case("to_double_gibbs", [[0.0, 1.0, 0.0, 0.0]]))
    for small in ([1.0, 1e-9, -2e-9, 0.0], [-1.0, 1e-9, 0.0, 3e-9], [1.0, 2e-8, 0.0, 0.0]):
        c.append(Case("to_rotation_vector", [small]))
    gimbal = [Q.from_euler(0.1, s * (PI / 2 - d), 0.2) for s in (1.0, -1.0) for d in (0.0, 1e-8, 1e-6)]
    for q in gimbal:  # the gimbal switch scales with the precision: double-only rows
        c.append(Case("to_euler", [q], single=False))
    for _ in range(4):
        q1, q2 = rng.normal(size=4), rng.normal(size=4)
        c.append(Case("multiply", [q1, q2]))
        c.append(Case("angle_between", [q1, q2]))
        c.append(Case("error", [q1, q2]))
    q1 = Q.from_euler(0.3, -0.2, 1.0)
    c.append(Case("angle_between", [q1, -q1]))
    c.append(Case("angle_between", [q1, q1]))
    for a, b in (([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
                 ([0.0, 0.0, 2.0], [0.0, 0.0, -3.0]), ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                 ) + tuple((rng.normal(size=3), rng.normal(size=3)) for _ in range(4)):
        c.append(Case("between_vectors", [a, b]))
    # 1 + a.b = 5e-7: the general branch in double; in float below the antiparallel threshold scaled to binary32
    c.append(Case("between_vectors", [[1.0, 1e-3, 0.0], [-1.0, 0.0, 0.0]], single=False))
    Rs = [mt.euler.R_bn(0.1, 0.2, 0.3), mt.rotations.Rx(PI - 0.1), mt.rotations.Ry(PI - 0.1), mt.rotations.Rz(PI - 0.1),
          mt.rotations.Rx(PI), np.eye(3)] + [Q.R_bn(rng.normal(size=4)) for _ in range(3)]
    for R in Rs:
        c.append(Case("from_R_bn", [R]))
    for t in [(0.0, 0.0, PI / 2), (0.3, -0.2, 2.5), (0.1, PI / 2, 0.2), (PI, 0.0, -PI)] + [tuple(rng.uniform(-PI, PI, 3)) for _ in range(4)]:
        c.append(Case("from_euler", list(t)))
    for _ in range(4):
        q, v, w = rng.normal(size=4), rng.normal(size=3), rng.normal(size=3)
        c.append(Case("body_to_ned", [v, q]))
        c.append(Case("ned_to_body", [v, q]))
        c.append(Case("q_dot", [q, w]))
        c.append(Case("integrate", [q, w, 0.01]))
        c.append(Case("normalization_feedback", [q, w]))
        c.append(Case("normalization_feedback", [q, w], {"gamma": 10.0}))
        c.append(Case("omega_matrix", [w]))
        c.append(Case("from_double_gibbs", [w]))
    c.append(Case("integrate", [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.01]))
    c.append(Case("integrate", [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.01]))
    c.append(Case("from_double_gibbs", [[0.0, 0.0, 0.0]]))
    for w in ([0.1, -0.2, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, PI], [1e-12, 0.0, 0.0], [0.0, 0.0, PI / 3], [4.0, -1.0, 2.0]):
        c.append(Case("from_rotation_vector", [w]))
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    c.append(Case("slerp", [q0, Q.from_rotation_vector([0.0, 0.0, 1e-5]), 1e5]))
    c.append(Case("slerp", [q0, Q.from_rotation_vector([0.0, 0.0, 1.0]), 0.5]))
    a0, a1 = Q.from_rotation_vector([0.3, -0.2, 0.5]), Q.from_rotation_vector([-0.4, 0.1, 0.9])
    for t in (0.0, 1.0, 0.5, -0.5, 2.0):
        c.append(Case("slerp", [a0, a1, t]))
    c.append(Case("slerp", [a0, -a1, 1.0]))
    c.append(Case("slerp", [a0, a0, 3.0]))
    c.append(Case("slerp", [a0, np.zeros(4), 0.5]))
    for angle in (1e-9, 1e-3, 1.0, 3.0, PI):
        axis = rng.normal(size=3)
        b0 = Q.from_rotation_vector(rng.normal(size=3))
        b1 = Q.multiply(b0, Q.from_rotation_vector(angle * axis / np.linalg.norm(axis)))
        c.append(Case("slerp", [b0, b1, float(rng.uniform(-2, 3))]))
    one = lambda qs: Q.mean(qs)  # noqa: E731 - the unweighted overload
    two = [Q.from_rotation_vector([0.0, 0.0, a]) for a in (0.1, 0.3)]
    c.append(Case("mean", [np.array(two)], call=one))
    base = Q.from_euler(0.2, -0.1, 1.0)
    near = np.array([Q.multiply(base, Q.from_rotation_vector(0.1 * rng.normal(size=3))) for _ in range(5)])
    near[1] = -near[1]
    c.append(Case("mean", [near], call=one))
    c.append(Case("mean", [near, rng.uniform(0.1, 2.0, 5)]))
    c.append(Case("mean", [near, [1.0, -1.0, 1.0, 1.0, 1.0]]))
    c.append(Case("mean", [near[:1]], call=one))
    c.append(Case("mean", [np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])], call=one))
    for _ in range(3):
        q = _unit_q(rng)
        eta7 = np.concatenate([rng.normal(size=3), q])
        c.append(Case("eta_dot", [eta7, rng.normal(size=6)]))
        c.append(Case("eta_dot", [q, rng.normal(size=6)]))
        c.append(Case("nu_from_eta_dot", [eta7, rng.normal(size=7)]))
        c.append(Case("nu_from_eta_dot", [q, rng.normal(size=7)]))
    return c


def _triads(letters: str, mt: Any, world: bool) -> list[str]:
    """Every valid (right-handed, three different axis lines) triad of the letters."""
    from itertools import permutations
    fn = mt.frames.R_world if world else mt.frames.R_body
    out = []
    for p in permutations(letters, 3):
        name = "".join(p)
        try:
            fn(name)
        except ValueError:
            continue
        out.append(name)
    return out


def cases_frames(mt: Any) -> list[Case]:
    rng = _rng(5)
    F = mt.frames
    c: list[Case] = []
    names = {"NED": 0.0, "ENU": 1.0}
    frame_name = lambda frame: names[F.frame_name(frame)]  # noqa: E731 - the result as an index
    for f in ("NED", "ENU", "ned", "enu", " enu ", "  NeD ", "NWU", "xyz", "", "NE", "ENUU"):
        c.append(Case("frame_name", [], {"frame": f}, call=frame_name))
    worlds, bodies = _triads("NESWUD", mt, True), _triads("FBRLDU", mt, False)
    assert len(worlds) == 24 and len(bodies) == 24
    for f in worlds + ["ned", " eNu ", "NEU", "NNE", "NE", "NEDX", "XYZ", "FLU", "SWU", "DNE", "UND"]:
        c.append(Case("R_world", [], {"frame": f}))
    for f in bodies + ["frd", " fLu ", "FRU", "FFR", "FR", "FRDX", "XYZ", "ENU", "NED", "RDF", "UFL"]:
        c.append(Case("R_body", [], {"body": f}))
    vectors = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-0.5, 4.0, 1e-3], [np.nan, 1.0, 2.0], [np.inf, 1.0, 2.0]]
    vectors += [rng.normal(size=3) * 10 for _ in range(4)]
    for v in vectors:
        for fn in ("ned_to_enu", "enu_to_ned", "frd_to_flu", "flu_to_frd"):
            c.append(Case(fn, [v]))
    Rs = [np.eye(3), mt.euler.R_bn(0.3, -0.2, 2.5), mt.rotations.Rx(np.pi), np.diag([1.0, -1.0, 1.0]),
          rng.normal(size=(3, 3))] + [mt.euler.R_bn(*rng.uniform(-PI, PI, 3) * [1, 0.5, 1]) for _ in range(4)]
    for R in Rs:
        c.append(Case("R_to_enu_flu", [R]))
        c.append(Case("R_from_enu_flu", [R]))
    qs = [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 1.0], [-0.5, 0.5, 0.5, -0.5], [2.0, 0.0, 0.0, 0.0],
          [0.0, 0.0, 0.0, 0.0], [1e-16, 0.0, 0.0, 0.0]] + [rng.normal(size=4) for _ in range(4)]
    for q in qs:
        c.append(Case("q_to_enu_flu", [q]))
        c.append(Case("q_from_enu_flu", [q]))
    for _ in range(3):
        c.append(Case("R_to_enu_flu", [mt.rotations.from_rotation_vector(rng.normal(size=3))]))

    pairs = [("NED", "FRD"), ("ENU", "FLU"), ("ENU", "FRD"), ("NED", "FLU"), ("NWU", "FRD"), ("EUS", "RDF"),
             ("ned", "frd"), ("SWD", "BLD"), ("DNE", "DFR"), ("UEN", "LFD")]
    pairs += [(str(rng.choice(worlds)), str(rng.choice(bodies))) for _ in range(6)]
    eulers = [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [-0.4, 1.0, 2.0], [0.3, -1.4, -3.0], [3.0, 0.5, 3.1]]
    eulers += [rng.uniform(-PI, PI, 3) * [1, 0.45, 1] for _ in range(4)]
    for fn in ("to_frame", "from_frame"):
        for fr, bo in pairs:
            opts = {"frame": fr, "body": bo}
            for v in ([1.0, 2.0, 3.0], rng.normal(size=3)):
                c.append(Case(fn, [v], {"kind": "world", **opts}))
                c.append(Case(fn, [v], {"kind": "body", **opts}))
            for v6 in ([1.0, 2.0, 3.0, 0.1, 0.2, 0.3], rng.normal(size=6)):
                c.append(Case(fn, [v6], {"kind": "world", **opts}))
                c.append(Case(fn, [v6], {"kind": "body", **opts}))
            for R in (Rs[1], Rs[5]):
                c.append(Case(fn, [R], {"kind": "rotation", **opts}))
            for q in ([0.9, 0.1, -0.3, 0.2], [0.5, 0.5, 0.5, 0.5], qs[-1]):
                c.append(Case(fn, [q], {"kind": "quat", **opts}))
            for e in eulers[:4] + [eulers[-1]]:
                c.append(Case(fn, [e], {"kind": "euler", **opts}))
        # defaults, errors, the gimbal neighbourhood of the pair (double-only rows)
        for kind, x in (("world", [1.0, 2.0, 3.0]), ("body", [1.0, 2.0, 3.0]), ("rotation", Rs[1]),
                        ("quat", [0.9, 0.1, -0.3, 0.2]), ("euler", [0.1, 0.2, 0.3])):
            c.append(Case(fn, [x], {"kind": kind}))
            c.append(Case(fn, [x], {"kind": kind, "frame": "XYZ"}))
            c.append(Case(fn, [x], {"kind": kind, "frame": "FLU"}))
            c.append(Case(fn, [x], {"kind": kind, "body": "NED"}))
            c.append(Case(fn, [x], {"kind": kind, "frame": "NEU"}))
            c.append(Case(fn, [x], {"kind": kind, "body": "FFR"}))
        c.append(Case(fn, [[1.0, 2.0]], {"kind": "world"}))
        c.append(Case(fn, [[1.0, 2.0, 3.0, 4.0]], {"kind": "body"}))
        c.append(Case(fn, [[0.0, 0.0, 0.0, 0.0]], {"kind": "quat", "frame": "ENU", "body": "FLU"}))
        c.append(Case(fn, [[1.0, 2.0, 3.0, 4.0]], {"kind": "euler"}))
        c.append(Case(fn, [[0.1, 0.2, 0.3]], {"kind": "euler", "frame": "ENU", "body": "FLU"}))
        for sign in (1.0, -1.0):  # the level vehicle of triad DFR is at gimbal lock; pitch +-pi/2 in NED/FRD likewise
            for delta in (0.0, 1e-8, 1e-6, 1e-3):
                c.append(Case(fn, [[0.1, sign * (PI / 2 - delta), 0.2]], {"kind": "euler"}, single=False))
                c.append(Case(fn, [[0.1, sign * (PI / 2 - delta), 0.2]],
                              {"kind": "euler", "frame": "ENU", "body": "FLU"}, single=False))
        c.append(Case(fn, [[0.0, 0.0, 0.0]], {"kind": "euler", "frame": "NED", "body": "DFR"}, single=False))
        c.append(Case(fn, [[0.3, -0.2, 1.0]], {"kind": "euler", "frame": "NED", "body": "DFR"}, single=False))

    def spd(n: int) -> np.ndarray:
        a = rng.normal(size=(n, n))
        return a @ a.T + n * np.eye(n)

    for fn in ("covariance_to_frame", "covariance_from_frame"):
        for fr, bo in pairs[:6]:
            for P in (spd(3), spd(6)):
                c.append(Case(fn, [P], {"kind": "world", "frame": fr, "body": bo}))
                c.append(Case(fn, [P], {"kind": "body", "frame": fr, "body": bo}))
        c.append(Case(fn, [np.diag([2.0, 1.0, 3.0])], {"kind": "world", "frame": "ENU"}))
        c.append(Case(fn, [spd(3)], {"kind": "world"}))
        for kind in ("rotation", "quat", "euler"):
            c.append(Case(fn, [spd(3)], {"kind": kind}))
        c.append(Case(fn, [spd(2)], {"kind": "world"}))
        c.append(Case(fn, [spd(4)], {"kind": "body"}))
        c.append(Case(fn, [np.arange(6.0).reshape(2, 3)], {"kind": "world"}))
        c.append(Case(fn, [spd(3)], {"kind": "world", "frame": "FLU"}))
        c.append(Case(fn, [spd(3)], {"kind": "body", "body": "NED"}))
    for unit in ("rad", "deg"):
        o = {} if unit == "rad" else {"unit": "deg"}
        angles = ([0.0, 90.0, -90.0, 180.0, -180.0, 270.0, 10.0, 30.0, 1e3, -359.0] if unit == "deg"
                  else [0.0, PI / 2, -PI / 2, PI, -PI, 3 * PI / 2, 0.3, -2.0, 50.0, np.nan])
        for x in angles:
            c.append(Case("yaw_to_enu", [x], o))
            c.append(Case("yaw_from_enu", [x], o))
        triples = ([[10.0, 20.0, 30.0], [0.0, 0.0, 0.0], [-190.0, 95.0, 400.0], [180.0, -90.0, -90.0]] if unit == "deg"
                   else [[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [PI, PI / 2, -PI], [-4.0, 1.6, 7.0]])
        triples += [list(rng.uniform(-PI, PI, 3) * ([1, 0.5, 1] if unit == "rad" else [57.0, 28.0, 57.0])) for _ in range(5)]
        for t in triples:
            c.append(Case("euler_to_enu_flu", t, o))
            c.append(Case("euler_from_enu_flu", t, o))
    return c


def cases_linalg(mt: Any) -> list[Case]:
    rng = _rng(6)
    L = mt.linalg
    c: list[Case] = []

    def spd(n: int) -> np.ndarray:
        a = rng.normal(size=(n, n))
        return a @ a.T + n * np.eye(n)

    sym = lambda n: (lambda a: a + a.T)(rng.normal(size=(n, n)))  # noqa: E731
    mats = [np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[3.0]]), rng.normal(size=(3, 3)), rng.normal(size=(4, 4)),
            sym(3), np.eye(2), np.zeros((2, 2)), np.array([[1.0, 1e-12], [0.0, 1.0]]), np.array([[1.0, np.nan], [2.0, 1.0]]),
            np.array([[np.inf, 1.0], [1.0, np.inf]]), np.arange(6.0).reshape(2, 3), np.array([[1.0, 2.0, 3.0]])]
    for M in mats:
        c.append(Case("symmetrize", [M]))
    # tolerances of the symmetry tests: the absolute part and numpy's relative 1e-5
    near = [np.array([[1.0, 2.0], [2.0 + 1e-11, 1.0]]), np.array([[1.0, 2.0], [2.0 + 1e-8, 1.0]]),
            np.array([[1.0, 2.0], [2.0 + 1e-4, 1.0]]), np.array([[1.0, 100000.0], [100000.5, 1.0]]),
            np.array([[1.0, 2.0], [2.0 + 3e-5, 1.0]])]
    # (a 1 x n matrix is not passed to is_symmetric: numpy broadcasts it against the n x 1 transpose and the docstring's
    # ValueError for a non-square matrix does not occur)
    for M in mats + near + [sym(3), sym(4), np.array([[1.0, 2.0], [2.0, 1.0]])]:
        if M.shape != (1, 3):
            c.append(Case("is_symmetric", [M]))
        c.append(Case("ensure_symmetric", [M], {"warn": False}))
    for M in near + [mats[0], sym(3)]:
        for tol in (0.0, 1e-6, 1e-3, 1.0):
            c.append(Case("is_symmetric", [M], {"tol": tol}))
            c.append(Case("ensure_symmetric", [M], {"tol": tol, "warn": False}))
    for tol in (-1.0, float("nan"), float("inf"), float("-inf")):
        c.append(Case("is_symmetric", [np.eye(2)], {"tol": tol}))
        c.append(Case("ensure_symmetric", [np.eye(2)], {"tol": tol, "warn": False}))
        c.append(Case("is_positive_definite", [np.eye(2)], {"tol": tol}))
    for M in (spd(2), spd(3), spd(4), np.diag([1.0, -1.0]), np.diag([1.0, 0.0]), np.diag([1e-12, 1.0]), np.diag([1e-13, 1.0]),
              np.array([[1.0, 2.0], [2.0, 1.0]]), np.eye(3), -np.eye(2), np.array([[2.0]]), np.array([[-2.0]]),
              np.array([[1.0, 5.0], [0.0, 1.0]]), np.arange(6.0).reshape(2, 3), np.array([[0.0]])):
        c.append(Case("is_positive_definite", [M]))
        c.append(Case("assert_positive_definite", [M], call=lambda M: (L.assert_positive_definite(M), 1.0)[1]))
        for tol in (0.0, 0.5, 2.0):
            c.append(Case("is_positive_definite", [M], {"tol": tol}))
    inv = [np.array([[2.0, 0.0], [0.0, 4.0]]), rng.normal(size=(2, 2)) + 3 * np.eye(2), rng.normal(size=(3, 3)) + 4 * np.eye(3),
           rng.normal(size=(4, 4)) + 5 * np.eye(4), np.array([[5.0]]), np.eye(3), spd(3), np.array([[0.0, 1.0], [1.0, 0.0]])]
    sing = [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[1.0, 2.0], [2.0, 4.0]]), np.zeros((2, 2)), np.ones((3, 3)),
            np.diag([2.0, 0.0, 3.0]), np.array([[0.0]]), np.array([[1.0, 1.0], [1.0, 1.0 + 1e-14]]),
            np.array([[3.0, 0.0, 0.0], [0.0, 1e-13, 0.0], [0.0, 0.0, 1.0]])]
    for M in inv + sing + [np.arange(6.0).reshape(2, 3), np.array([[1.0, 2.0, 3.0]])]:
        c.append(Case("safe_inverse", [M]))
    for M in sing[:5]:
        for rc in (1e-3, 0.5, 0.9):  # (rcond <= 0 would keep the rounding noise of the null singular values)
            c.append(Case("safe_inverse", [M], {"rcond": rc}))
    c.append(Case("safe_inverse", [inv[1]], {"rcond": -1.0}))  # unused for an invertible matrix
    for rc in (float("nan"), float("inf"), float("-inf")):
        c.append(Case("safe_inverse", [np.eye(2)], {"rcond": rc}))
    for P, T in ((spd(2), np.array([[0.0, -1.0], [1.0, 0.0]])), (spd(3), rng.normal(size=(3, 3))), (spd(3), rng.normal(size=(2, 3))),
                 (spd(2), rng.normal(size=(3, 2))), (spd(3), rng.normal(size=(1, 3))), (spd(2), rng.normal(size=(2, 2))),
                 (np.array([[4.0, 0.0], [0.0, 1.0]]), np.array([[0.0, -1.0], [1.0, 0.0]])), (np.array([[2.0]]), np.array([[3.0]])),
                 (spd(6), rng.normal(size=(6, 6))), (np.array([[1.0, 2.0], [0.0, 1.0]]), np.eye(2)),
                 (np.array([[1.0, np.nan], [0.0, 1.0]]), np.eye(2)), (spd(2), rng.normal(size=(1, 5))),
                 (np.arange(6.0).reshape(2, 3), np.eye(3)), (spd(3), np.ones((2, 2)))):
        c.append(Case("transform_covariance", [P, T]))
    return c


def _rand_R(mt: Any, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    return mt.rotations.from_rotation_vector(scale * rng.normal(size=3))


def cases_pose(mt: Any) -> list[Case]:
    rng = _rng(7)
    P = mt.pose
    c: list[Case] = []
    Rz = mt.rotations.Rz
    exact = [np.eye(3), np.diag([-1.0, -1.0, 1.0]), np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
             np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])]
    poses = [(rng.uniform(-50, 50, 3), _rand_R(mt, rng)) for _ in range(10)]
    poses += [(np.zeros(3), np.eye(3)), (np.array([1.0, 2.0, 3.0]), Rz(PI / 2)), (np.array([1.0, -2.0, 0.5]), Rz(PI)),
              (rng.uniform(-5, 5, 3), _rand_R(mt, rng, 1e-6)), (rng.uniform(-5, 5, 3), _rand_R(mt, rng, 0.04))]
    poses += [(rng.uniform(-5, 5, 3), R) for R in exact]
    for i, (p1, R1) in enumerate(poses):
        p2, R2 = poses[(i * 3 + 1) % len(poses)]
        c.append(Case("compose", [p1, R1, p2, R2]))
        c.append(Case("invert", [p1, R1]))
        c.append(Case("transform_point", [p2, p1, R1]))
        c.append(Case("adjoint", [p1, R1]))
        c.append(Case("log", [p1, R1], single=i % 5 != 4))
        c.append(Case("to_matrix", [p1, R1]))
        for t in (0.0, 1.0, 0.5, 0.3, -0.5, 1.5, 2.0):
            c.append(Case("interpolate", [p1, R1, p2, R2, t]))
    c.append(Case("interpolate", [np.zeros(3), np.eye(3), np.ones(3), np.eye(3), 0.7]))  # equal rotations
    c.append(Case("interpolate", [np.zeros(3), np.eye(3), np.ones(3), Rz(PI - 1e-3), 0.5]))
    c.append(Case("interpolate", [np.zeros(3), np.eye(3), np.ones(3), Rz(PI + 1e-3), 0.5]))  # the shorter arc
    c.append(Case("interpolate", [np.zeros(3), Rz(0.3), np.ones(3), Rz(0.3 + 2 * PI - 0.2), 0.5]))
    c.append(Case("interpolate", [np.zeros(3), np.eye(3), np.ones(3), np.eye(3), float("nan")]))
    # wrong sizes
    for bad in (np.ones(4), np.ones(2), np.ones(6)):
        c.append(Case("compose", [bad, np.eye(3), np.zeros(3), np.eye(3)]))
        c.append(Case("invert", [bad, np.eye(3)]))
        c.append(Case("transform_point", [np.zeros(3), bad, np.eye(3)]))
        c.append(Case("adjoint", [bad, np.eye(3)]))
        c.append(Case("log", [bad, np.eye(3)]))
        c.append(Case("to_matrix", [bad, np.eye(3)]))
    for badR in (np.ones((2, 3)), np.eye(4), np.ones((3, 2))):
        c.append(Case("compose", [np.zeros(3), badR, np.zeros(3), np.eye(3)]))
        c.append(Case("invert", [np.zeros(3), badR]))
        c.append(Case("transform_point", [np.zeros(3), np.zeros(3), badR]))
        c.append(Case("adjoint", [np.zeros(3), badR]))
        c.append(Case("log", [np.zeros(3), badR]))
        c.append(Case("to_matrix", [np.zeros(3), badR]))
        c.append(Case("interpolate", [np.zeros(3), badR, np.zeros(3), np.eye(3), 0.5]))
    c.append(Case("transform_point", [np.ones(2), np.zeros(3), np.eye(3)]))
    c.append(Case("interpolate", [np.ones(2), np.eye(3), np.zeros(3), np.eye(3), 0.5]))
    # exp: the angle of the rotation vector around the switch of the series (0.05) and up to and beyond pi
    for angle in (0.0, 1e-12, 1e-8, 1e-3, 0.0499, 0.05, 0.0501, 0.2, 1.0, 2.5, PI - 1e-6, PI, 3.5, 7.0):
        for _ in range(3):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            xi = np.concatenate([rng.uniform(-10, 10, 3), angle * axis])
            c.append(Case("exp", [xi], single=angle < PI - 1e-3))
    for xi in ([1.0, 0.0, 0.0, 0.0, 0.0, PI / 2], [0.0] * 6, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]):
        c.append(Case("exp", [np.array(xi)]))
    for bad in (np.ones(5), np.ones(7), np.ones(3)):
        c.append(Case("exp", [bad]))
    # log at and around the coefficient switch, at pi, and the round trip of exp
    for xi in [np.concatenate([rng.uniform(-10, 10, 3), a * (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))])
               for a in (1e-9, 1e-3, 0.0499, 0.0501, 0.5, 2.0, 3.0, PI - 1e-9) for _ in range(2)]:
        p, R = P.exp(xi)
        c.append(Case("log", [p, R], single=float(np.linalg.norm(xi[3:])) < 3.0))
    c.append(Case("log", [np.array([1.0, 2.0, 3.0]), Rz(PI)], single=False))
    c.append(Case("log", [np.array([1.0, 2.0, 3.0]), np.diag([1.0, -1.0, -1.0])], single=False))
    # from_matrix: exact matrices (also in binary32), generic matrices (not in binary32: a rounded rotation is
    # orthonormal only to about 1e-7, and C++ relaxes the tolerances of float), and the two tolerances
    for p1, R1 in poses:
        T = P.to_matrix(p1, R1)
        exact_T = bool(np.all(R1 == np.round(R1)))
        c.append(Case("from_matrix", [T], single=exact_T and bool(np.all(p1 == p1.astype(np.float32).astype(float)))))
    for last in ([0.0, 0.0, 0.0, 1.0], [1e-13, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0 + 1e-13], [1e-11, 0.0, 0.0, 1.0], [0.0, 0.0, 1e-3, 1.0],
                 [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, float("nan")], [0.0, 0.0, 0.0, float("inf")]):
        T = P.to_matrix(np.array([1.0, 2.0, 3.0]), np.eye(3))
        T[3] = last
        c.append(Case("from_matrix", [T], single=abs(last[0]) + abs(last[1]) + abs(last[2]) + abs(last[3] - 1.0) > 1e-6 or last == [0.0, 0.0, 0.0, 1.0]))
    for e in (1e-12, 1e-10, 5e-10, 2e-9, 1e-8, 1e-6, 1e-5):
        for k in range(2):
            R = _rand_R(mt, rng) + e * (np.eye(3) if k == 0 else np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
            c.append(Case("from_matrix", [np.block([[R, rng.uniform(-3, 3, (3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])],
                          single=False))
    for e in (1e-3, 1e-2, 0.5):
        R = np.eye(3) * (1.0 + e)
        c.append(Case("from_matrix", [np.block([[R, np.ones((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])]))
    c.append(Case("from_matrix", [np.block([[np.diag([1.0, 1.0, -1.0]), np.ones((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])]))  # reflection
    c.append(Case("from_matrix", [np.block([[np.diag([-1.0, -1.0, -1.0]), np.ones((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])]))
    c.append(Case("from_matrix", [np.block([[np.full((3, 3), np.nan), np.ones((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])]))
    for shape in ((3, 4), (3, 3), (5, 5), (4, 3)):
        c.append(Case("from_matrix", [np.ones(shape)]))
    return c


def cases_rigid_body(mt: Any) -> list[Case]:
    rng = _rng(8)
    c: list[Case] = []
    for _ in range(12):
        v, w, a, al, r = (rng.uniform(-10, 10, 3) for _ in range(5))
        nu, tau = rng.uniform(-10, 10, 6), rng.uniform(-10, 10, 6)
        c.append(Case("transfer_velocity", [v, w, r]))
        c.append(Case("transfer_acceleration", [a, w, al, r]))
        c.append(Case("transfer_twist", [nu, r]))
        c.append(Case("transfer_wrench", [tau, r]))
    z = np.zeros(3)
    c.append(Case("transfer_velocity", [z, np.array([0.0, 0.0, 2.0]), np.array([3.0, 0.0, 0.0])]))
    c.append(Case("transfer_acceleration", [z, np.array([0.0, 0.0, 2.0]), z, np.array([3.0, 0.0, 0.0])]))
    c.append(Case("transfer_twist", [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0]), np.array([3.0, 0.0, 0.0])]))
    c.append(Case("transfer_wrench", [np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]))
    c.append(Case("transfer_velocity", [z, z, np.array([1.0, 2.0, 3.0])]))  # no rotation
    c.append(Case("transfer_twist", [np.arange(6.0), z]))  # no offset
    c.append(Case("transfer_wrench", [np.arange(6.0), z]))
    c.append(Case("transfer_velocity", [np.array([1.0, np.nan, 0.0]), np.ones(3), np.ones(3)]))
    c.append(Case("transfer_velocity", [np.array([1e300, 0.0, 0.0]), np.array([0.0, 0.0, 1e300]), np.array([0.0, 1e300, 0.0])]))
    for n in (2, 4, 6):  # wrong sizes
        c.append(Case("transfer_velocity", [np.ones(n), z, z]))
        c.append(Case("transfer_velocity", [z, np.ones(n), z]))
        c.append(Case("transfer_velocity", [z, z, np.ones(n)]))
        c.append(Case("transfer_acceleration", [np.ones(n), z, z, z]))
        c.append(Case("transfer_acceleration", [z, np.ones(n), z, z]))
        c.append(Case("transfer_acceleration", [z, z, np.ones(n), z]))
        c.append(Case("transfer_acceleration", [z, z, z, np.ones(n)]))
        c.append(Case("transfer_twist", [np.ones(n + 1), z]))
        c.append(Case("transfer_twist", [np.ones(6), np.ones(n)]))
        c.append(Case("transfer_wrench", [np.ones(n + 1), z]))
        c.append(Case("transfer_wrench", [np.ones(6), np.ones(n)]))
    return c


def cases_attitude_determination(mt: Any) -> list[Case]:
    rng = _rng(9)
    ad = mt.attitude_determination
    c: list[Case] = []
    # quest: noise-free and noisy pairs of N = 2..7 vectors, rotations of every size except half a turn (whose sign is
    # free), and the errors
    for n in (2, 3, 3, 4, 5, 7, 3, 4, 2, 6):
        R = _rand_R(mt, rng, rng.uniform(0.1, 0.9))
        V = rng.normal(size=(3, n))
        W = R @ V
        c.append(Case("quest", [W, V]))
        c.append(Case("quest", [W + 0.02 * rng.normal(size=(3, n)), V]))
    c.append(Case("quest", [np.eye(3), np.eye(3)]))
    c.append(Case("quest", [np.diag([1.0, -1.0, -1.0]) @ np.eye(3)[:, :2], np.eye(3)[:, :2]], single=False))  # half a turn: q sign free
    for angle in (1e-9, 1e-4, 0.5, 2.0, 3.0, 3.1):
        axis = rng.normal(size=3)
        R = mt.rotations.from_rotation_vector(angle * axis / np.linalg.norm(axis))
        V = rng.normal(size=(3, 4))
        c.append(Case("quest", [R @ V, V], single=angle < 3.05))
    c.append(Case("quest", [np.ones((3, 1)), np.ones((3, 1))]))  # one pair
    c.append(Case("quest", [np.ones(3), np.ones(3)]))
    c.append(Case("quest", [np.ones((2, 4)), np.ones((2, 4))]))
    c.append(Case("quest", [np.ones((3, 4)), np.ones((3, 3))]))
    c.append(Case("quest", [np.zeros((3, 0)), np.zeros((3, 0))]))
    # pose_from_markers
    mb0 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    for k in range(10):
        R = mt.euler.R_bn(*rng.uniform(-1.2, 1.2, 3))
        mb = mb0 if k == 0 else rng.uniform(-2, 2, 9)
        r_cg, r_cam = rng.uniform(-10, 10, 3), rng.uniform(-3, 3, 3)
        y = np.concatenate([r_cg - r_cam + R @ mb[i:i + 3] for i in (0, 3, 6)])
        c.append(Case("pose_from_markers", [y, mb, r_cam]))
        c.append(Case("pose_from_markers", [y + 0.01 * rng.normal(size=9), mb, r_cam]))
    R = mt.euler.R_bn(0.3, 1.45, -0.4)  # a steep pitch: the Euler angles are ill-conditioned
    y = np.concatenate([np.array([1.0, 2.0, 3.0]) + R @ mb0[i:i + 3] for i in (0, 3, 6)])
    c.append(Case("pose_from_markers", [y, mb0, np.zeros(3)], single=False))
    for n in (8, 10):
        c.append(Case("pose_from_markers", [np.ones(n), mb0, np.zeros(3)]))
        c.append(Case("pose_from_markers", [y, np.ones(n), np.zeros(3)]))
    c.append(Case("pose_from_markers", [y, mb0, np.zeros(4)]))
    c.append(Case("pose_from_markers", [y.reshape(3, 3), mb0.reshape(3, 3), np.zeros(3)]))
    # roll_pitch_from_acc, with and without a bias
    specials = [[0.0, 0.0, -9.81], [0.0, 0.0, 9.81], [9.81, 0.0, 0.0], [0.0, 9.81, 0.0], [1.0, 1.0, -1.0], [0.0, 0.0, 0.0],
                [1e-12, -1e-12, -1e-12], [0.0, -0.0, -1.0], [-0.0, 0.0, -1.0], [np.nan, 0.0, -1.0], [np.inf, 0.0, -1.0]]
    # roll at -pi before the 1.1.1 fix (atan2(-fy, -fz) with fy >= 0 tiny and fz > 0): now pi; after the random rows
    fs = specials + [list(rng.uniform(-12, 12, 3)) for _ in range(12)]
    for f in fs:
        c.append(Case("roll_pitch_from_acc", [np.array(f)]))
        b = rng.uniform(-0.3, 0.3, 3)
        c.append(Case("roll_pitch_from_acc", [np.array(f), b], call=lambda f, b: ad.roll_pitch_from_acc(f, b_acc=b)))
    edge_rng = _rng(12)  # its own generator for the arguments (the f32 flags of later rows still move, see above)
    for f in ([3.0, 0.0, 9.81], [1.0, 1e-20, 9.81], [1.0, -1e-20, 9.81], [0.0, 0.0, np.inf]):
        c.append(Case("roll_pitch_from_acc", [np.array(f)]))
        b = edge_rng.uniform(-0.3, 0.3, 3)
        c.append(Case("roll_pitch_from_acc", [np.array(f), b], call=lambda f, b: ad.roll_pitch_from_acc(f, b_acc=b)))
    c.append(Case("roll_pitch_from_acc", [np.ones(4)]))
    c.append(Case("roll_pitch_from_acc", [np.ones(2)]))
    c.append(Case("roll_pitch_from_acc", [np.ones(3), np.ones(4)], call=lambda f, b: ad.roll_pitch_from_acc(f, b_acc=b)))
    # roll_pitch_yaw_static
    for k in range(14):
        phi, theta, psi = rng.uniform(-1.4, 1.4), rng.uniform(-1.4, 1.4), rng.uniform(-PI, PI)
        R = mt.euler.R_bn(phi, theta, psi)
        f = R.T @ np.array([0.0, 0.0, -9.81])
        m = R.T @ np.array([0.3, -0.1, 0.5]) + 0.01 * rng.normal(size=3)
        c.append(Case("roll_pitch_yaw_static", [f]))
        c.append(Case("roll_pitch_yaw_static", [f, m]))
        c.append(Case("roll_pitch_yaw_static", [f, m], {"declination": float(rng.uniform(-0.5, 0.5))}))
    for decl in (0.0, 1.0, -2.0, 3.0, -3.0, 4.0, 1e-9):
        c.append(Case("roll_pitch_yaw_static", [np.array([0.1, -0.2, -9.7]), np.array([0.3, 0.1, 0.4])], {"declination": decl}))
    c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, -9.81]), np.array([1.0, 0.0, 0.5])]))  # north
    c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, -9.81]), np.array([0.0, -1.0, 0.5])]))  # east: +90 deg
    c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, -9.81]), np.array([-1.0, 0.0, 0.5])]))  # south: pi
    c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, -9.81]), np.zeros(3)]))
    for decl in (float("nan"), float("inf"), float("-inf")):
        c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, -9.81]), np.array([1.0, 0.0, 0.5])], {"declination": decl}))
    c.append(Case("roll_pitch_yaw_static", [np.array([0.0, 0.0, 9.81]), np.array([1.0, 0.0, 0.5])]))  # roll pi, not -pi
    c.append(Case("roll_pitch_yaw_static", [np.ones(3), np.ones(4)]))
    c.append(Case("roll_pitch_yaw_static", [np.ones(3), np.ones(2)]))
    c.append(Case("roll_pitch_yaw_static", [np.ones(4), np.ones(3)]))
    # tilt_compensated_heading
    for k in range(20):
        m = rng.uniform(-1, 1, 3)
        phi, theta = rng.uniform(-1.5, 1.5, 2)
        c.append(Case("tilt_compensated_heading", [m, float(phi), float(theta)]))
        c.append(Case("tilt_compensated_heading", [m, float(phi), float(theta)], {"declination": float(rng.uniform(-1, 1))}))
    for m, ph, th in (([1.0, 0.0, 0.0], 0.0, 0.0), ([0.0, -1.0, 0.0], 0.0, 0.0), ([-1.0, 0.0, 0.0], 0.0, 0.0), ([0.0, 0.0, 0.0], 0.1, 0.2),
                      ([1.0, 0.0, 0.5], 0.1, -0.2), ([0.0, 0.0, 1.0], 0.0, 0.0), ([1.0, 0.0, 0.0], float("nan"), 0.0),
                      ([1.0, 0.0, 0.0], 0.0, 1.5707963267948966), ([1.0, 0.0, 0.0], 7.0, -9.0)):
        c.append(Case("tilt_compensated_heading", [np.array(m), ph, th]))
    for decl in (float("nan"), float("inf")):
        c.append(Case("tilt_compensated_heading", [np.ones(3), 0.0, 0.0], {"declination": decl}))
    c.append(Case("tilt_compensated_heading", [np.ones(4), 0.0, 0.0]))
    c.append(Case("tilt_compensated_heading", [np.ones(2), 0.0, 0.0]))
    # pitch_heading_from_baseline
    for k in range(25):
        theta, psi = rng.uniform(-1.3, 1.3), rng.uniform(-PI, PI)
        bb = rng.uniform(-3, 3, 3)
        bn = mt.rotations.Rz(psi) @ mt.rotations.Ry(theta) @ bb
        c.append(Case("pitch_heading_from_baseline", [bn, bb]))
        c.append(Case("pitch_heading_from_baseline", [bn + 0.05 * rng.normal(size=3), bb]))
        c.append(Case("pitch_heading_from_baseline", [rng.uniform(-3, 3, 3), bb]))  # no exact solution: limited ratio
    for bn, bb in (([0.0, 2.0, 0.0], [2.0, 0.0, 0.0]), ([2.0, 0.0, 0.0], [2.0, 0.0, 0.0]), ([0.0, 0.0, 2.0], [2.0, 0.0, 0.0]),
                   ([0.0, 0.0, 5.0], [2.0, 0.0, 0.0]), ([0.0, 0.0, -5.0], [2.0, 0.0, 0.0]), ([1.0, 1.0, 1.0], [0.0, 0.0, 1.0]),
                   ([1.0, 1.0, 1.0], [1.0, 0.0, 0.0]), ([-1.0, 0.5, 0.2], [-2.0, 1.0, 0.0]), ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]),
                   ([1.0, 2.0, 3.0], [0.0, 1.0, 0.0]), ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), ([1.0, 2.0, 3.0], [0.0, 3.0, 0.0]),
                   ([1.0, 2.0, 3.0], [1e-300, 1.0, 1e-300]), ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]), ([float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0])):
        # a vertical baseline against a body baseline in the x-z plane has the pitch +-90 degrees: the heading is then the
        # difference of two angles whose second argument is cos(theta) ~ 0, a rounding of the pitch decides its sign
        gimbal = bb[1] == 0.0 and abs(bn[2]) >= np.hypot(bb[0], bb[2])
        c.append(Case("pitch_heading_from_baseline", [np.array(bn), np.array(bb)], single=not gimbal))
    for k in range(15):  # the true length: the measured baseline is used for its direction only
        theta, psi = rng.uniform(-1.3, 1.3), rng.uniform(-PI, PI)
        bb = rng.uniform(-3, 3, 3)
        bn = mt.rotations.Rz(psi) @ mt.rotations.Ry(theta) @ bb
        c.append(Case("pitch_heading_from_baseline", [bn * rng.uniform(0.95, 1.05), bb], {"length": float(np.linalg.norm(bb))}))
        c.append(Case("pitch_heading_from_baseline", [rng.uniform(-3, 3, 3), bb], {"length": float(rng.uniform(0.5, 5.0))}))
    for bn, L in (([0.0, 0.0, 0.0], 1.0), ([1.0, 2.0, 3.0], 0.0), ([1.0, 2.0, 3.0], -2.0), ([1.0, 2.0, 3.0], float("inf")),
                  ([1.0, 2.0, 3.0], float("nan")), ([0.0, 0.0, 5.0], 1.0), ([0.0, 0.0, -5.0], 1.0)):
        c.append(Case("pitch_heading_from_baseline", [np.array(bn), np.array([2.0, 0.5, 0.0])], {"length": L}))
    c.append(Case("pitch_heading_from_baseline", [np.ones(3), np.array([0.0, 1.0, 0.0])], {"length": 1.0}))
    c.append(Case("pitch_heading_from_baseline", [np.ones(4), np.ones(3)]))
    c.append(Case("pitch_heading_from_baseline", [np.ones(3), np.ones(2)]))
    return c


def write_constants(out_dir: Path, version: str) -> None:
    """``constants.csv``: one row per constant of ``more_transformations.constants`` (``function`` is the name,
    ``result`` the value as ``repr``); the C++ test compares them bit for bit."""
    mt, _ = _import_installed()
    names = sorted(n for n in dir(mt.constants) if n.isupper())
    lines = [
        f"# Constants of more_transformations.constants, from the Python library more_transformations {version}.",
        "# Written by tools/generate_vectors.py; do not edit.",
        "function,options,f32,args,result,result_f32",
        *(f"{n},,0,,{float(getattr(mt.constants, n))!r}," for n in names),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "constants.csv").write_text("\n".join(lines) + "\n")
    print(f"constants: {len(names)} rows")


def _geodetic(rng: np.random.Generator, n: int, lat_max: float = 89.0, h_max: float = 1e4) -> list[tuple[float, float, float]]:
    return [(rng.uniform(-lat_max, lat_max), rng.uniform(-180, 180), rng.uniform(-h_max, h_max)) for _ in range(n)]


# The sites and the extremes the geodetic modules are exercised at.
SITES = [(63.4, 10.4, 20.0), (0.0, 0.0, 0.0), (90.0, 0.0, 0.0), (-90.0, 0.0, 0.0), (89.9999, 45.0, 10.0),
         (-33.9, 151.2, 5.0), (0.0, 179.9999, 0.0), (0.0, -179.9999, 0.0), (45.0, 180.0, 100.0), (-45.0, -180.0, 100.0),
         (70.65, 23.7, -3.0), (1.0, 1.0, -1e5), (30.0, 60.0, 1e6)]


def _ecef_pair_cases(rng: np.random.Generator, c: list[Case], radius: float, count: int, with_tol: bool) -> list[tuple]:
    """Reference/offset sets: ``count`` random references, each with an offset of up to ``radius`` metres."""
    sets = []
    for lat0, lon0, h0 in _geodetic(rng, count, 89.0, 5e3) + SITES[:8]:
        ned = np.append(rng.uniform(-radius, radius, 2), rng.uniform(-min(radius, 1e3), min(radius, 1e3)))
        sets.append((lat0, lon0, h0, ned))
    return sets


def cases_ecef(mt: Any) -> list[Case]:
    rng = _rng(10)
    e = mt.ecef
    c: list[Case] = []
    # llh_to_ecef / ecef_to_llh
    pts = SITES + _geodetic(rng, 30) + [(rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-9e4, 1e9)) for _ in range(8)]
    for lat, lon, h in pts:
        c.append(Case("llh_to_ecef", [lat, lon, h]))
        xyz = e.llh_to_ecef(lat, lon, h)
        c.append(Case("ecef_to_llh", [xyz[0], xyz[1], xyz[2]]))
    for lat, lon, h in _geodetic(rng, 10):
        c.append(Case("llh_to_ecef", [np.radians(lat), np.radians(lon), h], {"unit": "rad"}))
        xyz = e.llh_to_ecef(lat, lon, h)
        c.append(Case("ecef_to_llh", [xyz[0], xyz[1], xyz[2]], {"unit": "rad"}))
    b = 6356752.314245179
    a = 6378137.0
    for x, y, z in [(0.0, 0.0, 0.0), (0.0, 0.0, b), (0.0, 0.0, -b), (0.0, 0.0, b + 1e4), (-0.0, 0.0, -b - 5.0), (a, 0.0, 0.0),
                    (-a, 0.0, 0.0), (0.0, a, 0.0), (0.0, -a, 1e-3), (1.0, 1.0, 1.0), (1e3, -2e3, 3e3),
                    (0.0, 0.0, 1e10), (a + 1e9, 0.0, 0.0), (1e12, 1e12, 1e12), (0.0, 0.0, 1e-10), (1e-9, 0.0, 0.0),
                    (a - 1e5, 0.0, 0.0), (0.0, 0.0, b - 1e5), (0.0, 0.0, b - 1.0001e5), (a - 2e5, 0.0, 0.0),
                    (3e6, 3e6, 3e6), (3e6, -3e6, -3e6), (1e5, 1e5, 6.3e6), (np.nan, 0.0, 0.0), (0.0, np.nan, 1.0),
                    (np.inf, 0.0, 0.0), (1.0, 2.0, -np.inf)]:
        c.append(Case("ecef_to_llh", [x, y, z]))
    for lat in (-90.0, -60.0, 0.0, 45.0, 90.0):  # the height domain boundary at several latitudes
        for h in (-1e5, -1e5 - 5e-4, -1e5 - 2e-3, -1.0001e5, -1.5e5):
            xyz = e.llh_to_ecef(lat, 20.0, h)
            c.append(Case("ecef_to_llh", [xyz[0], xyz[1], xyz[2]]))
    xyz = e.llh_to_ecef(63.4, 10.4, 20.0)
    for tol in (1e-3, 1e-6, 1e-9, 1e-14, 1e-15, 5.0, 0.0, -1e-12, -0.0, np.nan, np.inf, -np.inf):
        # a tolerance below the binary32 resolution of a latitude cannot be met in single precision
        c.append(Case("ecef_to_llh", [xyz[0], xyz[1], xyz[2]], {"tol": tol}, single=not 0.0 <= tol < 1e-6))
    # rotations
    for lat, lon, _ in SITES + _geodetic(rng, 12):
        c.append(Case("R_ecef_ned", [lat, lon]))
        c.append(Case("R_ned_ecef", [lat, lon]))
    for lat, lon, _ in _geodetic(rng, 4):
        c.append(Case("R_ecef_ned", [np.radians(lat), np.radians(lon)], {"unit": "rad"}))
        c.append(Case("R_ned_ecef", [np.radians(lat), np.radians(lon)], {"unit": "rad"}))
    c.append(Case("R_ecef_ned", [np.nan, 0.0]))
    # local conversions: short, medium and long range, near the poles and the date line
    for radius, count in ((100.0, 10), (5e3, 8), (2e5, 6), (4e5, 4)):
        for lat0, lon0, h0, ned in _ecef_pair_cases(rng, c, radius, count, False):
            ref = [lat0, lon0, h0]
            xyz = e.ned_to_ecef(*ned, *ref)
            c.append(Case("ned_to_ecef", [*ned, *ref]))
            c.append(Case("ecef_to_ned", [*xyz, *ref]))
            llh = e.ned_to_llh(*ned, *ref)
            c.append(Case("ned_to_llh", [*ned, *ref]))
            c.append(Case("llh_to_ned", [*llh, *ref]))
            enu = [ned[1], ned[0], -ned[2]]
            c.append(Case("enu_to_llh", [*enu, *ref]))
            c.append(Case("llh_to_enu", [*llh, *ref]))
    for lat0, lon0, h0 in _geodetic(rng, 4):
        ref = [np.radians(lat0), np.radians(lon0), h0]
        ned = rng.uniform(-3e3, 3e3, 3)
        c.append(Case("ned_to_llh", [*ned, *ref], {"unit": "rad"}))
        c.append(Case("enu_to_llh", [*ned, *ref], {"unit": "rad"}))
        llh = e.ned_to_llh(*ned, *ref, unit="rad")
        c.append(Case("llh_to_ned", [*llh, *ref], {"unit": "rad"}))
        c.append(Case("llh_to_enu", [*llh, *ref], {"unit": "rad"}))
        xyz = e.llh_to_ecef(*llh, unit="rad")
        c.append(Case("ecef_to_ned", [*xyz, *ref], {"unit": "rad"}))
        c.append(Case("ned_to_ecef", [*ned, *ref], {"unit": "rad"}))
    for ref in ([0.0, 179.9999, 0.0], [0.0, -179.9999, 0.0], [90.0, 0.0, 0.0], [-90.0, 30.0, 0.0]):
        for ned in ([100.0, 200.0, 5.0], [-1e3, 1e3, -50.0], [0.0, 0.0, 0.0]):
            c.append(Case("ned_to_llh", [*ned, *ref]))
            c.append(Case("ned_to_ecef", [*ned, *ref]))
    c.append(Case("ned_to_llh", [1.0, 2.0, 3.0, 63.4, 10.4, 20.0], {"tol": -1.0}))
    c.append(Case("enu_to_llh", [1.0, 2.0, 3.0, 63.4, 10.4, 20.0], {"tol": np.nan}))
    c.append(Case("ned_to_llh", [0.0, 0.0, 1e9, 63.4, 10.4, 20.0]))  # below the height domain
    c.append(Case("enu_to_llh", [0.0, 0.0, -1e9, 63.4, 10.4, 20.0]))  # far above
    c.append(Case("llh_to_ned", [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # bearing and range (distinct points, away from a due-south/west-noise ambiguity)
    for radius in (1e2, 1e4, 1e6):
        for lat0, lon0, _ in _geodetic(rng, 6, 80.0):
            ned = rng.uniform(-radius, radius, 2)
            lat, lon, _h = e.ned_to_llh(ned[0], ned[1], 0.0, lat0, lon0, 0.0)
            for wrap in ("signed", "positive"):
                c.append(Case("bearing_and_range", [lat, lon, lat0, lon0], {"wrap": wrap}))
                c.append(Case("bearing_and_range", [np.radians(lat), np.radians(lon), np.radians(lat0), np.radians(lon0)],
                              {"unit": "rad", "wrap": wrap}))
    # about north, east, west and south, a little off the axes: on them the bearing is rounding noise
    c.append(Case("bearing_and_range", [63.5, 10.401, 63.4, 10.4]))
    c.append(Case("bearing_and_range", [63.401, 10.5, 63.4, 10.4]))
    c.append(Case("bearing_and_range", [63.401, 10.3, 63.4, 10.4]))
    c.append(Case("bearing_and_range", [63.3, 10.401, 63.4, 10.4], {"wrap": "positive"}))
    c.append(Case("bearing_and_range", [63.399, 10.3, 63.4, 10.4], {"wrap": "positive"}))
    c.append(Case("bearing_and_range", [10.0, 179.9, 10.0, -179.9]))  # across the date line, the short way
    c.append(Case("bearing_and_range", [0.0, 100.0, 0.0, -20.0]))  # 120 degrees of longitude
    # geocentric latitude, gravity, earth rate, radii
    lats = [-90.0, -89.999, -60.0, -45.0, 0.0, 1e-9, 30.0, 45.0, 63.4, 89.999, 90.0, np.nan] + list(rng.uniform(-90, 90, 10))
    for lat in lats:
        c.append(Case("geocentric_latitude", [lat]))
        for h in (0.0, 1e3, -50.0, 1e6):
            c.append(Case("geocentric_latitude", [lat, h]))
        c.append(Case("gravity", [lat]))
        c.append(Case("earth_rate_ned", [lat]))
        c.append(Case("radii_of_curvature", [lat]))
        c.append(Case("geocentric_latitude", [np.radians(lat), 100.0], {"unit": "rad"}))
        c.append(Case("gravity", [np.radians(lat)], {"unit": "rad"}))
        c.append(Case("earth_rate_ned", [np.radians(lat)], {"unit": "rad"}))
        c.append(Case("radii_of_curvature", [np.radians(lat)], {"unit": "rad"}))
    return c


_ECEF_KINDS = {
    "llh_to_ecef": "mmm", "ecef_to_llh": "aam", "ecef_to_ned": "mmm", "ned_to_ecef": "mmm", "llh_to_ned": "mmm",
    "ned_to_llh": "aam", "llh_to_enu": "mmm", "enu_to_llh": "aam", "bearing_and_range": "bm", "radii_of_curvature": "mm",
}

def cases_flat_earth(mt: Any) -> list[Case]:
    rng = _rng(11)
    c: list[Case] = []
    refs = SITES[:10] + _geodetic(rng, 10, 85.0, 3e3)
    for lat0, lon0, h0 in refs:
        ref = [lat0, lon0, h0]
        for radius in (50.0, 5e3, 2e5):
            ned = np.append(rng.uniform(-radius, radius, 2), rng.uniform(-100.0, 100.0))
            if abs(lat0) > 89.0:  # east/(cos lat) is meaningless on the pole
                ned[1] = 0.0
            llh = mt.flat_earth.ned_to_llh(*ned, *ref)
            c.append(Case("ned_to_llh", [*ned, *ref]))
            c.append(Case("llh_to_ned", [*llh, *ref]))
            c.append(Case("enu_to_llh", [ned[1], ned[0], -ned[2], *ref]))
            c.append(Case("llh_to_enu", [*llh, *ref]))
    for lat0, lon0, h0 in _geodetic(rng, 5, 80.0, 3e3):
        ref = [np.radians(lat0), np.radians(lon0), h0]
        ned = rng.uniform(-2e3, 2e3, 3)
        llh = mt.flat_earth.ned_to_llh(*ned, *ref, unit="rad")
        c.append(Case("ned_to_llh", [*ned, *ref], {"unit": "rad"}))
        c.append(Case("llh_to_ned", [*llh, *ref], {"unit": "rad"}))
        c.append(Case("enu_to_llh", [*ned, *ref], {"unit": "rad"}))
        c.append(Case("llh_to_enu", [*llh, *ref], {"unit": "rad"}))
    # across the date line: the short way, and the result longitude in (-180, 180]
    c.append(Case("llh_to_ned", [0.0, -179.999, 0.0, 0.0, 179.999, 0.0]))
    c.append(Case("llh_to_ned", [0.0, 179.999, 0.0, 0.0, -179.999, 0.0]))
    c.append(Case("llh_to_enu", [10.0, -179.99, 5.0, 10.0, 179.99, 0.0]))
    c.append(Case("ned_to_llh", [0.0, 2000.0, 0.0, 0.0, 179.999, 0.0]))
    c.append(Case("ned_to_llh", [0.0, -2000.0, 0.0, 0.0, -179.999, 0.0]))
    c.append(Case("enu_to_llh", [2000.0, 0.0, 0.0, 20.0, 179.999, 0.0]))
    c.append(Case("llh_to_ned", [0.0, 180.0, 0.0, 0.0, -180.0, 0.0]))  # the same meridian
    c.append(Case("llh_to_ned", [89.99, 30.0, 0.0, 90.0, 0.0, 0.0]))  # at the pole
    c.append(Case("llh_to_ned", [63.4, 10.4, 20.0, 63.4, 10.4, 20.0]))  # no offset
    c.append(Case("ned_to_llh", [0.0, 0.0, 0.0, 63.4, 10.4, 20.0]))
    c.append(Case("llh_to_ned", [np.nan, 10.0, 0.0, 63.0, 10.0, 0.0]))
    c.append(Case("ned_to_llh", [np.inf, 0.0, 0.0, 63.0, 10.0, 0.0]))
    return c


_FLAT_KINDS = {"llh_to_ned": "mmm", "ned_to_llh": "aam", "llh_to_enu": "mmm", "enu_to_llh": "aam"}

def cases_utm(mt: Any) -> list[Case]:
    rng = _rng(12)
    u = mt.utm
    c: list[Case] = []
    pts = [(63.4, 10.4), (60.0, 9.0), (0.0, 0.0), (0.0, 3.0), (-0.0, 6.0), (45.0, -75.0), (-33.9, 151.2), (-80.0, 20.0),
           (84.0, 20.0), (80.0, -179.999), (10.0, 179.999), (10.0, 180.0), (10.0, -180.0), (70.65, 23.7), (62.0, 3.0),
           (1e-9, 5.999999), (1e-9, 6.0), (-1e-9, -6.0), (45.0, 540.0), (45.0, -1e5), (60.0, 1e9), (71.0, 25.0)]
    pts += [(rng.uniform(-80, 84), rng.uniform(-180, 180)) for _ in range(40)]
    for lat, lon in pts:
        # 5.999999 is 1e-6 degree from a zone boundary, below the binary32 resolution of lon + 180 (1.5e-5): there
        # single precision may fall into the next zone, as the double formula at rounded inputs does not
        single = lon != 5.999999
        c.append(Case("from_llh", [lat, lon], single=single))
        n, e, z, north = u.from_llh(lat, lon)
        c.append(Case("to_llh", [n, e, z, north], fixed=(2, 3)))
        c.append(Case("from_llh", [np.radians(lat), np.radians(lon)], {"unit": "rad"}, single=single))
        c.append(Case("to_llh", [n, e, z, north], {"unit": "rad"}, fixed=(2, 3)))
    for z in (1, 32, 33, 60):  # a forced zone: at the edges of its own and of the next ones, across the date line
        for lat, lon in [(63.0, 6.0), (63.0, 24.0), (63.0, 15.0), (10.0, 179.9), (10.0, -179.9), (-45.0, 3.0), (84.0, 12.0)]:
            c.append(Case("from_llh", [lat, lon], {"zone": z}))
            n, e, _, north = u.from_llh(lat, lon, zone=z)
            if abs(((lon - ((z - 1) * 6 - 177) + 180) % 360) - 180) <= 9.0:  # the series inverts only near its meridian
                c.append(Case("to_llh", [n, e, z, north], fixed=(2, 3)))
    for lat in (-80.0001, 84.0001, -90.0, 90.0, np.nan, np.inf, -np.inf, 1e9):
        c.append(Case("from_llh", [lat, 10.0]))
        c.append(Case("from_llh", [lat, 10.0], {"zone": 33}))
    for zone in (0, 61, -1, 100):
        c.append(Case("from_llh", [60.0, 10.0], {"zone": zone}))
        c.append(Case("from_llh", [60.0, 10.0], {"zone": zone, "unit": "deg"}))
        c.append(Case("to_llh", [6.6e6, 5e5, float(zone), 1.0], fixed=(2, 3)))
    for zone in (0.0, 61.0, -3.0, 0.5):
        c.append(Case("to_llh", [6.6e6, 5e5, zone, 0.0], fixed=(2, 3)))
    c.append(Case("from_llh", [60.0, np.nan]))  # no zone for a nan longitude
    c.append(Case("from_llh", [60.0, np.inf]))
    c.append(Case("from_llh", [60.0, np.nan], {"zone": 33}))
    c.append(Case("from_llh", [np.radians(63.4), np.radians(10.4)], {"unit": "rad", "zone": 33}))
    for _ in range(12):  # within 350 km of the central meridian and with a footpoint latitude below 80 degrees
        e = rng.uniform(1.5e5, 8.5e5)
        for z, north, n in ((int(rng.integers(1, 61)), 1.0, rng.uniform(0.0, 8.9e6)),
                            (int(rng.integers(1, 61)), 0.0, rng.uniform(1.2e6, 1e7))):
            c.append(Case("to_llh", [n, e, float(z), north], fixed=(2, 3)))
    c.append(Case("to_llh", [np.nan, 5e5, 32.0, 1.0], fixed=(2, 3)))
    c.append(Case("to_llh", [7e6, np.inf, 32.0, 1.0], fixed=(2, 3)))
    for _ in range(12):
        z, north = float(rng.integers(1, 61)), float(rng.integers(0, 2))
        n, e = rng.uniform(0, 1e7), rng.uniform(3e5, 7e5)
        n2, e2 = n + rng.uniform(-1e4, 1e4), e + rng.uniform(-1e4, 1e4)
        c.append(Case("distance", [n, e, z, north, n2, e2, z, north], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [100.0, 500000.0, 32.0, 1.0, 0.0, 500300.0, 32.0, 1.0], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [0.0, 0.0, 32.0, 1.0, 0.0, 0.0, 32.0, 1.0], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [1e300, 0.0, 32.0, 1.0, -1e300, 0.0, 32.0, 1.0], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [1.0, 2.0, 32.0, 1.0, 1.0, 2.0, 33.0, 1.0], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [1.0, 2.0, 32.0, 1.0, 1.0, 2.0, 32.0, 0.0], fixed=(2, 3, 6, 7)))
    c.append(Case("distance", [1.0, 2.0, 0.0, 1.0, 1.0, 5.0, 0.0, 1.0]))  # the zone is not range-checked here
    c.append(Case("distance", [np.nan, 2.0, 32.0, 1.0, 1.0, 2.0, 32.0, 1.0], fixed=(2, 3, 6, 7)))
    return c


_UTM_KINDS = {"from_llh": "mm", "to_llh": "aa", "distance": "m"}

def cases_geodesic(mt: Any) -> list[Case]:
    rng = _rng(13)
    c: list[Case] = []
    W = {"model": "wgs84"}
    mm = 9.0e-9  # one millimetre of latitude, degrees
    # the hard cases of the inverse problem, on both models: coincident, 1 mm apart, the equator, the meridians, the
    # poles, nearly antipodal pairs and longitude wrap
    pairs = [
        (10.0, 20.0, 10.0, 20.0), (-10.0, 20.0, -10.0, 20.0), (90.0, 5.0, 90.0, -70.0), (-90.0, 0.0, -90.0, 45.0),
        (10.0, 180.0, 10.0, -180.0), (10.0, 0.0, 10.0, 360.0), (0.0, 179.5, 0.0, -180.5),
        (63.0 + mm, 10.0, 63.0, 10.0), (63.0, 10.0 + mm, 63.0, 10.0), (63.0 - mm, 10.0 + mm, 63.0, 10.0),
        (0.0, mm, 0.0, 0.0), (90.0 - mm, 0.0, 90.0, 0.0), (-90.0 + mm, 30.0, -90.0, -20.0), (63.0, 10.0 + 1e-4, 63.0, 10.0),
        (0.0, 10.0, 0.0, 0.0), (0.0, 100.0, 0.0, -20.0), (0.0, 179.0, 0.0, 0.0), (0.0, -179.0, 0.0, 0.0),
        (0.0, 179.5, 0.0, 0.0), (0.0, 179.7, 0.0, 0.0), (0.0, 179.9, 0.0, 0.0), (0.0, 180.0, 0.0, 0.0),
        (0.5, 179.5, 0.0, 0.0), (0.5, 179.7, 0.0, 0.0), (0.1, 179.9, 0.0, 0.0), (0.0, 0.0, 0.5, 179.5),
        (-0.5, 179.5, 0.0, 0.0), (0.5, -179.5, 0.0, 0.0), (1.0, 179.0, 0.0, 0.0), (30.0, 179.9, -30.0, 0.0),
        (-30.0, 0.0, 30.0, 180.0), (-30.0, 0.0, 29.9, 179.9), (60.0, 150.0, -60.0, -30.0), (60.0, 150.2, -60.0, -30.0),
        (89.9, 0.0, -89.9, 180.0), (89.9, 0.0, -89.9, 179.0), (0.0, 20.0, 10.0, 20.0), (45.0, 20.0, -45.0, 20.0),
        (80.0, 20.0, 80.0, -160.0), (89.0, 20.0, 89.0, -160.0), (10.0, 30.0, 80.0, 30.0), (-10.0, 30.0, -80.0, 30.0),
        (90.0, 0.0, -90.0, 0.0), (-90.0, 0.0, 90.0, 123.0), (90.0, 0.0, 0.0, 0.0), (-90.0, 0.0, 0.0, 50.0),
        (90.0, 40.0, 63.4, 10.4), (63.4, 10.4, 90.0, 40.0), (0.0, 0.0, 90.0, 0.0), (0.0, 0.0, -90.0, 17.0),
        (63.4, 10.4, 63.5, 10.9), (63.43, 10.4, 63.431, 10.402), (51.5, -0.12, 40.7, -74.0), (-33.9, 151.2, 35.7, 139.7),
        (-37.0 - 57.0 / 60 - 3.7203 / 3600, 144.0 + 25.0 / 60 + 29.5244 / 3600,
         -37.0 - 39.0 / 60 - 10.1561 / 3600, 143.0 + 55.0 / 60 + 35.3839 / 3600),
        (1e-9, 0.0, 0.0, 0.0), (0.0, 1e-9, 0.0, 0.0), (45.0, 90.0, 45.0, -90.0), (0.0, 90.0, 0.0, -90.0),
        (-0.0, 179.5, 0.0, 0.0), (10.0, -0.0, 10.0, 0.0),
    ]
    for lat, lon, lat0, lon0 in pairs:
        for model in ("sphere", "wgs84"):
            c.append(Case("bearing_and_range", [lat, lon, lat0, lon0], {"model": model}))
        c.append(Case("bearing_and_range", [lat, lon, lat0, lon0], {"model": "wgs84", "wrap": "positive"}))
    for lat, lon, lat0, lon0 in pairs[:30]:
        c.append(Case("bearing_and_range", [np.radians(lat), np.radians(lon), np.radians(lat0), np.radians(lon0)],
                      {"model": "wgs84", "unit": "rad"}))
        c.append(Case("bearing_and_range", [np.radians(lat), np.radians(lon), np.radians(lat0), np.radians(lon0)],
                      {"unit": "rad", "wrap": "positive"}))
    # random pairs: anywhere, short (metres), medium (kilometres), nearly antipodal
    for _ in range(40):
        la0, lo0 = rng.uniform(-90, 90), rng.uniform(-180, 180)
        la, lo = rng.uniform(-90, 90), rng.uniform(-180, 180)
        c.append(Case("bearing_and_range", [la, lo, la0, lo0], W))
        c.append(Case("bearing_and_range", [la, lo, la0, lo0]))
    for _ in range(25):
        la0, lo0 = rng.uniform(-85, 85), rng.uniform(-180, 180)
        for scale in (1e-5, 1e-3, 1e-1):
            c.append(Case("bearing_and_range", [la0 + rng.uniform(-scale, scale), lo0 + rng.uniform(-scale, scale), la0, lo0], W))
    for _ in range(30):
        la0, lo0 = rng.uniform(-80, 80), rng.uniform(-180, 180)
        c.append(Case("bearing_and_range", [-la0 + rng.uniform(-0.6, 0.6), lo0 + 180.0 + rng.uniform(-0.6, 0.6), la0, lo0], W))
        c.append(Case("bearing_and_range", [-la0 + rng.uniform(-0.02, 0.02), lo0 + 180.0 + rng.uniform(-0.02, 0.02), la0, lo0], W))
    for _ in range(10):
        c.append(Case("bearing_and_range", [rng.uniform(-0.6, 0.6), 180.0 + rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.0], W))
    # options: radius, errors
    c.append(Case("bearing_and_range", [10.0, 20.0, 0.0, 0.0], {"radius": 6378137.0}))
    c.append(Case("bearing_and_range", [10.0, 20.0, 0.0, 0.0], {"radius": 1.0, "wrap": "positive"}))
    for r in (0.0, -1.0, float("nan"), float("inf")):
        c.append(Case("bearing_and_range", [10.0, 20.0, 0.0, 0.0], {"radius": r}))
        c.append(Case("bearing_and_range", [10.0, 20.0, 0.0, 0.0], {"radius": r, "model": "wgs84"}))  # radius is unused
        c.append(Case("destination", [10.0, 20.0, 30.0, 1e5], {"radius": r}))
        c.append(Case("destination", [10.0, 20.0, 30.0, 1e5], {"radius": r, "model": "wgs84"}))
    for bad in (float("nan"), float("inf"), float("-inf")):
        c.append(Case("bearing_and_range", [bad, 20.0, 0.0, 0.0], W))
        c.append(Case("bearing_and_range", [10.0, bad, 0.0, 0.0], W))
        c.append(Case("bearing_and_range", [10.0, 20.0, bad, 0.0], W))
        c.append(Case("bearing_and_range", [10.0, 20.0, 0.0, bad], W))
        c.append(Case("bearing_and_range", [bad, 20.0, 0.0, 0.0]))
        c.append(Case("destination", [10.0, 20.0, bad, 1e5], W))
        c.append(Case("destination", [bad, 20.0, 30.0, 1e5], W))
        c.append(Case("destination", [10.0, 20.0, 30.0, bad], W))
        c.append(Case("destination", [10.0, 20.0, 30.0, bad]))
    c.append(Case("bearing_and_range", [95.0, 20.0, 0.0, 0.0], W))  # outside the latitude range: nan
    c.append(Case("destination", [95.0, 20.0, 30.0, 1e5], W))
    # the direct problem: bearings, distances up to a whole meridian and several turns, poles, the equator
    for lat0, lon0 in ((0.0, 0.0), (63.4, 10.4), (-45.0, 170.0), (89.99, 0.0), (90.0, 0.0), (-90.0, 100.0), (0.0, 179.9), (10.0, -180.0)):
        for brg in (0.0, 90.0, 180.0, 270.0, 360.0, -90.0, 45.0, 135.0, 1e6, -1e-9, 359.999999999):
            for dist in (0.0, 1e-3, 1.0, 1e3, 1e5, 1e7, 20003931.458623, 20037508.0, 40007863.0, 4e7 + 1e5, 1e9, -1e5):
                c.append(Case("destination", [lat0, lon0, brg, dist], W))
        c.append(Case("destination", [lat0, lon0, 33.0, 1e5]))
        c.append(Case("destination", [lat0, lon0, 33.0, 1e7, ], {"radius": 6378137.0}))
    for _ in range(80):
        c.append(Case("destination", [rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-360, 360),
                                      rng.choice([1.0, 1e3, 1e5, 1e6, 1e7, 2e7]) * rng.uniform(0, 1)], W))
    for _ in range(20):
        c.append(Case("destination", [rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-360, 360),
                                      rng.uniform(0, 2e7)]))
    for _ in range(20):
        la0, lo0, brg, d = rng.uniform(-80, 80), rng.uniform(-180, 180), rng.uniform(-PI, PI), rng.uniform(0, 1e7)
        c.append(Case("destination", [np.radians(la0), np.radians(lo0), brg, d], {"model": "wgs84", "unit": "rad"}))
        c.append(Case("destination", [np.radians(la0), np.radians(lo0), brg, d], {"unit": "rad"}))
    # round trips: the destination of a bearing and range is the point
    for _ in range(25):
        la0, lo0 = rng.uniform(-85, 85), rng.uniform(-180, 180)
        la, lo = rng.uniform(-85, 85), rng.uniform(-180, 180)
        b, d = mt.geodesic.bearing_and_range(la, lo, la0, lo0, model="wgs84", wrap="positive")
        c.append(Case("destination", [la0, lo0, b, d], W))
    # degrees, minutes, seconds
    for d, m, sec in ((63, 25, 48), (-12, 30, 0), (-0.0, 30, 0), (0.0, 30, 0), (10.0, 0.0, 0.0), (-63.0, 59.0, 59.999), (0.0, 0.0, 0.0),
                      (-0.0, 0.0, 0.0), (1e9, 59, 59), (5.0, 120.0, 7200.0), (180.0, 0.0, 0.0), (-0.0, 0.0, 30.0)):
        c.append(Case("dms_to_decimal", [d, m, sec]))
    c.append(Case("dms_to_decimal", [63.0, 25.0], call=lambda d, m: mt.geodesic.dms_to_decimal(d, m)))
    c.append(Case("dms_to_decimal", [-0.0, 30.0], call=lambda d, m: mt.geodesic.dms_to_decimal(d, m)))
    values = [-63.5, 63.5, -0.5, 0.5, 0.0, -0.0, 12.0, -12.0, 63.43, 59.99999999, -59.99999999, 1e-12, -1e-12, 179.99999999,
              1e9 + 0.5, 0.9999999999, 12.5125, -12.5125, 3.0]
    for v in values + list(rng.uniform(-360, 360, 8)):
        c.append(Case("decimal_to_dms", [v]))
        c.append(Case("decimal_to_dm", [v]))
    for v in (float("nan"), float("inf"), float("-inf")):
        c.append(Case("decimal_to_dms", [v]))
        c.append(Case("decimal_to_dm", [v]))
    # The haversine form 2 atan2(sqrt(a), sqrt(1 - a)) is ill-conditioned in binary32 as the pair nears the antipode:
    # 1 - a has the absolute error eps and sqrt(1 - a) = (pi - c) / 2, so c is wrong by about eps / (pi - c) radians.
    # Python's binary64 form is as well conditioned as the function, so the sensitivity test does not see it: a sphere
    # pair within 0.05 rad of the antipode (about 320 km) is a double-only row.
    for case in c:
        if case.function == "bearing_and_range" and case.options.get("model", "sphere") == "sphere":
            r = case.options.get("radius", mt.constants.EARTH_RADIUS_M)
            try:
                d = mt.geodesic.bearing_and_range(*case.args, **case.options)[1]
            except ValueError:
                continue
            if np.isfinite(r) and r > 0 and np.pi - d / r < 0.05:
                case.single = False
    return c


_GEODESIC_KINDS = {"bearing_and_range": "bm", "destination": "aa"}


# ----------------------------------------------------------------------------------------------------------------
# magnetic and geoid
# ----------------------------------------------------------------------------------------------------------------
MAG_SITES = [(63.4, 10.4, 20.0), (0.0, 0.0, 0.0), (90.0, 0.0, 0.0), (-90.0, 0.0, 0.0), (90.0, 120.0, 0.0),
             (89.9999, 45.0, 10.0), (-89.9999, -45.0, 10.0), (0.0, 180.0, 0.0), (0.0, -180.0, 0.0), (45.0, 179.9999, 100.0),
             (45.0, -179.9999, 1000.0), (63.43, 10.4, 0.0), (78.2, 15.6, 0.0), (-33.9, 18.4, 0.0), (-33.9, 151.2, 5.0),
             (1.0, 1.0, -1000.0), (30.0, 60.0, 4e5), (85.5, 140.0, 0.0), (-65.0, 138.0, 0.0), (70.65, 23.7, -3.0),
             (45.0, 540.0, 0.0), (45.0, -540.0, 0.0), (10.0, 400.0, 0.0)]
STANDARD_DATES = [2010.0, 2012.5, 2014.9999, 2015.0, 2017.3, 2019.99, 2020.0, 2022.5, 2024.9999, 2025.0, 2026.5, 2029.99, 2030.0]
BAD_DATES = [2009.9999, 2030.0000001, 2030.5, 2100.0, 1900.0, 0.0, -1.0, float("nan"), float("inf"), float("-inf")]
HR_DATES = [2025.0, 2025.0001, 2026.5, 2027.5, 2029.9999, 2030.0]
HR_BAD_DATES = [2024.9999, 2024.99999999, 2030.00001, 2010.0, 2020.0, 2100.0, float("nan"), float("inf")]


def cases_magnetic(mt: Any) -> list[Case]:
    import datetime

    rng = _rng(14)
    c: list[Case] = []
    for fn in ("declination", "field_ned"):
        for date in STANDARD_DATES:  # every epoch and its edges, at the sites
            for lat, lon, h in MAG_SITES[:: 1 if date in (2010.0, 2015.0, 2020.0, 2025.0, 2026.5) else 5]:
                c.append(Case(fn, [lat, lon, h], {"date": date}))
        for date in HR_DATES:
            for lat, lon, h in MAG_SITES[:: 1 if date in (2025.0, 2027.5) else 4]:
                c.append(Case(fn, [lat, lon, h], {"date": date, "high_resolution": True}))
        for date in (2010.0, 2016.2, 2021.7, 2026.1):  # random positions per model
            for lat, lon, h in _geodetic(rng, 12, 89.9, 2e4):
                c.append(Case(fn, [lat, lon, h], {"date": date}))
        for date in (2025.0, 2026.4, 2029.2):
            for lat, lon, h in _geodetic(rng, 12, 89.9, 2e4):
                c.append(Case(fn, [lat, lon, h], {"date": date, "high_resolution": True}))
        for date in (2013.0, 2026.5):  # radians
            for lat, lon, h in MAG_SITES[:8] + _geodetic(rng, 4, 89.0, 1e3):
                c.append(Case(fn, [np.radians(lat), np.radians(lon), h], {"date": date, "unit": "rad"}))
        for lat, lon, h in MAG_SITES[:6]:
            c.append(Case(fn, [np.radians(lat), np.radians(lon), h], {"date": 2026.5, "unit": "rad", "high_resolution": True}))
        # the validity edges and the errors; the position does not matter
        for date in BAD_DATES:
            c.append(Case(fn, [63.43, 10.4, 0.0], {"date": date}))
        for date in HR_BAD_DATES:
            c.append(Case(fn, [63.43, 10.4, 0.0], {"date": date, "high_resolution": True}))
        c.append(Case(fn, [63.43, 10.4, 0.0], {"date": 2024.9999, "high_resolution": False}))  # WMM2020 still serves it
        # no check of the position: NaN and infinity propagate; a latitude beyond the pole is taken as it is
        c.append(Case(fn, [float("nan"), 10.4, 0.0], {"date": 2026.5}))
        c.append(Case(fn, [63.43, float("nan"), 0.0], {"date": 2026.5}))
        c.append(Case(fn, [63.43, 10.4, float("nan")], {"date": 2026.5}))
        c.append(Case(fn, [100.0, 10.4, 0.0], {"date": 2026.5}))
        c.append(Case(fn, [63.43, float("inf"), 0.0], {"date": 2026.5}))
    # decimal_year: a number is passed through; a date is year + (day of year - 1) / days in year (the time of day is
    # not used). The date rows give year, month, day, hour and are double only (their arguments are integers).
    for x in (2026.25, 2026.0, 0.0, -1.5, 1e9, 2026.4986301369863, float("nan"), float("inf"), float("-inf"), 2026.0):
        c.append(Case("decimal_year", [x]))
    dates = [(2026, 7, 2), (2026, 1, 1), (2026, 12, 31), (2024, 12, 31), (2024, 2, 29), (2024, 3, 1), (2000, 2, 29),
             (2000, 12, 31), (1900, 2, 28), (1900, 3, 1), (1900, 12, 31), (2100, 3, 1), (2100, 12, 31), (1970, 1, 1),
             (1969, 12, 31), (1600, 1, 1), (1, 1, 1), (9998, 12, 31), (2025, 1, 1), (2030, 1, 1), (2029, 12, 31),
             (2200, 6, 15), (1999, 12, 31), (2004, 12, 31), (1996, 3, 1)]
    for y, mth, d in dates:
        for hour in (0, 13):
            c.append(Case("decimal_year", [y, mth, d, hour], single=False,
                          call=lambda yy, mm, dd, hh: mt.magnetic.decimal_year(
                              datetime.datetime(int(yy), int(mm), int(dd), int(hh)))))
    return c


def cases_geoid(mt: Any) -> list[Case]:
    rng = _rng(15)
    c: list[Case] = []
    # the points the Python tests use (published with the grid: OUTINTPT.DAT) and nodes of the original file
    nga_points = [(38.628155, 269.779155), (-14.621217, 305.021114), (46.874319, 102.448729), (-23.617446, 133.874712),
                  (38.625473, 359.9995), (-0.466744, 0.0023)]
    nodes = [(90.0, 0.0), (-90.0, 123.0), (0.0, 0.0), (0.0, 90.0), (45.0, 10.0), (63.5, 10.5), (-30.0, 150.0),
             (10.0, 180.0), (-60.0, 300.0), (20.0, 204.5)]
    points = nga_points + nodes + [(63.43, 10.4), (63.43, 10.40), (0.0, 0.0), (10.0, 360.0), (10.0, -1e-20), (10.0, 359.9999),
                                   (10.0, 0.0001), (10.0, -170.0), (10.0, 190.0), (89.9999, 30.0), (-89.9999, 30.0),
                                   (90.0, -180.0), (90.0, 180.0), (-90.0, 360.0), (-90.0, -540.0), (0.0, 1440.0),
                                   (0.0, -1440.0), (0.0, 1e6), (0.0, -1e6), (63.43, -349.6), (63.43, 370.4), (63.43, 730.4),
                                   (63.43, -709.6), (0.0, 179.99999), (0.0, -179.99999), (0.0, 180.0), (0.0, -180.0),
                                   (-0.125, 0.125), (0.125, 359.875), (89.875, 0.125), (-89.875, 359.875),
                                   (63.5, 10.5), (63.625, 10.625), (63.4999, 10.4999), (63.50001, 10.50001)]
    for lat, lon in points:
        c.append(Case("undulation", [lat, lon]))
    # every node and cell centre of random cells, and the corners and edges of the grid
    for _ in range(60):
        i, j = int(rng.integers(0, 721)), int(rng.integers(0, 1441))
        c.append(Case("undulation", [-90.0 + 0.25 * i, 0.25 * j]))
    for _ in range(60):
        i, j = int(rng.integers(0, 720)), int(rng.integers(0, 1440))
        c.append(Case("undulation", [-90.0 + 0.25 * (i + 0.5), 0.25 * (j + 0.5)]))
    for lat in (-90.0, -89.875, 89.875, 90.0):
        for lon in (0.0, 0.125, 359.875, 360.0, -0.125, 180.0):
            c.append(Case("undulation", [lat, lon]))
    for _ in range(300):
        c.append(Case("undulation", [rng.uniform(-90, 90), rng.uniform(-180, 360)]))
    for _ in range(30):  # the steep flanks (Hawaii, the Andes, the Himalaya): random points near them
        for lat, lon in ((20.0, 204.0), (-20.0, 291.0), (28.0, 86.0)):
            c.append(Case("undulation", [lat + rng.uniform(-2, 2), lon + rng.uniform(-2, 2)]))
    # radians, including a longitude too large for degrees()
    for lat, lon in [(63.43, 10.4), (-14.62, 305.0), (90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (45.0, -170.0), (0.0, 720.0)]:
        c.append(Case("undulation", [np.radians(lat), np.radians(lon)], {"unit": "rad"}))
    for _ in range(40):
        c.append(Case("undulation", [np.radians(rng.uniform(-90, 90)), np.radians(rng.uniform(-180, 360))], {"unit": "rad"}))
    big = float(np.finfo(float).max)
    for lon in (big, -big, 1e300, -1e300, 1.5e300, 1e299, 1e30, -1e30):
        c.append(Case("undulation", [0.0, lon], {"unit": "rad"}))
    c.append(Case("undulation", [0.0, 1e300]))  # degrees: the reduction modulo 360
    # errors: a latitude beyond the pole, a non-finite value
    for lat in (90.001, -90.001, 180.0, float("nan"), float("inf"), -float("inf"), 90.0000001):
        c.append(Case("undulation", [lat, 0.0]))
    for lon in (float("nan"), float("inf"), -float("inf")):
        c.append(Case("undulation", [0.0, lon]))
    c.append(Case("undulation", [2.0, 0.0], {"unit": "rad"}))  # 2 rad is beyond the pole
    c.append(Case("undulation", [-2.0, 0.0], {"unit": "rad"}))
    c.append(Case("undulation", [0.0, float("inf")], {"unit": "rad"}))
    c.append(Case("undulation", [float("nan"), 0.0], {"unit": "rad"}))
    return c


KINDS: dict[str, dict[str, str]] = {"ecef": _ECEF_KINDS, "flat_earth": _FLAT_KINDS, "utm": _UTM_KINDS, "geodesic": _GEODESIC_KINDS}

MODULES: dict[str, tuple[Callable[[Any], list[Case]], dict[str, str]]] = {
    "angles": (cases_angles, {}),
    "rotations": (cases_rotations, {}),
    "euler": (cases_euler, {}),
    "quaternion": (cases_quaternion, {}),
    "frames": (cases_frames, {}),
    "linalg": (cases_linalg, {}),
    "pose": (cases_pose, {}),
    "rigid_body": (cases_rigid_body, {}),
    "attitude_determination": (cases_attitude_determination, {}),
    "ecef": (cases_ecef, {}),
    "flat_earth": (cases_flat_earth, {}),
    "utm": (cases_utm, {}),
    "geodesic": (cases_geodesic, {}),
    "magnetic": (cases_magnetic, {}),
    "geoid": (cases_geoid, {}),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="modules to write (default: all)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "tests" / "data")
    ns = parser.parse_args()
    mt, version = _import_installed()
    for name in ns.modules or ["constants", *MODULES]:
        if name == "constants":
            write_constants(ns.out, version)
            continue
        make, skipped = MODULES[name]
        write(name, make(mt), ns.out, version, list(getattr(mt, name).__all__), skipped, KINDS.get(name))


if __name__ == "__main__":
    main()
