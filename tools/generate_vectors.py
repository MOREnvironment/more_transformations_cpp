#!/usr/bin/env python3
"""Write the test vectors of more_transformations_cpp from the installed Python library more_transformations.

The C++ tests compare every function with the Python function of the same name on these vectors. Install the
Python library from a release, never from a path, a checkout or an editable install:

    python3 -m venv /tmp/vectors && /tmp/vectors/bin/pip install more-transformations==1.0.0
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

PERTURB_DRAWS = 4
PERTURB_ULPS = 2
SENSITIVITY = 2e-6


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
    except ValueError:
        return "raises:invalid_argument"


def _round32(args: list[Any]) -> list[Any]:
    with np.errstate(over="ignore"):
        return [np.asarray(a, dtype=np.float32).astype(float) for a in args]


def _nudge(args: list[Any], rng: np.random.Generator, draw: int) -> list[Any]:
    """The binary32 arguments moved by PERTURB_ULPS ulps: all up (draw 0), all down (draw 1), else each element in a
    random direction."""
    out = []
    for a in args:
        x = np.array(a, dtype=np.float32, ndmin=1)
        up = np.full(x.shape, draw == 0) if draw < 2 else rng.random(x.shape) < 0.5
        target = np.where(up, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32)
        for _ in range(PERTURB_ULPS):
            x = np.nextafter(x, target)
        out.append(x.astype(float).reshape(np.shape(a)))
    return out


def _spread_ok(reference: list[float], other: list[float] | str) -> bool:
    if isinstance(other, str) or len(other) != len(reference):
        return False
    for r, o in zip(reference, other):
        if np.isnan(r) and np.isnan(o):
            continue
        if not np.isfinite(r) or not np.isfinite(o):
            if r != o:
                return False
            continue
        if abs(o - r) > SENSITIVITY * (1.0 + abs(r)):
            return False
    return True


def _single_precision(module: Any, case: Case, rng: np.random.Generator) -> tuple[bool, list[float] | str]:
    if not case.single:
        return False, ""
    rounded = _round32(case.args)
    if not all(np.all(np.isfinite(a)) for a in rounded) or not all(
        np.all(np.isfinite(np.asarray(a, dtype=float))) for a in case.args
    ):
        return False, ""
    reference = _evaluate(module, case, rounded)
    if isinstance(reference, str):  # an exception: kept if every nudged input raises alike
        same = all(_evaluate(module, case, _nudge(rounded, rng, k)) == reference for k in range(PERTURB_DRAWS))
        return same, reference
    if any(np.isfinite(r) and abs(r) > 1e37 for r in reference):
        return False, ""
    for k in range(PERTURB_DRAWS):
        if not _spread_ok(reference, _evaluate(module, case, _nudge(rounded, rng, k))):
            return False, ""
    return True, reference


def _numbers(values: Any) -> str:
    return " ".join(repr(float(x)) for x in np.asarray(values, dtype=float).ravel())


def _options(options: dict[str, Any]) -> str:
    return ";".join(f"{k}={v!r}" if isinstance(v, float) else f"{k}={v}" for k, v in options.items())


def _result(result: list[float] | str) -> str:
    return result if isinstance(result, str) else _numbers(result)


def write(module_name: str, cases: list[Case], out_dir: Path, version: str, names: list[str], skipped: dict[str, str]) -> None:
    mt, _ = _import_installed()
    module = getattr(mt, module_name)
    missing = sorted(set(names) - {c.function for c in cases} - set(skipped))
    if missing:
        sys.exit(f"{module_name}: no vectors for {missing}")
    rng = np.random.default_rng(20261124)
    lines = [
        f"# Test vectors of more_transformations.{module_name}, from the Python library more_transformations {version}.",
        "# Written by tools/generate_vectors.py; do not edit.",
        *(f"# not mirrored: {name}: {why}" for name, why in sorted(skipped.items())),
        "function,options,f32,args,result,result_f32",
    ]
    for case in cases:
        result = _evaluate(module, case, case.args)
        f32, result32 = _single_precision(module, case, rng)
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


MODULES: dict[str, tuple[Callable[[Any], list[Case]], dict[str, str]]] = {
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="modules to write (default: all)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "tests" / "data")
    ns = parser.parse_args()
    mt, version = _import_installed()
    for name in ns.modules or list(MODULES):
        make, skipped = MODULES[name]
        write(name, make(mt), ns.out, version, list(getattr(mt, name).__all__), skipped)


if __name__ == "__main__":
    main()
