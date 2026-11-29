#!/usr/bin/env python3
"""Check that regenerated test vectors agree with the committed ones, semantically.

Regenerating the vectors on another machine or with another NumPy changes the last digits of some numbers (the
linear algebra of NumPy rounds differently), so a byte comparison confuses round-off with a change of the source. This
script compares the files module by module instead:

* the set of regenerated files must equal the set of committed files, except the two files that the generator does
  not write (ecef_refusals.csv and utm_zones.csv, see ORACLE_FILES): a missing or an extra module is a difference;
* every comment line (the version of the Python library, the geodetic allowances, the kinds of the result elements)
  must be equal;
* the header and the number of rows must be equal, and in every row the function, the options and the ``f32`` flag;
* the arguments, the result and the binary32 result are compared number by number within 1e-12 (1 + |committed|),
  with nan equal to nan and an infinity equal to the same infinity; the generated inputs are numbers too, and so are
  the integer fields (a zone, a hemisphere), which therefore differ only by more than the tolerance;
* in the geodetic modules a result element also gets the absolute allowance of the C++ tests, read from the same
  "#!" lines of the committed file (tests/vectors.hpp): floor_m f64 for an element of kind 'm' (metres), that length
  on the ellipsoid for 'a' (a geodetic angle, radians or degrees by the unit option), and that angle times the
  radius over the range for 'b' (a bearing). An Earth-scale coordinate has a spacing of 1e-9 m, and the
  trigonometric functions of NumPy round differently on different processors, so a small local offset can change
  by that much between machines;
* the constants (constants.csv) must be equal as text;
* a result that is an error (``raises:...``) must be the same error, and a value must not turn into an error.

    python3 tools/check_vectors.py REGENERATED_DIR [COMMITTED_DIR]

COMMITTED_DIR defaults to tests/data. Known limit: the arguments are compared as one flat list of numbers, so
``63.4;10.4`` and ``63.4 10.4`` (a merged argument group) are not told apart. Exit status 0 if all agree.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

TOLERANCE = 1e-12
EARTH_A = 6378137.0  # metres over this radius: the geodetic angle of the floor, as in tests/vectors.hpp
ORACLE_FILES = {"ecef_refusals.csv", "utm_zones.csv"}  # written by their own generators, not by generate_vectors.py
MAX_REPORTED = 20


def numbers(field: str) -> list[float] | None:
    """The numbers of an args or result field (``;`` separates arguments, a space the numbers), None if not numeric."""
    tokens = field.replace(";", " ").split()
    try:
        return [float(t) for t in tokens]
    except ValueError:
        return None


def same_number(new: float, old: float, floor: float = 0.0) -> bool:
    if math.isnan(old) or math.isnan(new):
        return math.isnan(old) and math.isnan(new)
    if math.isinf(old) or math.isinf(new):
        return new == old
    return abs(new - old) <= TOLERANCE * (1.0 + abs(old)) + floor


def floors(meta: tuple[float, dict[str, str]], function: str, options: str, values: list[float]) -> list[float]:
    """The absolute allowance of each result element, as the C++ tests compute it (tests/vectors.hpp)."""
    floor_m, kinds = meta
    kind = kinds.get(function, "")
    radians = "unit=rad" in options.split(";")
    angle = floor_m / EARTH_A * (1.0 if radians else 180.0 / math.pi)
    out = []
    for k in range(len(values)):
        c = kind[k] if k < len(kind) else "-"
        if c == "m":
            out.append(floor_m)
        elif c == "a":
            out.append(angle)
        elif c == "b" and k + 1 < len(values) and math.isfinite(values[k + 1]):
            out.append(angle * EARTH_A / max(values[k + 1], 1.0))
        else:
            out.append(0.0)
    return out


def same_field(new: str, old: str, allowance: list[float] | None = None) -> bool:
    if new.startswith("raises:") or old.startswith("raises:"):
        return new == old  # an error must be the same error; a value must not become an error or the reverse
    a, b = numbers(new), numbers(old)
    if a is None or b is None:
        return new == old
    if len(a) != len(b):
        return False
    allowance = allowance or [0.0] * len(b)
    return all(same_number(x, y, f) for x, y, f in zip(a, b, allowance))


def load_meta(comments: list[str]) -> tuple[float, dict[str, str]]:
    """floor_m f64 and the kinds of the result elements from the "#!" lines (the generator writes them)."""
    floor_m, kinds = 0.0, {}
    for line in comments:
        if line.startswith("#! floor_m "):
            for kv in line[len("#! floor_m "):].split():
                if kv.startswith("f64="):
                    floor_m = float(kv[4:])
        elif line.startswith("#! kinds "):
            parts = line[len("#! kinds "):].split()
            if len(parts) == 2:
                kinds[parts[0]] = parts[1]
    return floor_m, kinds


def compare(name: str, new_text: str, old_text: str, problems: list[str]) -> None:
    exact = name == "constants.csv"  # constants are compared bit for bit
    new_lines, old_lines = new_text.splitlines(), old_text.splitlines()
    new_comments = [l for l in new_lines if l.startswith("#")]
    old_comments = [l for l in old_lines if l.startswith("#")]
    if new_comments != old_comments:
        problems.append(f"{name}: the comment lines (version, allowances, kinds) differ")
    meta = load_meta(old_comments)
    new_rows = [l for l in new_lines if not l.startswith("#")]
    old_rows = [l for l in old_lines if not l.startswith("#")]
    if len(new_rows) != len(old_rows):
        problems.append(f"{name}: {len(new_rows)} lines regenerated, {len(old_rows)} committed")
        return
    for number, (new, old) in enumerate(zip(new_rows, old_rows), start=1):
        if number == 1:  # the header
            if new != old:
                problems.append(f"{name}: the header differs")
            continue
        n, o = new.split(",", 5), old.split(",", 5)
        if len(n) != len(o):
            problems.append(f"{name} row {number}: the number of fields differs")
            continue
        if n[:3] != o[:3]:  # function, options, f32: exact (constants.csv has its own shorter layout: all exact below)
            problems.append(f"{name} row {number}: function, options or f32 differ: {n[:3]} / {o[:3]}")
            continue
        for index, (x, y) in enumerate(zip(n[3:], o[3:]), start=3):
            committed = numbers(y) if index >= 4 else None  # fields 4 and 5: the result and the binary32 result
            allowance = floors(meta, o[0], o[1], committed) if committed else None
            if (x != y) if exact else not same_field(x, y, allowance):
                problems.append(f"{name} row {number} field {index}: {x[:80]!r} / {y[:80]!r}")
                break


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    regenerated = Path(sys.argv[1])
    committed = Path(sys.argv[2]) if len(sys.argv) == 3 else Path(__file__).resolve().parent.parent / "tests" / "data"
    files = sorted(regenerated.glob("*.csv"))
    if not files:
        print(f"no csv file in {regenerated}")
        return 2
    problems: list[str] = []
    expected = {path.name for path in committed.glob("*.csv")} - ORACLE_FILES
    for name in sorted(expected - {path.name for path in files}):
        problems.append(f"{name}: committed but not regenerated")
    for path in files:
        old = committed / path.name
        if not old.exists():
            problems.append(f"{path.name}: no committed file")
            continue
        compare(path.name, path.read_text(), old.read_text(), problems)
    for line in problems[:MAX_REPORTED]:
        print(line)
    if len(problems) > MAX_REPORTED:
        print(f"... and {len(problems) - MAX_REPORTED} more")
    print(f"{len(files)} files compared, {len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
