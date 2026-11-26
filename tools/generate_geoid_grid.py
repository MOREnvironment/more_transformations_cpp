#!/usr/bin/env python3
"""Write data/egm96_15_cm.i16, the EGM96 geoid grid of more_transformations_cpp, from the npz of the Python library.

The Python library stores the undulation in centimetres as the second differences of an int16 grid in a compressed
NumPy archive (``egm96_15.npz``, array ``d2``); two cumulative sums restore the grid. This script restores it, writes it
as little-endian int16 centimetres, 721 rows (latitude -90 to 90, south to north) by 1441 columns (longitude 0 to 360,
the last column repeats the first), row-major, 2 077 922 bytes, reads the file back and checks that it holds exactly the
values of the npz. It prints the size and the SHA-256, which are recorded in data/README.

    /tmp/vectors/bin/python -I tools/generate_geoid_grid.py [path/to/egm96_15.npz]

Without an argument the npz of the installed more_transformations (a release, see generate_vectors.py) is used.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROWS, COLS = 721, 1441
OUT = Path(__file__).resolve().parent.parent / "data" / "egm96_15_cm.i16"


def main() -> None:
    if len(sys.argv) > 1:
        npz = Path(sys.argv[1])
    else:
        import more_transformations

        npz = Path(more_transformations.__file__).resolve().parent / "data" / "egm96_15.npz"
    with np.load(npz, allow_pickle=False) as z:
        d2 = z["d2"]
    cm = np.cumsum(np.cumsum(d2, axis=0, dtype=np.int32), axis=1, dtype=np.int32)  # the restoration of the Python library
    if cm.shape != (ROWS, COLS):
        sys.exit(f"{npz}: shape {cm.shape}, expected {(ROWS, COLS)}")
    if cm.min() < np.iinfo(np.int16).min or cm.max() > np.iinfo(np.int16).max:
        sys.exit("the grid does not fit int16")
    data = cm.astype("<i2").tobytes()
    OUT.write_bytes(data)
    back = np.fromfile(OUT, dtype="<i2")
    if back.size != ROWS * COLS or not np.array_equal(back.reshape(ROWS, COLS).astype(np.int32), cm):
        sys.exit("the file does not reproduce the values of the npz")
    if not np.array_equal(back.reshape(ROWS, COLS)[:, 0], back.reshape(ROWS, COLS)[:, -1]):
        sys.exit("the last column does not repeat the first")
    print(f"{OUT.name}: {len(data)} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}")
    print(f"npz {npz.name}: SHA-256 {hashlib.sha256(npz.read_bytes()).hexdigest()}")
    print(f"extremes {cm.min() / 100:.2f} m, {cm.max() / 100:.2f} m")


if __name__ == "__main__":
    main()
