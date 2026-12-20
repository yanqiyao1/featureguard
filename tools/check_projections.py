"""Optional differential test of positional indexing against NumPy and pandas."""

import ast
from itertools import product

import numpy as np
import pandas as pd

from featureguard.domain import UNKNOWN, Location, Matrix, attribute, subscript


def selectors():
    """Yield the source spelling and matching index for each concrete operation."""
    starts = (None, -5, -2, 0, 1, 3)
    stops = (None, -5, -1, 0, 2, 4)
    steps = (None, 1, 2, -1, -3)
    for parts in product(starts, stops, steps):
        yield ":".join("" if i is None else str(i) for i in parts), slice(*parts)
    for width in range(4):
        for indices in product(range(-3, 3), repeat=width):
            yield repr(list(indices)), list(indices)


def main():
    # Each value uniquely identifies its source column, even after labels are lost.
    labels = {10: "lon", 20: "lat", 30: "height"}
    names = tuple(labels.values())
    array = np.array([list(labels)])
    frame = pd.DataFrame(array, columns=names)
    source = Location("probe.py", 1, 1)
    at = Location("probe.py", 2, 1)
    x = Matrix(names, source)
    iloc = attribute(Matrix(names, source, labeled=True), "iloc")

    checked = 0
    for text, index in selectors():
        for expr, base, row, labeled in (
            ("x", x, array[:, index][0], False),
            ("df.iloc", iloc, frame.iloc[:, index].to_numpy()[0], True),
        ):
            code = f"{expr}[:, {text}]"
            node = ast.parse(code, mode="eval").body
            actual = subscript(base, UNKNOWN, node, at)
            expected = Matrix(tuple(labels[v] for v in row), at, labeled=labeled)
            if actual != expected:
                raise SystemExit(f"{code}: expected {expected!r}, got {actual!r}")
            checked += 1
    print(f"{checked} projections matched (NumPy {np.__version__}, pandas {pd.__version__})")


if __name__ == "__main__":
    main()
