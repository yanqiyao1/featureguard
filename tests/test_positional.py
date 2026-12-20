"""Static column permutations on arrays and labeled pandas projections."""

import ast
import unittest

from featureguard.domain import UNKNOWN, Frame, Location, Matrix, attribute, subscript
from tests.test_engine import check, codes


SOURCE = Location("build.py", 2, 5)
INDEX = Location("predict.py", 8, 12)
NAMES = ("lon", "lat", "height")
ARRAY = Matrix(NAMES, SOURCE)
TABLE = Matrix(NAMES, SOURCE, labeled=True)


def project(base, axes):
    node = ast.parse(f"x[{axes}]", mode="eval").body
    return subscript(base, UNKNOWN, node, INDEX)


class PositionalTests(unittest.TestCase):
    def test_literal_lists_and_slices_preserve_rank_labels_and_origin(self):
        for base, labeled in ((ARRAY, False), (attribute(TABLE, "iloc"), True)):
            for selector, names in (
                ("[-1, +1, -3, 1]", ("height", "lat", "lon", "lat")),
                ("[]", ()),
                ("::-1", ("height", "lat", "lon")),
                ("1::-1", ("lat", "lon")),
                ("-10:10:2", ("lon", "height")),
                ("1:1", ()),
                (":", NAMES),
            ):
                with self.subTest(selector=selector, labeled=labeled):
                    self.assertEqual(project(base, f":, {selector}"),
                                     Matrix(names, INDEX, labeled=labeled))

    def test_ambiguous_shapes_missing_evidence_and_invalid_indices(self):
        for base in (ARRAY, attribute(TABLE, "iloc")):
            for axes in (
                "0, [1, 0]", "[1, 0]", ":, 1", ":, [0], 0", ":, [[0]]",
                ":, [True, False, True]", ":, [-False]", ":, [1.0]", ":, [3]", ":, [-4]",
                ":, indices", ":, [i, 0]", ":, [*indices]", ":, :end", ":, start:",
                ":, ::step", ":, ::False", ":, ::0",
            ):
                with self.subTest(axes=axes, base=base):
                    self.assertEqual(project(base, axes), UNKNOWN)

    def test_positions_require_numpy_or_iloc_with_a_known_order(self):
        for base in (TABLE, attribute(TABLE, "loc"), attribute(Frame(), "iloc"),
                     attribute(ARRAY, "iloc")):
            with self.subTest(base=base):
                self.assertEqual(project(base, ":, [1, 0]"), UNKNOWN)

    def test_diagnostics_follow_the_index_expression(self):
        result = check("""
            m.fit(a, y)
            swapped = a[:, [1, 0]]
            m.predict(swapped)
            m.predict(swapped[:, ::-1])
            m.predict(a[:, [0, 0]])
            m.predict(a[:, mask])
        """)
        self.assertEqual((result.predictions, result.verified), (4, 1))
        self.assertEqual(codes(result), ["FG001", "FG002", "FG003"])
        first = result.diagnostics[0]
        self.assertEqual(first.actual, ("lat", "lon"))
        self.assertEqual(dict(first.related)["prediction features"].line, first.at.line - 1)

    def test_iloc_can_feed_further_label_selection_or_numpy_conversion(self):
        result = check("""
            m.fit(a, y)
            ordered = df[['lon', 'lat']]
            swapped = ordered.iloc[:, ::-1]
            m.predict(swapped.to_numpy())
            m.predict(swapped[['lon', 'lat']].values)
            m.predict(df.iloc[:, [0, 1]].to_numpy())
        """)
        self.assertEqual((result.predictions, result.verified), (3, 1))
        self.assertEqual(codes(result), ["FG001", "FG003"])
