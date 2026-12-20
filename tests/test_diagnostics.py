"""A call site may see several paths, or several caller contexts."""

import unittest

from tests.test_engine import check, codes


class DiagnosticTests(unittest.TestCase):
    def test_reports_missing_and_extra_occurrences(self):
        result = check("""
            m.fit(df[['lon', 'lat', 'lat']], y)
            m.predict(df[['lon', 'lon']])
        """)
        issue, = result.diagnostics
        self.assertEqual(issue.code, "FG002")
        self.assertIn("Missing: 'lat' x2.", issue.message)
        self.assertIn("Extra: 'lon'.", issue.message)

    def test_mixed_mismatches_explain_the_content_difference(self):
        result = check("""
            def run(x):
                m.predict(x)
            m.fit(a, y)
            run(b)
            run(df[['lon']])
        """)
        self.assertEqual((result.predictions, codes(result)), (1, ["FG002"]))
        self.assertEqual(result.diagnostics[0].actual, ("lon",))

    def test_unknown_bound_callable_prevents_false_verification(self):
        result = check("""
            m.fit(a, y)
            run = m.predict if flag else load_callback()
            run(a)
        """)
        self.assertEqual(result.verified, 0)
        self.assertIn("FG003", codes(result))

    def test_unknown_input_explains_which_side_is_missing(self):
        result = check("""
            m.fit(a, y)
            m.predict(dynamic_data())
            m.fit(dynamic_data(), y)
            m.predict(a)
        """)
        self.assertEqual(codes(result), ["FG003", "FG003"])
        self.assertIn("prediction columns", result.diagnostics[0].message)
        self.assertIn("training columns", result.diagnostics[1].message)
