"""Aliasing regressions for mutable configuration and saved Python methods."""

import unittest

from tests.test_engine import check, codes


class AliasTests(unittest.TestCase):
    def test_imported_groups_concatenate_into_an_independent_list(self):
        result = check("""
            from config import FIRST, ALL
            FIRST.append("height")
            m.fit(a, y)
            m.predict(df[ALL])
        """, {"config": "FIRST = ['lat']\nSECOND = ['lon']\nALL = FIRST + SECOND"})
        self.assertEqual(codes(result), ["FG001"])

    def test_ignored_import_time_augmented_add_invalidates_aliases(self):
        result = check("""
            from config import ALIAS, EXTRA
            m.fit(a, y)
            m.predict(df[ALIAS])
            m.predict(df[EXTRA])
        """, {"config": """
            COLS = ["lon", "lat"]
            ALIAS = COLS
            EXTRA = ["lon", "lat"]
            COLS += EXTRA
        """})
        self.assertCountEqual(codes(result), ["FG900", "FG003"])
        self.assertEqual(result.verified, 1)

    def test_default_addition_copies_the_list_at_definition_time(self):
        result = check("""
            cols = ["lon", "lat"]
            cols.reverse()
            def prepare(names=cols + []):
                return df[names]
            cols.reverse()
            m.fit(a, y)
            m.predict(prepare())
        """)
        self.assertEqual(codes(result), ["FG001"])

    def test_add_allocates_but_augmented_add_updates_the_object(self):
        result = check("""
            first = ["lon"]
            second = ["lat"]
            both = first + second
            alias = first
            first += ("lat",)
            m.fit(a, y)
            m.predict(df[alias])
            first.reverse()
            m.predict(df[both])
            m.predict(df[alias])
            m.predict(df[second + ["lon"]])
        """)
        self.assertEqual((result.verified, codes(result)), (2, ["FG001", "FG001"]))

    def test_augmented_add_reads_target_before_rhs_and_preserves_snapshots(self):
        result = check("""
            cols = ["lon"]
            original = cols
            cols += (cols := ["lat"])
            m.fit(a, y)
            x = df[cols]
            cols += cols
            m.predict(x)
            m.predict(df[original])
        """)
        self.assertEqual((result.verified, codes(result)), (1, ["FG002"]))
        self.assertEqual(result.diagnostics[0].actual, ("lon", "lat", "lon", "lat"))

    def test_augmented_add_keeps_rhs_branches_separate(self):
        result = check("""
            cols = ["lon"]
            m.fit(a, y)
            cols += ["lat"] if flag else ["lon"]
            m.predict(df[cols])
        """)
        self.assertEqual(codes(result), ["FG004"])

    def test_unknown_augmented_add_forgets_other_aliases(self):
        result = check("""
            cols = ["lon", "lat"]
            alias = cols
            m.fit(a, y)
            cols += external_names()
            m.predict(df[alias])
        """)
        self.assertEqual((result.verified, codes(result)), (0, ["FG900", "FG003"]))

    def test_slicing_a_list_allocates_an_independent_copy(self):
        result = check("""
            cols = ["lon", "lat"]
            m.fit(a, y)
            other = cols[::-1]
            m.predict(df[other])
            other.reverse()
            m.predict(df[cols])
            m.predict(df[[other[-1], other[0]]])
            m.predict(df[cols[:end]])
        """)
        self.assertEqual((result.verified, codes(result)), (1, ["FG001", "FG001", "FG003"]))

    def test_callback_captures_receiver_and_preserves_old_matrix(self):
        result = check("""
            cols = ["lon", "lat"]
            first = df.loc[:, cols].values
            m.fit(first, y)
            old = cols
            rev = cols.reverse
            cols = cols.copy()
            rev()
            m.predict(first)
            m.predict(df[cols])
            m.predict(df[old])
        """)
        self.assertEqual((result.verified, codes(result)), (2, ["FG001"]))
        issue, = result.diagnostics
        self.assertEqual(issue.actual, ("lat", "lon"))
        self.assertEqual(dict(issue.related)["list.reverse"].line, issue.at.line - 3)

    def test_mutation_in_one_path_does_not_change_its_sibling(self):
        source = """
            cols = ["lon", "lat"]
            m.fit(a, y)
            if flag:
                cols.reverse()
            m.predict(df[cols])
        """
        self.assertEqual(codes(check(source)), ["FG004"])
        self.assertEqual(codes(check(source, max_paths=1)), ["FG900", "FG003"])

    def test_join_forgets_an_alias_that_may_write_to_either_list(self):
        result = check("""
            cols = ["lon", "lat"]
            other = cols.copy()
            m.fit(a, y)
            target = cols if flag else other
            target.reverse()
            m.predict(df[cols])
        """, max_paths=1)
        self.assertEqual((result.verified, codes(result)), (0, ["FG900", "FG003"]))

    def test_unknown_callback_may_have_changed_its_captured_receiver(self):
        result = check("""
            cols = ["lon", "lat"]
            m.fit(a, y)
            run_plugin(cols.reverse)
            m.predict(df[cols])
        """)
        self.assertEqual(codes(result), ["FG900", "FG003"])

    def test_default_receiver_survives_rebinding(self):
        result = check("""
            cols = ["lon", "lat"]
            def change(names=cols):
                names.reverse()
            old = cols
            cols = ["lon", "lat"]
            m.fit(a, y)
            change()
            m.predict(df[old])
            m.predict(df[cols])
        """)
        self.assertEqual((result.verified, codes(result)), (1, ["FG001"]))

    def test_mutable_default_is_shared_across_calls(self):
        result = check("""
            def alternate(*, cols=["lon", "lat"]):
                cols.reverse()
                return df[cols]
            m.fit(alternate(), y)
            m.predict(alternate())
        """)
        self.assertEqual(codes(result), ["FG001"])
        self.assertEqual(result.diagnostics[0].expected, ("lat", "lon"))

    def test_method_reexported_from_another_module(self):
        result = check("""
            from config import cols
            from actions import reorder
            m.fit(a, y)
            reorder()
            m.predict(df[cols])
        """, {"config": "cols = ['lon', 'lat']",
              "actions": "from config import cols\nreorder = cols.reverse"})
        self.assertEqual(codes(result), ["FG001"])

    def test_in_place_updates_recompute_list_truth(self):
        result = check("""
            m.fit(a, y)
            cols = []
            if not cols:
                cols.append("lat")
                cols.extend(["lon"])
            if cols:
                m.predict(df[cols])
        """)
        self.assertEqual(codes(result), ["FG001"])

    def test_callbacks_in_a_container_and_same_value_different_allocations(self):
        result = check("""
            cols = ["lon", "lat"]
            other = ["lon", "lat"]
            ops = [cols.reverse, other.sort]
            ops[0]()
            m.fit(a, y)
            m.predict(df[cols])
            m.predict(df[other])
            ops[-1]()
            m.predict(df[other])
        """)
        self.assertEqual((result.verified, codes(result)), (1, ["FG001", "FG001"]))

    def test_model_methods_follow_the_original_model(self):
        result = check("""
            train = m.fit
            predict = m.predict
            m = LinearRegression()
            m.fit(b, y)
            train(a, y)
            predict(b)
            train(b, y)
            predict(b)
        """)
        self.assertEqual((result.verified, codes(result)), (1, ["FG001"]))

    def test_unknown_extension_invalidates_all_aliases(self):
        result = check("""
            cols = ["lon", "lat"]
            m.fit(a, y)
            alias = cols
            alias.extend(get_features())
            m.predict(df[cols])
        """)
        self.assertEqual(codes(result), ["FG900", "FG003"])
