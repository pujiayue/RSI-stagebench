"""Paired analysis checks using only synthetic rows."""
import unittest

from stagebench.analysis import RUBRIC, matched_decisions, recipe_draws, static_tables


class SupportTests(unittest.TestCase):
    def test_match_pools_before_decisions(self):
        methods = ["ace", "evo_harness", "modular_rsi", "adas", "opro", "evoprompt"]
        rows = [dict(raw=raw, method=m, B=0, S2=0, gate=None if m == "adas" else 0)
                for raw in ("a", "b") for m in methods if raw == "a" or m != "ace"]
        self.assertEqual([(r["raw"], r["method"]) for r in matched_decisions(rows)],
                         [("a", m) for m in methods[:3]])
        rows[0]["B"] = None
        self.assertEqual(matched_decisions(rows), [])

    def test_adopted_only_hierarchical_mean(self):
        rows = [dict(suite="X", method="ace", task=t, accepted=a, full=f, gate=g,
                     reference_audit=None, s4_items={k: {"score": f} for k in RUBRIC})
                for t, a, f, g in [("x", 1, 1, 1), ("x", 0, None, 0),
                                   ("y", 1, 0, 1), ("y", 1, 1, None)]]
        out = {}
        static_tables(rows, lambda name, header, data: out.update({name: list(data)}))
        self.assertEqual(out["fig_12"][0][1:4], ["75.00", "25.00", "50.0"])

    def test_only_pooled_single_interventions_use_long_bootstrap(self):
        pairs = [dict(raw=i, method=m, arm=a) for i in range(100)
                 for m, a in [("ace", "I1"), ("evo_harness", "I2"), ("modular_rsi", "I4")]]
        self.assertEqual(recipe_draws(pairs, "G", True), 100000)
        self.assertEqual(recipe_draws(pairs, "G", False), 10000)
        self.assertEqual(recipe_draws(pairs, "S4", True), 10000)
        pairs[1]["arm"] = "I2+I3"
        self.assertEqual(recipe_draws(pairs, "G", True), 10000)
