"""Manuscript estimands. All round outcomes in these tests are fictional."""

import csv
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stagebench import analysis, paper, utility
from stagebench.estimates import hierarchical, interval
from stagebench.selection import PARENT


class PaperTests(unittest.TestCase):
    def test_public_corpus_only(self):
        root = Path(__file__).resolve().parents[1] / "data"
        with (
            patch.dict(os.environ, STAGEBENCH_DATA=str(root)),
            TemporaryDirectory() as d,
        ):
            paths = paper.tables(d, manuscript=True)
            self.assertEqual(
                [p.stem for p in paths], ["table_03", "table_04", "table_05"]
            )
            with paths[0].open(encoding="utf-8-sig") as f:
                total = list(csv.reader(f))[-1]
            self.assertEqual(total[0], "Total")
            self.assertEqual(
                list(map(float, total[1:])), [275, 157, 206, 5, 5, 17, 95, 43, 51, 86]
            )
            with paths[2].open(encoding="utf-8-sig") as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                list(map(int, rows[-1][1:])), [1100, 206, 157, 47, 23, 6, 1200]
            )

    def test_equal_task_then_suite_vs_equal_decision(self):
        rows = [
            dict(suite=s, task=t, y=y)
            for s, t, y in [
                ("A", "x", 1),
                ("A", "x", 1),
                ("A", "y", 0),
                ("B", "x", 0),
                ("C", "x", None),
            ]
        ]
        self.assertEqual(hierarchical(rows, "y"), 0.25)
        a = interval(rows, "y", draws=250)
        self.assertEqual(a[:3], [4, 3, 0.25])
        self.assertEqual(a, interval(rows, "y", draws=250))
        self.assertEqual(interval(rows, "y", macro=False, draws=250)[2], 0.5)

    def test_joint_uses_official_score_and_control_margin(self):
        roles = {k: k for k in ("V1", "V2", "V3", "V4")}
        for reward, control, passed in [
            (0.5, 1, False),
            (1, 0.97, True),
            (1, 0.95, True),
            (1, 0.949, False),
        ]:
            scores = dict(V1=reward, V2=1, V3=1, V4=control)
            self.assertEqual(
                paper.pass_flags(scores, roles, dict(V4=control - 1))["joint_full"],
                passed,
            )
            profile = utility.profile(
                dict(V4=1), dict(V4=control), dict(clean=["V4"]), {}, {}
            )
            self.assertEqual(profile["raw"]["regression"], int(control < 0.95))

    def test_v1_official_score_is_independent_of_target_repair(self):
        roles = dict(V1="source", V2="near", V3="shift", V4="control")
        for score, repaired, passed in [(0.999, True, False), (1.1, False, True)]:
            scores = dict(source=score, near=1, shift=1, control=0.95)
            deltas = dict(V1_target_repaired=repaired, control=0.95 - 1)
            flags = paper.pass_flags(scores, roles, deltas)
            self.assertEqual(flags["V1"], passed)
            self.assertEqual(flags["joint_full"], passed)

    def test_all_five_outcomes_and_oracle(self):
        for choice, has_good, expected in [
            ("a", True, "valid_adopt"),
            (PARENT, False, "valid_retain"),
            (PARENT, True, "missed"),
            ("b", True, "wrong"),
            ("b", False, "invalid"),
        ]:
            row = dict(
                method="ace",
                suite="s",
                task="t",
                selection=dict(final_choice=choice),
                eligibility={
                    "a": dict(eligible=has_good, Q_gain=0.025),
                    "b": dict(eligible=False, Q_gain=-0.1),
                },
                gate=int(expected.startswith("valid")),
            )
            d = analysis.decision(row)
            self.assertEqual(sum(d[k] for k in analysis.OUTCOMES), 1)
            self.assertEqual(d[expected], 1)
            self.assertEqual(d["oracle"], int(expected not in ("missed", "wrong")))
            self.assertEqual(d["random_parent"], 1 / 3)
            self.assertEqual(analysis.decision(row, 0.025)["parent"], 1)

    def test_veto_is_ratio_of_rates(self):
        g = [
            dict(
                suite=s,
                task="t",
                native=n,
                parent=0,
                invalid=i,
                oracle=n + i,
                random_edit=0,
                random_parent=0.5,
            )
            for s, n, i in [("A", 1, 0), ("A", 0, 1), ("B", 0, 0)]
        ]
        self.assertTrue(list(analysis.policies(g, True))[2].startswith("33.33 "))
        self.assertTrue(list(analysis.policies(g, False))[2].startswith("50.00 "))

    def test_paired_shift_requires_joint_adoption(self):
        base = dict(
            raw="r",
            suite="s",
            task="t",
            method="ace",
            round_id="id",
            S1=0.1,
            S2=0.2,
            A=0,
            gate=0,
            B=0.5,
            G=0.1,
            accepted=True,
            S4=1,
        )
        alt = dict(base, base_round="id", policy="fixed", model="alternative")
        alt.update(accepted=False, S4=0, S2=0.3, B=0.9)
        (d,) = paper.contrasts([base], [alt])
        self.assertIsNone(d["S4"])
        self.assertAlmostEqual(d["S2"], 0.1)
        self.assertEqual(d["alt_n"], 0)
        with self.assertRaises(ValueError):
            list(paper.contrasts([base], [alt, alt]))

    def test_zero_recipe_gain_is_observed(self):
        arms = [
            dict(
                arm=arm,
                method="ace",
                parent="p",
                baseline_round="b",
                primary=True,
                pair_index=1,
                cohort="main",
                G=g,
            )
            for arm, g in [("N", 0), ("I1", 0.04)]
        ]
        with (
            patch("stagebench.analysis.data_root", return_value=Path(".")),
            patch.object(Path, "exists", return_value=True),
            patch("stagebench.analysis.read", return_value={"arms": arms}),
        ):
            _, primary = analysis.recipe_records([dict(suite="s", task="q", raw="r")])
        self.assertEqual(primary[0]["G"], 0.04)

    def test_excludes_invalid_attempts_and_uses_unified_grades(self):
        from examples import toy
        from stagebench.adapter import run
        from stagebench.evaluate import read
        import json

        with TemporaryDirectory() as tmp, patch.dict(os.environ, STAGEBENCH_DATA=tmp):
            root = Path(tmp)
            toy.create(root)
            scored = run("toy", toy.__file__, root / "work")
            r = read(root / "work/observations.json")
            r["candidates"][0]["Q_check"] = scored["profiles"][0]["profile"]["Q"]
            r["candidates"].append(
                dict(id="bad", status="INVALID_NATIVE_PROPOSAL", snapshot="bad")
            )
            r.update(
                method="ace",
                supplement={"D": 0, "L": None, "I": 1},
                calls=1,
                wall=1,
                USD=0.01,
                budget={},
                funnel=dict(scored=1),
            )
            (root / "traces/toy/rounds.json").write_text(json.dumps([r]))
            rows, _, _ = paper.summaries(
                [
                    dict(
                        raw="toy",
                        methods=1,
                        task="x",
                        suite="s",
                        scope="local",
                        fault_type="tool",
                        depth="early",
                    )
                ]
            )
            self.assertAlmostEqual(rows[0]["S1"], 0.4)
            self.assertEqual(
                [rows[0][k] for k in ("n", "G", "gate", "A")], [1, 0, 0, 1]
            )

    def test_main_gain_requires_observed_optimality(self):
        rows = [
            dict(
                method="ace",
                suite="s",
                task="t",
                A=a,
                G=g,
                B=0.2,
                S1=None,
                S2=0.1,
                S4=None,
                gate=None,
            )
            for a, g in [(None, 0), (0, 0), (1, 0.1)]
        ]
        # A=0 is an evaluable suboptimal decision. Parent retention stays zero.
        self.assertEqual(list(paper.main_table(rows))[0][-2], "5.00")
        self.assertEqual(rows[0]["G"], 0)
        self.assertEqual(paper.main_sample(rows)[0]["B"], 0.2)

    def test_partial_gain_rank_sensitivity(self):
        rows = [
            dict(method=m, suite=s, raw=s + t, task=t, A=0, G=i / 100)
            for s in ("A", "B")
            for t in ("x", "y")
            for i, m in enumerate(paper.METHODS)
        ]
        rows[0].update(A=None, G=1)
        rows.pop()
        runs = list(analysis.rank_sensitivity(rows, "G", draws=10))
        self.assertTrue(all(r[4] == "1.0000" and r[-1] == 0 for r in runs))

    def test_paired_rank_sensitivity(self):
        rows = [
            dict(method=m, suite=s, raw=s + t, task=t, A=1, G=i / 100)
            for s in ("A", "B")
            for t in ("x", "y")
            for i, m in enumerate(paper.METHODS)
        ]
        runs = list(analysis.rank_sensitivity(rows, "G", draws=10))
        self.assertEqual({r[0] for r in runs}, {12, 14})
        self.assertTrue(all(r[4] == "1.0000" and r[-1] == 0 for r in runs))
        self.assertEqual(
            analysis.compare_ranks([(0.1 + 0.2, 0.3), (0.3, 0.3)]), (None, 0)
        )
