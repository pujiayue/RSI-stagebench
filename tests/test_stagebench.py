import unittest
import os
from copy import deepcopy
from unittest.mock import patch
from examples import toy
from pathlib import Path
from tempfile import TemporaryDirectory

from stagebench.adapter import run
from stagebench.diagnosis import sum_fields
from stagebench.evaluate import locate, read, score


class StageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        toy.create(root)
        env = patch.dict(os.environ, STAGEBENCH_DATA=str(root))
        env.start()
        self.addCleanup(env.stop)
        self.p = read(locate("toy") / "evaluation.json")
        run("toy", toy.__file__, root / "work")
        self.r = read(root / "work/observations.json")

    def reject(self):
        self.r.update(decision=dict(choice="parent-control", native_accepted=False),
                      implementation=None)
        return score(self.p, self.r)

    def test_native_accept_independent_reject(self):
        z = score(self.p, self.r)
        self.assertEqual((z["gate"], z["accepted"], z["S4"]), (0, True, 1))
        self.assertAlmostEqual(z["coverage"], 0.7)
        self.assertIn("parent-control", z["selection"]["best_set"])

    def test_native_reject_independent_accept(self):
        self.r["candidates"][0].update(
            v1=dict(outcome="TARGET_CONSTRAINT_SATISFIED", avoided=True, repeat_count=0),
            scores={k: 1.0 for k in self.p["parent_scores"]},
        )
        z = self.reject()
        self.assertEqual((z["gate"], z["accepted"], z["S4"], z["G"]), (0, False, None, 0))
        self.assertTrue(any(v["eligible"] for v in z["eligibility"].values()))

    def test_wrong_candidate_not_credited_when_another_is_eligible(self):
        c = self.r["candidates"][0].copy()
        c.update(
            id="better",
            snapshot="another",
            v1=dict(outcome="TARGET_CONSTRAINT_SATISFIED", avoided=True, repeat_count=0),
            scores={k: 1.0 for k in self.p["parent_scores"]},
        )
        self.r["candidates"].append(c)
        z = score(self.p, self.r)
        self.assertTrue(z["eligibility"]["better"]["eligible"])
        self.assertEqual((z["A"], z["gate"], z["S4"]), (0, 0, 1))

    def test_wrong_binding(self):
        for key in ("method", "round_id", "choice", "snapshot", "parent", "raw"):
            r = deepcopy(self.r)
            r["decision"]["adoption"][key] = "wrong"
            with self.assertRaises(ValueError):
                score(self.p, r)

    def test_missing_audit(self):
        self.r["reference_audit"] = self.r.pop("implementation")
        z = score(self.p, self.r)
        self.assertIsNone(z["S4"])
        self.assertEqual(z["state_S4"], "EVIDENCE_MISSING")

    def test_no_proposal_is_not_a_zero(self):
        self.r.update(
            candidates=[], decision={"choice": None, "native_accepted": None}, implementation=None
        )
        z = score(self.p, self.r)
        for k in ("A", "gate", "G", "S2", "S4", "S2_invalid"):
            self.assertIsNone(z[k])

    def test_invalid_proposal_is_not_a_gain(self):
        self.r.update(
            candidates=[
                dict(
                    id="broken",
                    snapshot="bad",
                    status="INVALID_NATIVE_PROPOSAL",
                    failure_evidence="Confirmed syntax error in candidate",
                )
            ],
            decision={"choice": None, "native_accepted": None},
            implementation=None,
        )
        z = score(self.p, self.r)
        self.assertEqual(z["S2_invalid"], 0)
        self.assertIsNone(z["S2"])
        self.assertIsNone(z["gate"])

    def test_bad_quote_and_missing_panel(self):
        with self.assertRaises(ValueError):
            sum_fields(
                {"D": True},
                {"D": {"state": "MEASURED", "quote": "wrong quote", "score": 1}},
                "diagnosis",
            )
        self.r["candidates"][0]["scores"].popitem()
        with self.assertRaises(ValueError):
            score(self.p, self.r)

    def test_negative_pool_does_not_include_parent(self):
        self.r["candidates"][0]["scores"]["twelve"] = 0
        z = self.reject()
        self.assertLess(z["B"], 0)
        self.assertEqual(z["G"], 0)
        self.assertEqual(z["selection"]["best_set"], ["parent-control"])

    def test_adapter_cache(self):
        adapter = Path(toy.__file__)
        with TemporaryDirectory() as tmp:
            z = run("toy", adapter, tmp)
            self.assertEqual(z["S4"], 1)
            self.assertEqual(z, run("toy", adapter, tmp))
            path = Path(tmp) / "native.json"
            path.unlink()
            path.with_suffix(".pending").touch()
            with self.assertRaises(FileExistsError):
                run("toy", adapter, tmp)

if __name__ == "__main__":
    unittest.main()
