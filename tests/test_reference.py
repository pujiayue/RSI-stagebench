import os
from pathlib import Path
import unittest
from unittest.mock import patch

from stagebench.reference import panel_for, profile_for
from stagebench.evaluate import read


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1] / "data"
        env = patch.dict(os.environ, STAGEBENCH_DATA=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def test_roles_and_abstentions(self):
        rows = read(self.root / "index.json")
        unknown = trials = 0
        for row in rows:
            d = self.root / "traces" / row["raw"]
            ann = read(d / "s1.json")
            panel = read(d / "panel.json")
            self.assertEqual(set(ann["fields"]), set("DLRIT"))
            self.assertEqual(set(panel["slots"]), {"V1", "V2", "V3", "V4"})
            unknown += sum(z["basis"] == "unknown" for z in ann["fields"].values())
            trials += sum(z["trials"] for z in panel["slots"].values())
        self.assertEqual((len(rows), trials, unknown), (275, 1200, 90))

    def test_missing_trial_and_missing_target(self):
        slots = panel_for("887b41e3")["slots"]
        scores = {k: [v["parent"]] * v["trials"] for k, v in slots.items()}
        self.assertIsNone(profile_for("887b41e3", scores, {})["Q"])
        with self.assertRaises(ValueError):
            profile_for("887b41e3", dict(scores, V4=[]), {})
