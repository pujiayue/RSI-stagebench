import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stagebench.__main__ import verify
from stagebench.evaluate import locate
from stagebench.sources import check_fields, verify_sources, NESTED


class SourceTests(unittest.TestCase):
    def test_release(self):
        root = Path(__file__).resolve().parents[1] / "data"
        with patch.dict(os.environ, STAGEBENCH_DATA=str(root)):
            stats = verify()
            self.assertEqual(stats["traces"], sum(v["traces"] for v in stats["by_suite"].values()))
            key = json.loads((root / "index.json").read_bytes())[0]["raw"]
            self.assertTrue((locate(key) / "source.json").is_file())

    def test_anonymous_snapshot(self):
        from stagebench.sources import summary
        root = Path(__file__).resolve().parents[1] / "data"
        rows = json.loads((root / "index.json").read_bytes())
        stats = summary(rows)
        self.assertEqual({k: (v["traces"], v["distinct_tasks"]) for k, v in stats.items()},
                         {"AppWorld": (50, 35), "SelfImprove Text": (170, 102),
                          "Terminal-Bench": (55, 20)})
        self.assertEqual(stats["Terminal-Bench"]["without_steps"], 8)
        for row in rows:
            item = json.loads((root / "traces" / row["raw"] / "source.json").read_bytes())
            if item.get("game") == "heros_journey":
                for step in item["steps"]:
                    if step["action"] is not None:
                        for action in json.loads(step["action"])["actions"]:
                            self.assertEqual(set(action), {"action", "argument"})

    def test_reject_private_values(self):
        from stagebench.sources import V2
        for text in ("nobody" + "@" + "example.invalid", "sk-" + "x" * 25,
                     "/home" + "/somebody/log", "https:" + "//example.invalid"):
            with self.assertRaisesRegex(ValueError, "Possible private data"):
                check_fields(text, {}, "prompt")
        for suite, field in [("AppWorld", "code"), ("Terminal-Bench", "command")]:
            with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                check_fields({field: "raw input"}, V2[suite], "steps[].action")

    def test_reject_nested_experiment_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "2" * 64
            info = dict(raw=key, suite="AppWorld", task="toy", steps=1)
            (root / "index.json").write_text(json.dumps([info]))
            folder = root / "traces" / key
            folder.mkdir(parents=True)
            step = dict(step=1, action={}, observation={"method_results": {}})
            data = dict(raw=key, suite=info["suite"], task_id="toy", steps=[step])
            (folder / "source.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                verify_sources(root, {"traces": 1})

    def test_reject_results_in_observation_text(self):
        schema = NESTED["Terminal-Bench"]
        path = "steps[].observation"
        for text in ("STUDY_RESULT.json", json.dumps({"stage_scores": {}}),
                     json.dumps(json.dumps({"native_decision": None}))):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "Embedded experiment data"):
                    check_fields({"output": text}, schema, path)
        check_fields({"output": "file not found"}, schema, path)

    def test_farm_crops_only_contain_world_state(self):
        schema = NESTED["SelfImprove Text"]
        path = "events[].observation"
        crop = {"crop": "toy", "quantity": 1, "harvest_day": 3}
        check_fields({"growing_crops": [crop]}, schema, path)
        with self.assertRaisesRegex(ValueError, "Unexpected fields"):
            check_fields({"growing_crops": [dict(crop, method_results={})]}, schema, path)

    def test_unexpected_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.json").write_text("[]")
            (root / "manifest.json").write_text("{}")
            (root / "results.csv").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "Unexpected file"):
                verify_sources(root, {"traces": 0})

    def test_missing_steps_require_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "1" * 64
            info = dict(raw=key, suite="Terminal-Bench", task="toy", steps=0)
            (root / "index.json").write_text(json.dumps([info]))
            folder = root / "traces" / key
            folder.mkdir(parents=True)
            data = dict(raw=key, suite=info["suite"], task_id="toy", steps=[])
            (folder / "source.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Unexplained"):
                verify_sources(root, {"traces": 1})
