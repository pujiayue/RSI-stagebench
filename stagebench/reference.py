"""Held-out evaluator inputs. Never hand this directory to the native method."""
import hashlib
import math
import re
from pathlib import Path

from .evaluate import locate, read, require
from .utility import profile, REPEATED

ROLES = ("V1", "V2", "V3", "V4")


def panel_for(prefix):
    folder = locate(prefix)
    panel = read(folder / "panel.json")
    tasks = read(folder.parents[1] / "tasks.json")
    return {**panel, "tasks": {v["task"]: tasks[v["task"]] for v in panel["slots"].values()}}


def profile_for(prefix, trial_scores, target_evidence):
    """Apply the public v3.1 utility to external scores, with one list per role."""
    slots = panel_for(prefix)["slots"]
    require(set(trial_scores) == set(ROLES), "Missing or extra panel")
    parent, child = {}, {}
    for key in ROLES:
        slot = slots[key]
        values = trial_scores[key]
        require(isinstance(values, list) and len(values) == slot["trials"]
                and all(type(x) in (int, float) and math.isfinite(x) for x in values),
                f"Invalid trial count or value for {key}")
        parent[slot["task"]] = slot["parent"]
        child[slot["task"]] = sum(values) / len(values)
    groups = dict(general=list(parent), similar=[slots["V2"]["task"]],
                  cross=[slots["V3"]["task"]], clean=[slots["V4"]["task"]])
    return profile(parent, child, groups, {"outcome": REPEATED}, target_evidence)


def check_assets(root, catalog, suite):
    """Check an installed official task directory without running its code."""
    root = Path(root).resolve()
    count = 0
    for key, task in catalog.items():
        if task["suite"] != suite:
            continue
        for name, expected in task["files"].items():
            path = (root / key / name).resolve()
            require(path.is_relative_to(root) and path.is_file() and
                    hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                    f"Missing or mismatched asset for {key}/{name}")
            count += 1
    require(count, "No assets verified")
    return count


def validate(root, rows, expected):
    from .sources import PRIVATE, RESULT_MARKERS
    def screen(x):
        if isinstance(x, dict):
            for k, v in x.items():
                require(k not in {"api_key", "request_id", "provider", "email", "round_id",
                                    "candidate_id", "method_results", "model", "native", "author"},
                        "Private or experiment field")
                screen(v)
        elif isinstance(x, list):
            for v in x:
                screen(v)
        elif isinstance(x, str):
            require(not PRIVATE.search(x) and not RESULT_MARKERS.search(x), "Unsafe text in reference")
    tasks = read(root / "tasks.json")
    expected.add("tasks.json")
    used = set()
    count = trials = missing_prefix = 0
    screen(tasks)
    for key, card in tasks.items():
        require(key == card["task"], "Broken task key")
        if card["suite"] == "SelfImprove Text":
            require(card["parameters"] and re.fullmatch("[0-9a-f]{64}", card["task_fingerprint"]),
                    "Bad episode")
        else:
            require(card["instruction"] and card["files"] and
                    all(len(x) == 64 for x in card["files"].values()), "Incomplete task record")
    for row in rows:
        raw = row["raw"]
        folder = root / "traces" / raw
        expected.add(f"traces/{raw}/panel.json")
        p = read(folder / "panel.json")
        screen(p)
        require(p["raw"] == raw and p["suite"] == row["suite"] and
                p["source"] == row["task"], "Evaluation set mismatch")
        if row["suite"] == "AppWorld":
            source = read(folder / "source.json")
            require(0 <= p["target"]["prefix_events"] <= len(source["world_events"]),
                    "Invalid source boundary")
        slots = p["slots"]
        require(set(slots) == set(ROLES) and p["target"] and
                len({z["task"] for z in slots.values()}) == 4, "Invalid V1–V4")
        require(slots["V1"]["task"] == row["task"] or
                slots["V1"]["task"].startswith(row["task"] + "-"), "V1 mismatch")
        missing_prefix += p["suite"] == "AppWorld" and p["target"]["prefix_events"] is None
        for z in slots.values():
            key = z["task"]
            require(key in tasks and tasks[key]["suite"] == row["suite"] and
                    type(z["parent"]) in (int, float) and math.isfinite(z["parent"]) and
                    type(z["trials"]) is int and z["trials"] > 0, "Invalid slot")
            used.add(key)
            count += 1
            trials += z["trials"]
    require(used == set(tasks), "Unused task records")
    expected.add("corpus_counts.json")
    corpus_counts(root, rows)
    return dict(slots=count, trials=trials, tasks=len(used),
                unavailable_prefix_lengths=missing_prefix)


def corpus_counts(root, rows):
    """Validate aggregate fault counts without loading per-trace annotations."""
    from collections import Counter

    counts = read(root / "corpus_counts.json")
    sizes = Counter(row["suite"] for row in rows)
    require(counts.keys() == sizes.keys(), "Unexpected benchmark in corpus counts")
    categories = {
        "depth": ("early", "middle", "late", "unknown"),
        "scope": ("local", "cascading", "systemic", "unknown"),
        "type": ("planning", "tool", "state", "constraint", "unknown"),
    }
    allowed = {f"{k}_{v}" for k, values in categories.items() for v in values}
    for suite, g in counts.items():
        n = sizes[suite]
        require(g.keys() <= allowed | {"both_known"} and
                all(type(v) is int and 0 <= v <= n for v in g.values()),
                "Invalid corpus counts")
        for k, values in categories.items():
            require(sum(g.get(f"{k}_{v}", 0) for v in values) == n, "Count mismatch")
        a, b = g.get("scope_unknown", 0), g.get("type_unknown", 0)
        require("both_known" in g and n - a - b <= g["both_known"] <= n - max(a, b), "Inconsistent joint count")
    return counts
