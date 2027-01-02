"""Read the public collection of parent failures without loading any update results."""

import re

from .evaluate import read, require


def summary(rows):
    result = {}
    for suite in sorted({r["suite"] for r in rows}):
        part = [r for r in rows if r["suite"] == suite]
        result[suite] = {
            "traces": len(part),
            "distinct_tasks": len({r["task"] for r in part}),
            "steps": sum(r["steps"] for r in part),
            "without_steps": sum(r["steps"] == 0 for r in part),
        }
    return result


FIELDS = {
    "SelfImprove Text": {"game", "events"},
    "AppWorld": {"instruction", "requests", "reply_type", "world_events"},
    "Terminal-Bench": {"task_checksum", "capture", "reply", "interruption"},
}
BASE = {"raw", "suite", "task_id", "steps"}

# The public projection is deliberately narrower than the private replay format.
# Fail closed if a future exporter appends an evaluation or receipt at any depth.
NESTED = {
    "AppWorld": {
        "steps[]": {"step", "turn", "tool", "action", "observation"},
        "steps[].action": {"api_calls", "code", "operation", "parameter_names", "topics"},
        "steps[].observation": {"characters", "errors", "exit_code", "http_codes",
                                "kind", "length", "timed_out", "truncated"},
        "requests[]": {"route", "verb"},
    },
    "Terminal-Bench": {
        "steps[]": {"step", "turn", "tool", "action", "observation"},
        "steps[].action": {"command", "content", "path", "timeout", "directory"},
        "steps[].observation": {"exit_code", "output", "timed_out", "truncated"},
        "interruption": {"timeout_seconds", "turn_endings"},
    },
    "SelfImprove Text": {
        "steps[]": {"step", "prompt", "action", "status"},
        "events[]": {"step", "action", "observation"},
        "events[].action": {"days", "task_id"},
        "events[].observation": {"board", "episode", "event", "growing_crops", "message",
                                 "observation", "remaining_seeds", "remaining_steps",
                                 "restart_count", "unsold_fruits"},
        "events[].observation.growing_crops[]": {"crop", "quantity", "harvest_day"},
        "events[].observation.remaining_seeds": set(),
        "events[].observation.unsold_fruits": set(),
        "events[].action.days[]": {"buy_seeds", "day", "harvest", "plant", "sell"},
        **{f"events[].action.days[].{action}[]": {"crop", "quantity"}
           for action in ("buy_seeds", "harvest", "plant", "sell")},
    },
}


# Tool observations and code can contain serialized dictionaries. An outer
# schema check alone cannot detect a result pasted into a string.
RESULT_MARKERS = re.compile(
    r"(?i)\b(?:study_result\.json|method_results\.csv|native_stage_budgets\.csv)\b"
    r"|\b(?:reference_audit|native_s4|round_id|selected_snapshot|provider_response_id|"
    r"budget_report|s1_partial|s3_b|score_origin|method_results|native_decision|native_budget|candidate_id|q_gain|"
    r"v4_noninferior|s3_a_final_choice|s3_b_agree|s4_native|"
    r"s4_score|stage_scores|prompt_tokens|completion_tokens)\b[\\\"']*\s*[:=]"
)


COMBAT = {
    "steps[]": NESTED["SelfImprove Text"]["steps[]"],
    "events[]": {"step", "action", "observation"},
    "events[].action": {"task_id", "stage_id", "turns", "buy_cards", "heal"},
    "events[].action.turns[]": {"turn", "play"},
    "events[].observation": {"stage_id", "type", "enemy", "won", "reward_gold", "player_hp",
                             "gold", "turns", "bought", "heal_purchased", "hp_restored", "deck"},
    "events[].observation.turns[]": {
        "turn", "hand", "plays", "energy_spent", "enemy_intent", "damage_received",
        "enemy_block_before", "enemy_block_after", "enemy_hp_before", "enemy_hp_after",
        "player_hp_before", "player_hp_after",
    },
    "events[].observation.turns[].plays[]": {
        "card", "cost", "block_gained", "damage_to_block", "damage_to_hp",
    },
    "events[].observation.turns[].enemy_intent": {"type", "value"},
    "events[].observation.bought[]": {"card", "price"},
    "events[].observation.deck": {"carnage", "guard", "impervious", "iron_wave", "pommel",
                                  "shrug", "strike", "twin_strike", "uppercut"},
}



PUBLIC_SCHEMAS = {"parent-traces-v1", "parent-traces-v2", "parent-traces-v3", "parent-traces-v4"}
# The anonymous release excludes the full contents of tool calls and responses.
V2 = {
    "AppWorld": {
        **NESTED["AppWorld"],
        "world_events[]": {"event", "operation", "task_completed"},
        "steps[].action": {"operation", "api_calls", "topics"},
    },
    "Terminal-Bench": {
        **NESTED["Terminal-Bench"],
        "steps[].action": {"programs", "timeout", "content_characters"},
        "steps[].observation": {"exit_code", "timed_out", "truncated", "diagnostics"},
    },
}

PRIVATE = re.compile(
    r"(?i)(?:[a-z0-9_.+-]+@[\w.-]+\.[a-z]{2,}\b|(?:https?|ssh)://|"
    r"/(?:home|users|new_disk\d+)/|/root/\.ssh|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b(?:sk-|ghp_|github_pat_|AKIA|eyJ)[a-z0-9_=-]{14,}|"
    r"BEGIN [A-Z ]*PRIVATE KEY|\bBearer\s+\S+|\b\d{10,}\b)"
)


def check_fields(value, schema, path):
    if isinstance(value, dict):
        require(path in schema and set(value) <= schema[path], f"Unexpected fields at {path}")
        for key, child in value.items():
            check_fields(child, schema, f"{path}.{key}")
    elif isinstance(value, list):
        for child in value:
            check_fields(child, schema, f"{path}[]")
    elif isinstance(value, str):
        if path in {"raw", "task_checksum"} and re.fullmatch(r"[a-f0-9]{64}", value):
            return
        require(not PRIVATE.search(value), f"Possible private data at {path}")
        require(not RESULT_MARKERS.search(value), f"Embedded experiment data at {path}")


def verify_sources(root, manifest):
    require(set(manifest) <= {"schema", "traces", "files"}, "Unexpected manifest field")
    rows = read(root / "index.json")
    require(len(rows) == len({r["raw"] for r in rows}) == manifest["traces"], "Duplicate or missing source")
    expected = {"index.json", "manifest.json"}
    for r in rows:
        require(set(r) == {"raw", "suite", "task", "steps"}, "Unexpected index field")
        key = r["raw"]
        require(re.fullmatch("[0-9a-f]{64}", key) and r["suite"] in FIELDS, "Invalid identity")
        name = f"traces/{key}/source.json"
        expected.add(name)
        item = read(root / name)
        require(BASE <= set(item) <= BASE | FIELDS[r["suite"]], "Unexpected source field")
        schema = NESTED[r["suite"]]
        if manifest.get("schema") in {"parent-traces-v2", "parent-traces-v3", "parent-traces-v4"}:
            schema = V2.get(r["suite"], schema)
            if r["suite"] == "Terminal-Bench":
                require("reply" not in item, "Terminal reply is private")
                for step in item["steps"]:
                    require(isinstance(step["action"], dict), "Raw shell input")
                    require(step.get("observation") is None or isinstance(step["observation"], dict),
                            "Raw shell output")
        if r["suite"] == "SelfImprove Text" and item.get("game") == "combat":
            schema = COMBAT
        for field, value in item.items():
            check_fields(value, schema, field)
        require(
            (item["raw"], item["suite"], item["task_id"]) == (key, r["suite"], r["task"]),
            "Mismatched source",
        )
        steps = item["steps"]
        require(isinstance(steps, list) and len(steps) == r["steps"], "Step count differs")
        if not steps:
            require(
                item.get("capture") == "timeout_missing_tool_log"
                and item.get("interruption", {}).get("timeout_seconds", 0) > 0,
                "Unexplained missing steps",
            )
        for s in steps:
            require("step" in s and "action" in s, "Missing step or action")
    counts = {}
    if manifest.get("schema") == "parent-traces-v3":
        raise ValueError("Please use the current public trace release.")
    if manifest.get("schema") == "parent-traces-v4":
        from .reference import validate
        counts = validate(root, rows, expected)
    for f in root.rglob("*"):
        require(not f.is_symlink(), "Symlinks are not allowed in the public data")
    require({f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file() and f.name != ".DS_Store"} == expected,
            "Unexpected file in public data")
    return {"traces": len(rows), "by_suite": summary(rows), **counts}
