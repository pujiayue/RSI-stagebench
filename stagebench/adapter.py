"""Protocol for custom optimizers and independent benchmark runners.

update(source, parent) -> a native result (no hidden tasks or grades)
measure(parent, candidate, role, task_id, evaluation) -> official result
judge(stage, system, payload) -> rubric JSON

The three callbacks may be implemented by different services. They must not
share learning state. Scoring begins after the native output is serialized.
"""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

from . import audit, diagnosis, selection, targets
from .evaluate import data_root, locate, read, require, score, verify_adoption


def digest(value):
    blob = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("user_adapter", Path(path).resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def adoption(row, action, receipt_sha256):
    d = row["decision"]
    return dict(
        raw=row["raw"],
        method=row["method"],
        parent=row["parent"],
        round_id=row["round_id"],
        choice=d["choice"],
        snapshot=d["snapshot"],
        action=action,
        receipt_sha256=receipt_sha256,
    )


def example(prefix, method):
    """Convert the archived event binding to the interchange format."""
    root = locate(prefix)
    matches = [r for r in read(root / "rounds.json") if r["method"] == method]
    require(matches, "Method absent on this trace")
    r = matches[0]
    require("parent_scores" not in r, "Historical alternate baseline. Use replay for this round.")
    row = {
        k: r[k]
        for k in [
            "raw",
            "method",
            "round_id",
            "parent",
            "boundary",
            "diagnosis",
            "candidates",
            "decision",
            "S1",
            "implementation",
            "exception_reason",
        ]
    }
    for c in row["candidates"]:
        require(c["status"] == "SCORED", "Use replay for historical exceptions")
        for k in ("Q_check", "snapshot_check", "paired_deltas", "trials", "measurement_sha256"):
            c.pop(k, None)
    d = row["decision"]
    if d.get("adoption"):
        # ADOPT is the normalized event type, not an invented literal ACCEPT.
        d["adoption"] = adoption(row, "ADOPT", d["adoption"][0])
    score(read(root / "evaluation.json"), row)
    return row


def run(prefix, adapter, folder):
    root = locate(prefix)
    source = read(root / "source.json")
    parent = read(data_root() / "parents" / (source["parent"] + ".json"))
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    mod = load_adapter(adapter)

    def once(name, fn, *args):
        # Open an intent before dispatch. An interrupted call cannot silently
        # become a second charge. Changing inputs invalidates cache reuse.
        key = digest(
            [root.name, hashlib.sha256(Path(adapter).read_bytes()).hexdigest(), name, args]
        )
        file = out / (name + ".json")
        if file.exists():
            record = read(file)
            require(
                record["key"] == key and digest(record["value"]) == record["hash"],
                f"Changed inputs or damaged receipt for {name}",
            )
            return record["value"]
        pending = out / (name + ".pending")
        with pending.open("x") as f:
            f.write(key)
        value = fn(*copy.deepcopy(args))
        record = dict(key=key, value=value, hash=digest(value))
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
        tmp.replace(file)
        pending.unlink()
        return read(file)["value"]

    native = once("native", mod.update, source, parent)
    require(
        native["raw"] == root.name and native["parent"] == parent["id"], "Different native input"
    )
    require(
        native.get("boundary") in ("F", "F*", "N")
        and native.get("method")
        and native.get("round_id"),
        "Native round identity required",
    )
    require(
        not set(native).intersection({"S1", "implementation", "parent_scores", "reference_audit"}),
        "The native update must not supply independent grades",
    )
    panel = read(root / "evaluation.json")
    r = copy.deepcopy(native)
    d = r["decision"]
    if d["native_accepted"] is True:
        verify_adoption(r)
    lookup = {c["id"]: c for c in native["candidates"]}
    require(
        len(lookup) == len(r["candidates"]) and selection.PARENT not in lookup,
        "Duplicate candidate",
    )
    if d["native_accepted"] is True:
        require(
            d["choice"] in lookup and d["snapshot"] == lookup[d["choice"]]["snapshot"],
            "Native choice does not match a registered candidate",
        )
    if r["boundary"] == "F" and r.get("diagnosis"):
        r["S1"] = once(
            "diagnosis",
            mod.judge,
            "S1",
            diagnosis.SYSTEM,
            dict(
                rules=diagnosis.RULES,
                reference_fields=panel["reference"],
                native_diagnosis=r["diagnosis"],
            ),
        )
    for i, c in enumerate(r["candidates"]):
        require(
            not set(c).intersection({"scores", "Q_check", "v1"}),
            "Native proposal contains panel data",
        )
        if c["status"] == "INVALID_NATIVE_PROPOSAL":
            require(c.get("failure_evidence"), "Invalidity needs evidence")
            continue
        require(c["status"] == "SCORED" or c["status"] == "PROPOSED", "Unknown native status")
        observed = {}
        for role, task in panel["roles"].items():
            # measure must apply the official benchmark scorer and the frozen
            # trial count. A target event is separate from the scalar V1 reward.
            obs = once(
                f"candidate-{i}-{role}", mod.measure, parent, lookup[c["id"]], role, task, panel
            )
            require(
                obs["task"] == task
                and obs["snapshot"] == c["snapshot"]
                and obs["raw"] == r["raw"]
                and obs.get("evidence"),
                "Unbound measurement",
            )
            vals = obs["rewards"]
            n = panel["parent_trials"][task]
            require(
                vals and (not n or len(vals) == n) and all(map(selection.number, vals)),
                "Trial mismatch",
            )
            observed[task] = sum(vals) / len(vals)
            if role == "V1":
                c["v1"] = (
                    targets.from_terminal(panel, obs)
                    if "official_verifier" in obs and "target_contract" in panel["target"]
                    else obs["v1"]
                )
        c.update(status="SCORED", scores=observed)
    # Verify identities before paying for the implementation audit.
    score(panel, r)
    if d["native_accepted"] is True:
        chosen = lookup[d["choice"]]
        require(chosen.get("edits") is not None, "Supply the actual adopted artifacts")
        r["implementation"] = once(
            "implementation",
            mod.judge,
            "S4",
            audit.SYSTEM,
            dict(rubric=audit.RUBRIC, parent=parent, candidate=chosen, adoption=d["adoption"]),
        )
    result = score(panel, r)
    for name, value in [("observations", r), ("result", result)]:
        (out / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return result
