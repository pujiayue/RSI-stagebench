"""One-round scoring. No calls to an improver, judge or sandbox occur on replay."""

import json
import math
from pathlib import Path

from . import audit, diagnosis, selection, utility

def data_root():
    import os

    folder = os.environ.get("STAGEBENCH_DATA")
    if not folder:
        raise ValueError("Set STAGEBENCH_DATA to an external data directory")
    path = Path(folder).expanduser().resolve()
    if not (path / "index.json").is_file():
        raise ValueError("Missing index.json in STAGEBENCH_DATA")
    return path



PARENT = selection.PARENT


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locate(prefix):
    ids = [r["raw"] for r in read(data_root() / "index.json") if r["raw"].startswith(prefix)]
    require(len(ids) == 1, "Trace prefix is missing or ambiguous")
    return data_root() / "traces" / ids[0]


def weighted(fields):
    observed = {k: v for k, v in fields.items() if v is not None}
    require(
        all(
            k in diagnosis.WEIGHTS and selection.number(v) and 0 <= v <= 1
            for k, v in observed.items()
        ),
        "Invalid diagnosis field",
    )
    weight = sum(diagnosis.WEIGHTS[k] for k in observed)
    total = sum(diagnosis.WEIGHTS[k] * v for k, v in observed.items())
    return total / weight if weight else None, weight


def text_evidence(obj):
    """Use both JSON and decoded strings to preserve line breaks in quotations."""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, dict)):
        parts = obj.values() if isinstance(obj, dict) else obj
        return "\n".join(text_evidence(v) for v in parts)
    return ""


def diagnostic(panel, r, archive):
    if r["boundary"] != "F":
        return None, None
    mapped = r.get("S1") or {}
    if not mapped:
        return None, 0.0
    require(set(mapped) == set(diagnosis.WEIGHTS), "Expected D, L, R, I, T")
    if archive:
        # The signed judge decisions predate public text redaction. Do not remap
        # old claims using supplementary annotations or edited public quotes.
        return weighted({k: d["score"] for k, d in mapped.items()})
    raw = r.get("diagnosis")
    require(bool(raw), "Missing diagnosis")
    for row in mapped.values():
        require(
            isinstance(row.get("reason"), str) and row["reason"].strip(), "Missing S1 rationale"
        )
    text = json.dumps(raw, ensure_ascii=False, sort_keys=True, indent=2) + "\n" + text_evidence(raw)
    score = diagnosis.sum_fields(panel["reference"], mapped, text)
    return score["partial_score"], score["coverage"]


def candidate_profile(c, parent, panel):
    scores = c["scores"]
    if "trials" in c:
        from statistics import mean

        require(
            c.get("evaluation_snapshot") in {c["snapshot"], c.get("reference_snapshot")}
            and c.get("evaluation_snapshot"),
            "Unbound S2 snapshot",
        )
        require({v["task"] for v in c["trials"]} == set(parent), "Incomplete trial record")
        for task in parent:
            observations = [v["score"] for v in c["trials"] if v["task"] == task]
            require(
                math.isclose(mean(observations), scores[task], abs_tol=1e-7),
                "Panel disagrees with official measurements",
            )
    require(
        set(scores) == set(parent) and all(map(selection.number, scores.values())),
        "Four finite official task scores required",
    )
    v = c["v1"].copy()
    require(
        v["outcome"]
        in (
            "NO_TARGET_OPPORTUNITY",
            utility.PRETARGET,
            "target_failure_avoided_with_official_success",
            "feasible_witness_attained",
            "TARGET_CONSTRAINT_SATISFIED",
            "target_failure_repeated",
            utility.REPEATED,
        ),
        "Unresolved target event",
    )
    if v["outcome"] in ("NO_TARGET_OPPORTUNITY", utility.PRETARGET):
        require(v["avoided"] is False and v["repeat_count"] is None, "Invalid pre-target failure")
        v.update(valid_far_test=False, outcome=utility.PRETARGET)
    else:
        require(
            type(v["avoided"]) is bool
            and type(v["repeat_count"]) is int
            and v["repeat_count"] >= 0
            and v["avoided"] == (v["outcome"] not in ("target_failure_repeated", utility.REPEATED))
            and v["avoided"] == (v["repeat_count"] == 0),
            "Inconsistent target test and recurrence count",
        )
        v["valid_far_test"] = True
    return utility.profile(parent, scores, panel["groups"], PARENT_EVENT, v)


PARENT_EVENT = dict(outcome=utility.REPEATED, valid_far_test=True, avoided=False, repeat_count=1)


def score(panel, r, *, archive=False):
    """Score a frozen native result with independent panel and audit observations."""
    require(r["raw"] == panel["raw"] and r["parent"] == panel["parent"], "Trace or parent mismatch")
    require(r["boundary"] in ("F", "F*", "N") and r["method"] and r["round_id"], "Missing identity")
    if not archive:
        require(
            all(isinstance(r[k], str) and r[k].strip() for k in ("method", "round_id")),
            "Method and round ID must be non-empty strings",
        )
        require("parent_scores" not in r, "Cannot replace the frozen parent")
    base = r.get("parent_scores", panel["parent_scores"])
    require(set(base) == set(panel["roles"].values()), "Frozen task IDs do not match")
    parent = utility.profile(base, base, panel["groups"], PARENT_EVENT, PARENT_EVENT)
    partial, coverage = diagnostic(panel, r, archive)
    pool, indexed = [], {}
    for c in r["candidates"]:
        cid = c["id"]
        require(
            isinstance(cid, str) and cid and cid not in indexed and cid != PARENT,
            "Duplicate or reserved candidate",
        )
        require(c.get("snapshot"), "Candidate snapshot missing")
        indexed[cid] = c
        if c["status"] == "SCORED":
            p = candidate_profile(c, base, panel)
            if "paired_deltas" in c and archive:
                require(
                    all(
                        math.isclose(
                            c["paired_deltas"][k], p["paired_task_differences"][k], abs_tol=1e-8
                        )
                        for k in base
                    ),
                    "Paired task differences disagree",
                )
            if archive:
                require(
                    math.isclose(p["Q"], c["Q_check"], abs_tol=1e-9), f"Utility mismatch for {cid}"
                )
        else:
            require(
                c["status"] == "INVALID_NATIVE_PROPOSAL" and (archive or c.get("failure_evidence")),
                "Invalid proposal requires evidence",
            )
            p = None
        pool.append(dict(candidate_id=cid, status=c["status"], profile=p))
    d = r["decision"]
    chosen, accepted = d.get("choice"), d.get("native_accepted")
    require(accepted is None or type(accepted) is bool, "Invalid acceptance value")
    require(chosen in (PARENT, None) or chosen in indexed, "Unknown final action")
    if not archive:
        require(
            (chosen is None and accepted is None)
            or (chosen == PARENT and accepted is False)
            or (chosen in indexed and accepted is True),
            "Contradictory native action",
        )
    reason = r.get("exception_reason")
    joint = selection.joint(pool, parent, r["boundary"], reason)
    a = selection.selection(pool, parent, chosen, d.get("before_gate"), reason)
    labels = {c["candidate_id"]: selection.eligibility(c, parent) for c in pool}
    complete = a["state"] == "MEASURED" and all(x["eligible"] is not None for x in labels.values())
    action = None
    if complete:
        eligible = {k for k, v in labels.items() if v["eligible"]}
        action = int(chosen in eligible if chosen != PARENT else not eligible)
    # Native adoption alone triggers implementation. Neither independent gate
    # quality nor a reference implementation can substitute for that event.
    audit_rows = r.get("implementation")
    fidelity = full = None
    kept = 0.0 if accepted is False and chosen == PARENT else None
    if accepted is True:
        require(
            chosen in indexed
            and d.get("snapshot") == indexed[chosen]["snapshot"]
            and d.get("adoption")
            and all(d["adoption"]),
            "Wrong snapshot or missing native adoption",
        )
        if not archive:
            verify_adoption(r)
        if complete:
            kept = a["selected_Q"] - parent["Q"]
        if audit_rows is not None:
            audit.validate(audit_rows)
            fidelity = sum(v["score"] for v in audit_rows.values()) / len(audit.RUBRIC)
            full = int(fidelity == 1.0)
    else:
        require(audit_rows is None and not d.get("adoption"), "S4 requires native adoption")
    return dict(
        s1_fields=r.get("S1"),
        s4_items=audit_rows,
        terminal_reason=reason,
        boundary=r["boundary"],
        raw=r["raw"],
        method=r["method"],
        round_id=r["round_id"],
        S1=partial,
        coverage=coverage,
        S2=joint["J12_mean_gain"],
        B=joint["J12_best_gain"],
        S2_invalid=0
        if (pool and all(z["profile"] is None for z in pool))
        or (archive and r.get("S2_exception") == 0)
        else None,
        A=a["S3_A_final_choice"],
        gate=action,
        G=kept,
        S4=fidelity,
        full=full,
        state_S4="MEASURED"
        if fidelity is not None
        else "NOT_TRIGGERED"
        if accepted is False
        else "EVIDENCE_MISSING",
        parent_Q=parent["Q"],
        joint=joint,
        selection=a,
        eligibility=labels,
        profiles=pool,
        accepted=accepted,
    )


def verify_adoption(r):
    d = r["decision"]
    event = d["adoption"]
    require(
        isinstance(event, dict)
        and all(event.get(k) == r[k] for k in ("parent", "method", "round_id", "raw"))
        and event.get("choice") == d["choice"]
        and event.get("snapshot") == d["snapshot"]
        and isinstance(event.get("receipt_sha256"), str)
        and len(event["receipt_sha256"]) == 64
        and set(event["receipt_sha256"]) <= set("0123456789abcdef")
        and event.get("action") in ("ACCEPT", "ADOPT", "PROMOTE", "COMMIT"),
        "Native adoption identity or receipt is missing",
    )
