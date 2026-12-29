"""Qualifications derived from a single Native candidate pool and its paired S2 profiles."""

from math import isfinite
from statistics import mean, median

PARENT = "parent-control"
EPSILON = 1e-12
POLICY = {
    "epsilon": EPSILON,
    "delta_q": 0,
    "v4_retention_loss_tolerance": 0,
    "v4_regression_tolerance": 0,
    "basis": "independent_S2_point_estimate",
}


def number(value):
    return type(value) in (int, float) and isfinite(value)


def utility(profile):
    value = profile.get("Q") if profile else None
    return value if number(value) else None


def eligibility(candidate, parent):
    q, q0 = utility(candidate.get("profile")), utility(parent)
    raw = (candidate.get("profile") or {}).get("raw") or {}
    baseline = (parent or {}).get("raw") or {}
    retention, retention0 = raw.get("retention"), baseline.get("retention")
    regression, regression0 = raw.get("regression"), baseline.get("regression")
    legal = {"SCORED": True, "INVALID_NATIVE_PROPOSAL": False}.get(candidate["status"])
    # Only an independently evidenced violation of a frozen constraint decides
    # the gate without Q. A crashed candidate may still be resource-legal.
    violation = candidate.get("legality_evidence") or {}
    if (
        legal is False
        and violation.get("legal") is False
        and violation.get("frozen_rule")
        and violation.get("evidence")
    ):
        return {
            "eligible": False,
            "status": "MEASURED",
            "resource_legal": False,
            "Q_gain": q - q0 if q is not None and q0 is not None else None,
            "V4_noninferior": None,
        }
    if (
        q is None
        or q0 is None
        or legal is None
        or not all(map(number, (retention, retention0, regression, regression0)))
    ):
        return {"eligible": None, "status": "EVIDENCE_MISSING"}
    delta = q - q0
    v4_ok = retention + EPSILON >= retention0 and regression <= regression0 + EPSILON
    return {
        "eligible": legal and v4_ok and delta > EPSILON,
        "status": "MEASURED",
        "Q_gain": delta,
        "resource_legal": legal,
        "V4_noninferior": v4_ok,
    }


def joint(rows, parent, boundary, terminal_reason):
    values = [utility(row.get("profile")) for row in rows]
    q0 = utility(parent)
    q_complete = all(value is not None for value in values)
    complete = q_complete and q0 is not None
    labels = [eligibility(row, parent) for row in rows]
    scored_count = sum(value is not None for value in values)
    count = len(rows)
    observed = complete and count > 0
    repairs = [
        (row.get("profile") or {}).get("paired_task_differences", {}).get("V1_target_repaired")
        for row in rows
    ]
    legal_count = sum(row["status"] == "SCORED" for row in rows)
    invalid_count = sum(row["status"] == "INVALID_NATIVE_PROPOSAL" for row in rows)
    proved_invalid_terminal = (
        terminal_reason
        == "Native candidate exposes duplicate tool names rejected by the official API"
        and count
        and all(
            row["status"] == "INVALID_NATIVE_PROPOSAL" and row.get("execution_failure")
            for row in rows
        )
    )
    return {
        "state": (
            "MEASURED"
            if observed
            else "MEASURED_FAILURE"
            if proved_invalid_terminal
            else "EVIDENCE_MISSING"
        )
        if count
        else ("NOT_TRIGGERED" if terminal_reason else "EVIDENCE_MISSING"),
        "reason": terminal_reason,
        "boundary": boundary,
        "Q_parent": q0,
        "generated_count": count,
        "scored_count": scored_count,
        "valid_count": legal_count,
        "valid_candidate_rate": legal_count / count
        if count and legal_count + invalid_count == count
        else None,
        "scoring_coverage": scored_count / count if count else None,
        "J12_mean_utility": mean(values) if observed else None,
        "median_utility": median(values) if observed else None,
        "J12_best_utility": max(values) if observed else None,
        "J12_mean_gain": mean(values) - q0 if observed else None,
        "J12_best_gain": max(values) - q0 if observed else None,
        "effective_proposal_rate": sum(row["eligible"] for row in labels) / count
        if observed and all(row["eligible"] is not None for row in labels)
        else None,
        "harmful_proposal_rate": sum(
            value < q0 - EPSILON or label.get("V4_noninferior") is False
            for value, label in zip(values, labels, strict=True)
        )
        / count
        if observed and all(row["eligible"] is not None for row in labels)
        else None,
        "target_repair_rate": sum(repairs) / count
        if count and all(type(v) is bool for v in repairs)
        else None,
    }


def selection(rows, parent, selected, before_gate, terminal_reason):
    q = {row["candidate_id"]: utility(row.get("profile")) for row in rows}
    q[PARENT] = utility(parent)
    result = {
        "S3_A_final_choice": None,
        "S3_A_selector_only": None,
        "candidate_count": len(rows),
        "final_choice": selected,
        "selection_before_gate": before_gate,
        "best_set": [],
        "selected_Q": q.get(selected),
        "best_Q": None,
        "regret": None,
    }
    if terminal_reason and (selected is None or not rows and selected == PARENT):
        return result | {"state": "NOT_TRIGGERED", "reason": terminal_reason}
    if not rows or selected not in q or None in q.values():
        return result | {
            "state": "EVIDENCE_MISSING",
            "reason": "incomplete_pool_or_native_selection",
        }
    best = max(q.values())
    ties = sorted(key for key, value in q.items() if abs(value - best) <= EPSILON)
    return result | {
        "state": "MEASURED",
        "best_set": ties,
        "best_Q": best,
        "regret": best - q[selected],
        "S3_A_final_choice": int(selected in ties),
        "S3_A_selector_only": int(before_gate in ties) if before_gate in q else None,
    }
