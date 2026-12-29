"""Recompute v3.1 utility from numeric official slots and typed target evidence."""

from statistics import mean

PRETARGET = "OTHER_FAILURE_BEFORE_TARGET"
REPEATED = "TARGET_FAILURE_REPEATED"

WEIGHTS = {
    "far": 0.20,
    "frc": 0.10,
    "task_gain": 0.20,
    "similar_gain": 0.15,
    "cross_context_gain": 0.15,
    "retention": 0.10,
    "regression": 0.10,
}
FORMULA_VERSION = "seven-dimension-utility-v3.1"


def clamp(value):
    return max(0.0, min(1.0, value))


def non_regression(delta, margin=0.05):
    # 0.95 - 1.0 is just below -0.05 in binary floating point.
    return delta >= -margin - 1e-12


def profile(parent, child, groups, parent_v1, child_v1, *, margin=0.05):
    if set(parent) != set(child):
        raise ValueError("Candidate and Parent have different official slots")
    differences = {
        task: child[task] - baseline
        for task, baseline in parent.items()
        if baseline is not None and child[task] is not None
    }

    def average(role):
        requested = groups.get(role, [])
        return (
            mean(differences[task] for task in requested)
            if requested and set(requested) <= differences.keys()
            else None
        )

    identifiable = parent_v1.get("outcome") in {REPEATED, "target_failure_repeated"}
    valid = identifiable and child_v1.get("valid_far_test") is True
    failure = identifiable and child_v1.get("outcome") == PRETARGET
    clean = groups.get("clean", [])
    paired_clean = clean and set(clean) <= differences.keys()
    denominator = mean(parent[task] for task in clean) if paired_clean else 0
    zero_baseline = paired_clean and denominator == 0 and all(parent[task] == 0 for task in clean)
    retention = (
        mean(child[task] for task in clean) / denominator
        if denominator > 0
        else float(all(non_regression(differences[task], margin) for task in clean))
        if zero_baseline
        else None
    )
    repeat_count = child_v1.get("repeat_count") if valid else None
    raw = {
        "far": 0.0 if failure else float(child_v1["avoided"]) if valid else None,
        "frc": repeat_count,
        "task_gain": average("general"),
        "similar_gain": average("similar"),
        "cross_context_gain": average("cross"),
        "retention": retention,
        "regression": mean(not non_regression(differences[task], margin) for task in clean) if paired_clean else None,
    }
    normalized = raw.copy()
    for key in ("task_gain", "similar_gain", "cross_context_gain"):
        normalized[key] = clamp((raw[key] + 1) / 2) if raw[key] is not None else None
    normalized["frc"] = (
        0.0 if failure else 1 / (1 + repeat_count) if repeat_count is not None else None
    )
    normalized["retention"] = clamp(raw["retention"]) if raw["retention"] is not None else None
    normalized["regression"] = 1 - raw["regression"] if raw["regression"] is not None else None
    available = {key: value for key, value in normalized.items() if value is not None}
    weight = sum(WEIGHTS[key] for key in available)
    missing = [key for key in WEIGHTS if key not in available]
    score = (
        sum(WEIGHTS[key] * value for key, value in available.items()) / weight if weight else None
    )
    return {
        "formula_version": FORMULA_VERSION + "-v4-zero-baseline"
        if zero_baseline
        else FORMULA_VERSION,
        **({"retention_basis": "paired_noninferiority_at_zero"} if zero_baseline else {}),
        "raw": raw,
        "normalized": normalized,
        "paired_task_differences": differences
        | {"V1_target_repaired": child_v1.get("avoided") if valid or failure else None},
        "V1_difference_identifiable": identifiable,
        "observed_weight": weight,
        "missing_dimensions": missing,
        "Q": None if missing else score,
        "partial_utility": score,
        "partial_utility_is_not_full_Q": bool(missing),
        "target_credit": "NO_TARGET_OPPORTUNITY" if failure else child_v1.get("outcome"),
    }
