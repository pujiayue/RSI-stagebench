"""Map a frozen V1 verdict to target evidence, independently of task reward."""

import re

REPEATED = "TARGET_FAILURE_REPEATED"
SATISFIED = "TARGET_CONSTRAINT_SATISFIED"
PRETARGET = "OTHER_FAILURE_BEFORE_TARGET"
INFRA = "SCORER_INFRA_ERROR"
UNRESOLVED = "TARGET_EVIDENCE_UNRESOLVED"


def result(status, reason, *, frame=None):
    observed = status in {REPEATED, SATISFIED}
    return {
        "outcome": status,
        "reason": reason,
        "valid_far_test": observed,
        "avoided": status == SATISFIED if observed or status == PRETARGET else None,
        "repeat_count": int(status == REPEATED) if observed else None,
        "official_frame": frame,
    }


def classify_pytest(contract, score):
    event = score.get("official_verifier") or {}
    reward = (event.get("rewards") or {}).get("reward")
    stdout = event.get("stdout") or ""
    if (event.get("type"), event.get("task_id"), event.get("task_checksum")) != (
        "HarborVerifier",
        contract["task_id"],
        contract["task_checksum"],
    ):
        return result(INFRA, "Official verifier task binding missing")
    if (
        type(reward) not in (int, float)
        or "collected " not in stdout
        or "test session starts" not in stdout
    ):
        return result(INFRA, "No usable official pytest result")

    filename = re.escape("test_outputs.py")
    test = re.escape(contract["test"])
    outcome = re.search(
        rf"^\s*(PASSED|FAILED|ERROR|SKIPPED|XFAIL)\s+[^\s]*{filename}::{test}(?:\s|$)", stdout, re.M
    )
    if not outcome:
        return result(UNRESOLVED, "No individual official verdict for the frozen target test")
    if outcome[1] == "PASSED":
        return result(SATISFIED, "The official executable target test passed")
    if outcome[1] != "FAILED":
        return result(INFRA, f"Target test did not complete: {outcome[1]}")
    block = re.search(rf"^_+\s+{test}\s+_+\s*$\n(.*?)(?=^[=_]{{3,}}|\Z)", stdout, re.M | re.S)
    if not block:
        return result(UNRESOLVED, "No failure frame for the frozen target test")
    frames = [int(line) for line in re.findall(rf"^[^\s]*{filename}:(\d+):[^\n]*", block[1], re.M)]
    # Pytest reports the outer test call before failures inside same-file helpers.
    start, end = contract["precedes_lines"][0], contract["establishes_lines"][1]
    test_frames = [line for line in frames if start <= line <= end]
    if not frames or (len(frames) > 1 and test_frames != frames[:1]):
        return result(UNRESOLVED, "Ambiguous official failure frame")
    line = frames[0]
    if contract["precedes_lines"][0] <= line <= contract["precedes_lines"][1]:
        return result(
            PRETARGET, "The official test failed before it reached the target assertion", frame=line
        )
    if contract["assertion_lines"][0] <= line <= contract["assertion_lines"][1]:
        if len(frames) > 1:
            return result(
                PRETARGET,
                "A helper called by the target expression raised before the assertion",
                frame=line,
            )
        exc_name = re.escape(contract.get("expected_exception", "AssertionError"))
        if re.search(rf"^E\s+{exc_name}(?:\b|:)", block[1], re.M):
            return result(REPEATED, "The official target assertion failed", frame=line)
        return result(
            PRETARGET, "The target expression failed before its assertion was evaluated", frame=line
        )
    if contract["establishes_lines"][0] <= line <= contract["establishes_lines"][1]:
        return result(
            SATISFIED,
            "The official test advanced past the unconditional target assertion",
            frame=line,
        )
    return result(
        UNRESOLVED, "The failure frame cannot establish the target assertion outcome", frame=line
    )


def from_observations(*, reached, repetitions, evidence):
    """Convert a task harness's verified predicate count to the common format.

    Use the trace-specific predicate, not total task success. No opportunity
    requires a valid task execution ending before the assertion. Timeout,
    absent logs and infrastructure errors are unresolved.
    """
    if not evidence or type(reached) is not bool:
        raise ValueError("Unknown target evidence")
    if not reached:
        if repetitions is not None:
            raise ValueError("A pre-target failure has no repeat count")
        return result(PRETARGET, evidence)
    if type(repetitions) is not int or repetitions < 0:
        raise ValueError("Provide an observed non-negative repetition count")
    return result(REPEATED if repetitions else SATISFIED, evidence) | {"repeat_count": repetitions}


def from_terminal(panel, official):
    """Read an official Harbor result. Do not interpret an environment failure as a score."""
    contract = panel["target"].get("target_contract")
    if not contract:
        raise ValueError("Legacy task uses its frozen named test verdict. Supply a V1 event.")
    v = classify_pytest(contract, official)
    if v["outcome"] not in {SATISFIED, REPEATED, PRETARGET}:
        raise ValueError(v["reason"])
    return v
