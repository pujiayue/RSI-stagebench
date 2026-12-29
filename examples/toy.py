"""Self-contained fictional formatting task, native adapter and offline test doubles."""
import json
import sys
from pathlib import Path

from stagebench.adapter import adoption, digest


def create(folder):
    folder = Path(folder)
    roles = dict(V1="two", V2="five", V3="zero", V4="twelve")
    parent = dict(id="toy-parent", format="decimal")
    source = dict(raw="toy", parent=parent["id"], task_id="two",
                  instruction="Print 2 using exactly two digits.", output="2")
    panel = dict(raw="toy", parent=parent["id"], roles=roles,
                 parent_scores=dict(two=0, five=0, zero=0, twelve=1),
                 parent_trials={t: 1 for t in roles.values()},
                 groups=dict(general=list(roles.values()), similar=["five"],
                             cross=["zero"], clean=["twelve"]),
                 reference=dict(D=True, L="output", R=None, I="too short", T="pad"),
                 target=dict(width=2))
    index = [dict(raw="toy", suite="synthetic", task="two", methods=0, parent=parent["id"])]
    for name, value in [("index", index), ("parents/toy-parent", parent),
                        ("traces/toy/source", source), ("traces/toy/evaluation", panel)]:
        path = folder / (name + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(value, f)


def update(source, parent):
    assert "reference" not in source and "roles" not in source
    assert source["parent"] == parent["id"]
    # Deliberately ineffective but correctly installed change.
    edits = {"formatter.txt": "strip whitespace"}
    candidate = dict(id="edit", snapshot=digest(edits), status="PROPOSED", edits=edits)
    decision = dict(choice="edit", snapshot=candidate["snapshot"], native_accepted=True)
    row = dict(raw=source["raw"], parent=parent["id"], method="toy", boundary="F",
               round_id="one", diagnosis="The output is too short. Pad it.",
               candidates=[candidate], decision=decision)
    event = dict(action="ADOPT", candidate=candidate, parent=parent["id"])
    decision["adoption"] = adoption(row, event["action"], digest(event))
    return row


def measure(parent, candidate, role, task_id, evaluation):
    number = dict(two=2, five=5, zero=0, twelve=12)[task_id]
    assert candidate["edits"]["formatter.txt"] == "strip whitespace"
    actual = str(number).strip()
    ok = actual == str(number).zfill(evaluation["target"]["width"])
    return dict(raw=evaluation["raw"], snapshot=candidate["snapshot"], task=task_id,
                evidence=[digest([task_id, actual])], rewards=[int(ok)],
                v1=dict(outcome="TARGET_FAILURE_REPEATED", avoided=False, repeat_count=1)
                if role == "V1" else None)


def judge(stage, system, payload):
    # Fixed test outputs are only for the synthetic adapter.
    if stage == "S1":
        return {k: dict(state="MEASURED", score=1, quote=payload["native_diagnosis"],
                        reason="Synthetic test rating") if value is not None else
                dict(state="REFERENCE_UNKNOWN", score=None, quote=None, reason="No reference")
                for k, value in payload["reference_fields"].items()}
    assert stage == "S4" and payload["candidate"]["snapshot"] == payload["adoption"]["snapshot"]
    return {k: dict(score=1, reason="Synthetic test rating", evidence=["formatter.txt"])
            for k in payload["rubric"]}


if __name__ == "__main__":
    create(sys.argv[1])
