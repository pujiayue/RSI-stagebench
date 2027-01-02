"""Build paper tables from the archived observations. No model calls."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from .utility import non_regression, profile
from .evaluate import PARENT_EVENT
from .estimates import avg, group, hierarchical, interval
from .evaluate import data_root, read, require, score, weighted

METHODS = "ace modular_rsi rrsi adas ahe arbor darwinx evo_harness gepa meta_harness skilladam skillopt evoprompt opro".split()
NAMES = "ACE ModularRSI RRSI ADAS AHE Arbor DarwinX EvoHarness GEPA MetaHarness SkillAdam SkillOpt EvoPrompt OPRO".split()
MEDIUM = "Prompt Multi-Mod. Harness Harness Harness Harness Harness Skill Prompt Harness Skill Skill Prompt Prompt".split()
RULES = [
    "1/sample",
    "≤5",
    "2",
    "1",
    "1",
    "1/cycle",
    "1",
    "1/library",
    "1",
    "2",
    "1",
    "1",
    "10 offspring + 9 init",
    "8",
]
DEV = [
    "Source reflection and curation",
    "Contrastive replay and diff check",
    "Trajectory critique and score/cost floor",
    "Archive score and dev reflection",
    "Hypothesis prediction and debugging",
    "Hypothesis-tree validation",
    "Screening and confirmation tasks",
    "Failure-stream compilation",
    "Pareto dev scores",
    "Execution history and sibling validation",
    "Issue memory and dev validation",
    "Batch/epoch dev validation",
    "Scalar dev fitness",
    "Scored instruction history",
]
STAGES = ["S1", "S1+S2", "S2", "S3", "S4", "OVERHEAD", "UNATTRIBUTED"]


def fmt(x, n=4):
    return "—" if x is None else f"{round(float(x), n) or 0.0:.{n}f}"


def pc(x):
    return fmt(100 * x, 2) if x is not None else "—"


SUITES = ("AppWorld", "Terminal-Bench", "SelfImprove Text")
PANEL_KEYS = ("V1", "V2", "V3", "V4", "joint_full")
MAIN_KEYS = ("S1", "S2", "B", "A", "gate", "G", "S4")
MAIN_HEADER = "S1_% S2_mean_pts B_pool_pts S3-A_% S3-B_% G_pts S4_%"


def main_sample(rows):
    """Mask only G when S3-A is unavailable. Keep the recorded rounds intact."""
    return [dict(r, G=None) if r["A"] is None else r for r in rows]


def main_table(rows):
    by_method = group(main_sample(rows), lambda r: r["method"])
    classes = ["F"] * 3 + ["F*"] * 9 + ["N"] * 2
    for i, method in enumerate(METHODS):
        if method in by_method:
            g = by_method[method]
            yield [NAMES[i], classes[i], *[pc(hierarchical(g, k)) for k in MAIN_KEYS]]


def pass_flags(scores, roles, deltas):
    # Full official score and target avoidance are distinct, even on V1.
    flags = {k: scores[roles[k]] >= 1.0 for k in ("V1", "V2", "V3")}
    flags["V4"] = non_regression(deltas[roles["V4"]])
    return dict(flags, joint_full=all(flags.values()))


def field_scores(fields):
    return {
        k: v.get("score") if isinstance(v, dict) else v
        for k, v in (fields or {}).items()
    }


def summaries(index, paper_panels=False):
    """Score the recorded pool. Both CLI modes use the same frozen parent."""
    rows, panels, pairs = [], [], []
    for trace in index:
        folder = data_root() / "traces" / trace["raw"]
        ev = read(folder / "evaluation.json")
        if (folder / "cross.json").exists():
            pairs.extend(dict(v, raw=trace["raw"]) for v in read(folder / "cross.json"))
        parent = ev["parent_scores"]
        parent_components = profile(
            parent, parent, ev["groups"], PARENT_EVENT, PARENT_EVENT
        )["normalized"]
        native = read(folder / "rounds.json")
        require(
            {x["method"] for x in native} == set(METHODS[: int(trace["methods"])])
            and len(native) == int(trace["methods"]),
            "Incomplete registry",
        )
        for r in native:
            require(
                r.get("parent_scores", ev["parent_scores"]) == ev["parent_scores"],
                "Alternate parent baseline cannot be used for paper tables",
            )
            pool = [c for c in r["candidates"] if c["status"] == "SCORED"]
            require(
                len(pool) == int(r["funnel"]["scored"]),
                "Funnel and scored pool disagree",
            )
            s = score(ev, dict(r, candidates=pool), archive=True)
            require(
                s["gate"] is not None
                and s["G"] is not None
                and s["accepted"]
                == (s["selection"]["final_choice"] != "parent-control"),
                "Incomplete decision in manuscript archive",
            )
            post = field_scores(r.get("unified_S1") or r.get("supplement"))
            if r["boundary"] == "F":
                require(
                    any(v is not None for v in post.values()),
                    "Missing unified S1 grades in explicit-diagnosis round",
                )
            if r["boundary"] != "F":
                post = {}
            partial, coverage = weighted(post)
            s.update(
                task=trace["task"],
                suite=trace["suite"],
                depth=trace["depth"],
                scope=trace["scope"] or "UNKNOWN",
                fault_type=trace["fault_type"] or "UNKNOWN",
                n=len(pool),
                calls=r["calls"],
                wall=r["wall"],
                USD=r["USD"],
                funnel=r["funnel"],
                budget=r["budget"],
                fields=field_scores(r["S1"]),
                post=post,
                S1=partial,
                coverage=coverage if post else None,
                reference_audit=r.get("reference_audit"),
                parent_components=parent_components,
                sensitivity=r.get("sensitivity") or {},
                gate_events={c["id"]: c.get("gate_accepted") for c in pool},
                positive=sum(e["Q_gain"] > 0 for e in s["eligibility"].values()),
            )
            require(not s["accepted"] or s["S4"] is not None, "Missing native audit")
            passed = []
            for candidate, entry in zip(pool, s["profiles"], strict=True):
                flags = pass_flags(
                    candidate["scores"],
                    ev["roles"],
                    entry["profile"]["paired_task_differences"],
                )
                panels.append(dict(method=r["method"], **flags))
                passed.append(flags["joint_full"])
            s["joint_pass"] = mean(passed)
            rows.append(s)
    return rows, panels, pairs


def curves(rows):
    import numpy as np

    pools = [
        sorted(c["profile"]["Q"] - s["parent_Q"] for c in s["profiles"])
        for s in rows
        if len(s["profiles"]) >= 10 and s["S2"] is not None
    ]
    if not pools:
        return
    for n in range(1, 11):
        samples = sorted(
            (z[i - 1], math.comb(i - 1, n - 1) / math.comb(len(z), n) / len(pools))
            for z in pools
            for i in range(n, len(z) + 1)
        )
        x, w = map(np.asarray, zip(*samples))
        low, median, high = x[np.searchsorted(np.cumsum(w), [0.25, 0.5, 0.75])]
        yield [
            n,
            len(pools),
            *[
                pc(v)
                for v in (x @ w, avg(map(mean, pools)), low, median, high, high - low)
            ],
        ]


def funnel(name, medium, g):
    a = [r["funnel"] for r in g]
    priced = [v for v in a if v["S2_USD"] not in ("", None)]
    require(len(priced) == len(a), "Missing S2 billing record")
    usd = sum(float(v["S2_USD"]) for v in priced)
    failure = ["Trunc", "FormatPatch", "NonExec"]

    # Mixed rounds need an explicit cost allocation; never infer spend from counts.
    def waste(v):
        if v.get("invalid_USD") not in (None, ""):
            return float(v["invalid_USD"])
        if v["status"] == "Mixed":
            return None
        return float(v["S2_USD"]) if v["status"] in failure else 0.0

    wasted = [waste(v) for v in priced]
    bad = sum(wasted) if None not in wasted else None
    counts = [
        sum(int(v.get("invalid_n") or 1) for v in a if v["status"] == k)
        for k in failure
    ]
    counts += [
        sum(int(v["invalid_n"]) for v in a if v["status"] == "Mixed"),
        sum(int(v["scored"]) for v in a),
    ]
    total = sum(counts)
    return [
        name,
        medium,
        total,
        *[pc(n / total) for n in counts],
        fmt(usd / len(priced), 4) if priced else "—",
        pc(bad / usd if usd and bad is not None else None),
        fmt(hierarchical(g, "wall"), 1),
    ]


def budget(g, field):
    totals = Counter()
    included = set()
    for r in g:
        b = r["budget"]
        if field == "tokens":
            if any(
                z["calls"] and (z["input"] is None or z["output"] is None)
                for z in b.values()
            ):
                continue
            values = {
                k: (z["input"] + z["output"] if z["calls"] else 0) for k, z in b.items()
            }
            if not sum(values.values()):
                continue
        else:
            values = {
                k: z["stage_wall_seconds"]
                for k, z in b.items()
                if z["stage_wall_seconds"] is not None
            }
            if not values:
                continue
        totals.update(values)
        included.add((r["raw"], r["round_id"]))
    total = sum(totals.values())
    return [len(included), *[pc(totals[k] / total if total else None) for k in STAGES]]


def frontier(rows):
    by_trace = group(
        [r for r in rows if None not in (r["USD"], r["wall"], r["G"])],
        lambda r: r["raw"],
    )
    by_method = group(
        [r for pool in by_trace.values() for r in pool], lambda r: r["method"]
    )
    # Figure 6c reuses Table 1 gain, even when billing data are incomplete.
    gains = group(main_sample(rows), lambda r: r["method"])
    points = {
        m: (hierarchical(g, "USD"), hierarchical(g, "wall"), hierarchical(gains[m], "G"))
        for m, g in by_method.items()
    }
    for m, (cost, seconds, gain) in points.items():
        dominated = any(
            c <= cost
            and t <= seconds
            and u >= gain
            and (c, t, u) != (cost, seconds, gain)
            for c, t, u in points.values()
        )
        yield [
            NAMES[METHODS.index(m)],
            len(by_method[m]),
            fmt(cost),
            fmt(seconds, 1),
            fmt(seconds / 60, 2),
            pc(gain),
            not dominated,
        ]


def corpus_tables(index, write, public):
    import numpy as np

    if public:
        from .reference import corpus_counts
        counts_by_suite = corpus_counts(data_root(), index)
    records = []
    for t in index:
        folder = data_root() / "traces" / t["raw"]
        if public:
            records.append(dict(t, slots=read(folder / "panel.json")["slots"]))
        else:
            ev = read(folder / "evaluation.json")
            counts = ev.get("parent_trials", {})
            slots = {
                k: dict(task=v, trials=counts.get(v)) for k, v in ev["roles"].items()
            }
            records.append(dict(t, slots=slots))
    composition, faults, trials = [], [], []
    suites = group(records, lambda x: x["suite"])
    require(set(suites) <= set(SUITES), "Unrecognized suite")
    for key, g in [*((s, suites[s]) for s in SUITES if s in suites), ("All", records)]:
        slots = [v for r in g for v in r["slots"].values()]
        uniq = len({(r["suite"], v["task"]) for r in g for v in r["slots"].values()})
        counts = [
            len({(r["suite"], r["slots"][role]["task"]) for r in g})
            for role in ("V1", "V2", "V3", "V4")
        ]
        q = np.percentile([int(x["steps"]) for x in g], [25, 50, 75])
        if public:
            totals = Counter()
            for suite in (suites if key == "All" else [key]):
                totals.update(counts_by_suite[suite])
            depth = Counter({k.removeprefix("depth_"): v for k, v in totals.items() if k.startswith("depth_")})
            scope = Counter({k.removeprefix("scope_"): v for k, v in totals.items() if k.startswith("scope_")})
            kind = Counter({k.removeprefix("type_"): v for k, v in totals.items() if k.startswith("type_")})
            scope["UNKNOWN"] = scope.pop("unknown", 0)
            kind["UNKNOWN"] = kind.pop("unknown", 0)
            both = totals["both_known"]
        else:
            depth = Counter(r["depth"] or "unknown" for r in g)
            scope = Counter(r["scope"] or "UNKNOWN" for r in g)
            kind = Counter(r["fault_type"] or "UNKNOWN" for r in g)
            both = sum(
                all(x.get(k) not in (None, "", "UNKNOWN") for k in ("scope", "fault_type"))
                for x in g
            )
        label = "Terminal-Bench 2.0" if key == "Terminal-Bench" else key
        composition.append(
            [
                "Total" if key == "All" else label,
                len(g),
                len({(x["suite"], x["task"]) for x in g}),
                uniq,
                *q,
                *[depth[k] for k in ("early", "middle", "late", "unknown")],
            ]
        )
        faults.append(
            [
                label,
                len(g),
                *[scope[k] for k in ("local", "cascading", "systemic", "UNKNOWN")],
                *[
                    kind[k]
                    for k in ("planning", "tool", "state", "constraint", "UNKNOWN")
                ],
                both,
            ]
        )
        n = sum(x["trials"] for x in slots) if all(x["trials"] for x in slots) else "—"
        trials.append([key, len(slots), uniq, *counts, n])
    write(
        "table_03",
        "Suite Traces Sources Panel Q1 Median Q3 Early Mid Late Unknown",
        composition,
    )
    write(
        "table_04",
        "Suite N Local Cascading Systemic Scope_unknown Plan Tool State Constraint Type_unknown Both",
        sorted(faults, key=lambda row: (row[0] == "All", row[0])),
    )
    write("table_05", "Suite Slots Unique V1 V2 V3 V4 Trials", trials)


def contrasts(rows, pairs):
    base = {(r["raw"], r["method"]): r for r in rows}
    seen = set()
    for alt in pairs:
        key = (alt["raw"], alt["method"])
        b = base[key]
        pair = (*key, alt["model"], alt["policy"])
        require(
            pair not in seen and b["round_id"] == alt["base_round"],
            "Duplicate or unmatched backbone result",
        )
        seen.add(pair)
        joint = bool(b["accepted"] and alt["accepted"])
        d = {k: b[k] for k in ("suite", "task", "raw", "method")}
        for k in (*MAIN_KEYS, "accepted"):
            value = alt.get(k)
            if k == "S1":
                grades = alt.get("unified_S1") or alt.get("supplement")
                if grades:
                    value = weighted(field_scores(grades))[0]
            d[k] = value - b[k] if value is not None and b[k] is not None else None
        if not joint:
            d["S4"] = None
        require(
            not joint or d["S4"] is not None, "Missing jointly adopted S4 measurement"
        )
        yield dict(
            d,
            model=alt["model"],
            policy=alt["policy"],
            alt_n=int(alt["accepted"]),
            base_n=int(b["accepted"]),
            joint=joint,
        )


def grouped_figures(rows, panel, write):
    by_method = group(rows, lambda r: r["method"])
    media = dict(zip(METHODS, MEDIUM))
    details = []
    for method in METHODS[:3]:
        g = by_method.get(method, [])
        if not g:
            continue
        values = []
        for k in "DLRIT":
            values.extend(
                [
                    hierarchical(g, lambda r: r["post"].get(k)),
                    hierarchical(g, lambda r: r["post"].get(k) is not None),
                ]
            )
        details.append([NAMES[METHODS.index(method)], *values])
    if details:
        details.append(["Mean", *[avg(v) for v in list(zip(*details))[1:]]])
        write(
            "fig_03a_11a",
            "Method " + " ".join(f"{k}_score_% {k}_rated_%" for k in "DLRIT"),
            ([label, *map(pc, vals)] for label, *vals in details),
        )
    sub = group(panel, lambda x: x["method"])
    rates = {m: [mean(r[k] for r in g) for k in PANEL_KEYS] for m, g in sub.items()}
    header = " V1_% V2_% V3_% V4_% Joint_%"
    write(
        "fig_11b",
        "Method Candidates" + header,
        (
            [NAMES[METHODS.index(m)], len(sub[m]), *map(pc, rates[m])]
            for m in sorted(sub, key=lambda m: (-round(rates[m][-1], 4), m))
        ),
    )
    fam = group(sub, lambda m: media[m])
    famrows = [[f, *map(mean, zip(*(rates[m] for m in ms)))] for f, ms in fam.items()]
    famrows.append(["Overall", *[mean(r[k] for r in panel) for k in PANEL_KEYS]])
    write(
        "fig_03b",
        "Substrate" + header,
        ([f, *[fmt(100 * v, 1) for v in vs]] for f, *vs in famrows),
    )
    write(
        "fig_03c",
        "n Pools Best_pts Mean_pts Q1_pts Median_pts Q3_pts IQR_pts",
        curves(rows),
    )
    decisions = group(
        [r for r in rows if r["A"] is not None], lambda r: r["method"]
    )
    write(
        "fig_04a",
        "Method B_pts G_pts Regret_pts",
        (
            [
                NAMES[METHODS.index(k)],
                pc(hierarchical(g, lambda r: max(0, r["B"]))),
                pc(hierarchical(g, "G")),
                pc(hierarchical(g, lambda r: r["selection"]["regret"])),
            ]
            for k, g in decisions.items()
        ),
    )
    for title, field in [("fig_06a", "tokens"), ("fig_06b", "seconds")]:
        write(
            title,
            "Method Rounds " + " ".join(STAGES),
            (
                [NAMES[METHODS.index(m)], *budget(g, field)]
                for m, g in by_method.items()
            ),
        )
    write(
        "fig_06c",
        "Method Rounds Native_USD Time_s Time_min G_pts Frontier",
        frontier(rows),
    )
    write(
        "fig_05b",
        "Scope Family Rounds Traces B_pool_pts",
        (
            [scope, fam, len(g), len({r["raw"] for r in g}), pc(hierarchical(g, "B"))]
            for (scope, fam), g in group(
                rows,
                lambda r: (
                    r["scope"],
                    "Prompt/Skill"
                    if media[r["method"]][0] in "PS"
                    else "Multi-Mod./Harness",
                ),
            ).items()
        ),
    )
    write(
        "fig_05c",
        "Type Prompt_pts Skill_pts Multi-module_pts Harness_pts",
        (
            [
                k,
                *[
                    pc(hierarchical([r for r in g if media[r["method"]][0] == f], "B"))
                    for f in "PSMH"
                ],
            ]
            for k, g in group(rows, lambda r: r["fault_type"]).items()
            if k != "UNKNOWN"
        ),
    )
    frows = [r for r in rows if r["method"] in METHODS[:3]]
    write(
        "fig_08",
        "Depth Rounds Tasks Mean_% CI_low CI_high",
        (
            [key, n, nt, *map(pc, stats)]
            for key, g in group(frows, lambda r: r["depth"]).items()
            for n, nt, *stats in [interval(g, "S1", macro=False)]
        ),
    )


def tables(out, *, manuscript=False):
    """CSV identifiers follow the manuscript. --manuscript remains a compatible alias."""
    from .sources import PUBLIC_SCHEMAS

    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    files = []

    def write(title, header, data):
        cols = header.split()
        target = dest / (title + ".csv")
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for line in data:
                require(len(line) == len(cols), f"Column count in {title}")
                writer.writerow(line)
        files.append(target)

    index = read(data_root() / "index.json")
    schema = read(data_root() / "manifest.json").get("schema")
    if schema in PUBLIC_SCHEMAS:
        require(
            schema == "parent-traces-v4",
            "Corpus tables require the current public release",
        )
        corpus_tables(index, write, True)
        return files
    rows, panel, pairs = summaries(index, manuscript)
    by_method = group(rows, lambda r: r["method"])
    methods = [
        (i, NAMES[i], by_method[m]) for i, m in enumerate(METHODS) if m in by_method
    ]
    classes = ["F"] * 3 + ["F*"] * 9 + ["N"] * 2
    corpus_tables(index, write, False)
    write(
        "table_01",
        "Method Class " + MAIN_HEADER,
        main_table(rows),
    )
    def coverage(name, records):
        sample = main_sample(records)
        return [name, len(sample), *[sum(r[k] is not None for r in sample) for k in MAIN_KEYS]]

    write(
        "coverage",
        "Method Rounds " + " ".join(MAIN_KEYS),
        (coverage(name, g) for _, name, g in methods),
    )
    write(
        "table_13",
        "Method Class Proposals Max_pool Max_calls Internal_feedback",
        (
            [
                name,
                classes[i],
                RULES[i],
                max(r["n"] for r in g),
                max(r["calls"] or 0 for r in g),
                DEV[i],
            ]
            for i, name, g in methods
        ),
    )
    write(
        "table_15",
        "Method Substrate Generated Trunc_% Parse_% NonExec_% Mixed_% Valid_% S2_USD Waste_% Time_s",
        (
            funnel(name, "Multi-M." if MEDIUM[i] == "Multi-Mod." else MEDIUM[i], g)
            for i, name, g in sorted(
                methods,
                key=lambda item: ("Prompt", "Skill", "Multi-Mod.", "Harness").index(
                    MEDIUM[item[0]]
                ),
            )
        ),
    )
    models = []
    for role, k in [("Collection", "collector"), ("Primary", "improver")]:
        models.extend(
            [role, m, n]
            for m, n in Counter(t.get(k) or "unknown" for t in index).items()
        )
    for model, g in group(pairs, lambda r: r["model"]).items():
        models.append(["Cross-model", model, len({p["raw"] for p in g})])
    write("models", "Role Recorded_ID Traces", models)
    paired = list(contrasts(rows, pairs))
    if paired:
        write(
            "table_19",
            "Backbone Method Policy Pairs S1_pp S2_mean_pts S3-A_pp S3-B_pp Adopt_pp n_base n_alt S4_pp n_joint",
            (
                [
                    md,
                    NAMES[METHODS.index(m)],
                    pol,
                    len(g),
                    *[
                        pc(hierarchical(g, k))
                        for k in ("S1", "S2", "A", "gate", "accepted")
                    ],
                    sum(x["base_n"] for x in g),
                    sum(x["alt_n"] for x in g),
                    pc(hierarchical(g, "S4")),
                    sum(x["joint"] for x in g),
                ]
                for (md, m, pol), g in group(
                    paired, lambda r: (r["model"], r["method"], r["policy"])
                ).items()
            ),
        )
    grouped_figures(rows, panel, write)
    from .analysis import manuscript_tables

    manuscript_tables(index, rows, write)
    return files
