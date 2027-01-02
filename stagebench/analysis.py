"""Analysis utilities for user-supplied archives. Numeric filenames are legacy identifiers."""

import csv
import itertools
from math import sqrt
from pathlib import Path

from .audit import RUBRIC
from .evaluate import data_root, read, require
from .estimates import (
    avg,
    group,
    hierarchical,
    interval,
    bootstrap,
    RECIPE_DRAWS,
    POOLED_RECIPE_DRAWS,
    REGRESSION_DRAWS,
    SEED,
)
from .paper import (
    METHODS,
    MEDIUM,
    NAMES,
    MAIN_KEYS,
    MAIN_HEADER,
    pc,
    fmt,
    summaries,
    contrasts,
    main_sample,
)
from .selection import EPSILON, PARENT
import numpy as np
from statistics import mean


def save(out, name, rows):
    if not rows:
        return
    path = out / (name + ".csv")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def recipe_draws(rows, metric, pooled):
    # Appendix I reserves 100k draws for the full, single-stage G contrast.
    if pooled and metric == "G" and len(rows) == 300:
        arms = {"ace": "I1", "evo_harness": "I2", "modular_rsi": "I4"}
        pairs = {(r["raw"], r["method"]) for r in rows}
        if (len(pairs) == 300 and len({key for key, _ in pairs}) == 100
                and all(r["method"] in arms and r["arm"] == arms[r["method"]] for r in rows)):
            return POOLED_RECIPE_DRAWS
    return RECIPE_DRAWS


def estimate(subset, metric, *, recipe=False, **labels):
    opts = {}
    if recipe:
        pooled = labels.get("method") == "all" and labels.get("cohort") == "all"
        opts = dict(macro=False, draws=recipe_draws(subset, metric, pooled), stratified=False)
    n, tasks, point, lo, hi = interval(subset, metric, **opts)
    return dict(**labels, metric=metric, n=n, tasks=tasks, mean=point, lo=lo, hi=hi)


def tau_b(pairs):
    values = [
        ((x > a) - (x < a), (y > b) - (y < b))
        for (x, y), (a, b) in itertools.combinations(pairs, 2)
    ]
    scale = sqrt(sum(x * x for x, y in values) * sum(y * y for x, y in values))
    return sum(x * y for x, y in values) / scale if scale else None


def recipe_records(index):
    arms = []

    def numeric(record, key):
        x = record.get(key)
        return None if x in ("", None) else float(x)

    for t in index:
        folder = data_root() / "traces" / t["raw"]
        recipe = folder / "recipe.json"
        if recipe.exists():
            items = read(recipe)["arms"]
            controls = {r["method"]: r for r in items if r["arm"] == "N"}
            for r in items:
                if r["arm"] == "N":
                    continue
                c = controls[r["method"]]
                require(
                    c["parent"] == r["parent"]
                    and c["baseline_round"] == r["baseline_round"],
                    "Recipe control does not match",
                )
                x = dict(
                    suite=t["suite"],
                    task=t["task"],
                    raw=t["raw"],
                    arm=r["arm"],
                    method=r["method"],
                    primary=str(r["primary"]).lower() == "true",
                    cohort=r["cohort"],
                    order=r["pair_index"],
                )
                for k in ("G", "V4_loss", "full_per_round", "S4", "G_static"):
                    a, b = numeric(r, k), numeric(c, k)
                    x[k] = a - b if a is not None and b is not None else None
                x.update(native=numeric(c, "G"), intervened=numeric(r, "G"))
                arms.append(x)
    arms.sort(key=lambda r: r["order"])
    primary = [r for r in arms if r["primary"]]
    require(
        len(primary) == len({(r["raw"], r["method"]) for r in primary}),
        "Duplicate Recipe pairs",
    )
    require(all(x["G"] is not None for x in primary), "Incomplete primary Recipe pair")
    return arms, primary


def cohorts(rows):
    yield "available", rows
    complete = {
        k for k, g in group(rows, lambda r: r["raw"]).items() if len(g) == len(METHODS)
    }
    yield "matched14", [r for r in rows if r["raw"] in complete]
    yield "core12", [r for r in rows if r["method"] in METHODS[:-2]]


def ranking(rows):
    means = [
        (hierarchical(g, "B"), hierarchical(g, "G"))
        for g in group(rows, lambda r: r["method"]).values()
    ]
    return compare_ranks(means)


def compare_ranks(means):
    if not means:
        return None, None

    # Remove arithmetic noise from equivalent floating-point reductions.
    means = [(round(float(a), 12), round(float(b), 12)) for a, b in means]

    def rank(value, column):
        return sum(
            (other[column] > value[column]) + 0.5 * (other[column] == value[column])
            for other in means
        )

    return tau_b(means), max(abs(rank(x, 0) - rank(x, 1)) for x in means)


def decision(row, floor=0.0):
    """Fixed-pool S3-B counterfactuals. A veto cannot fix a wrong pick."""
    chosen = row["selection"]["final_choice"]
    eligible = {
        k
        for k, v in row["eligibility"].items()
        if v["eligible"] and v["Q_gain"] > floor + EPSILON
    }
    n = len(row["eligibility"])
    require(
        n > 0 and (chosen == PARENT or chosen in row["eligibility"]), "Missing decision"
    )
    retained = chosen == PARENT
    valid = int(not eligible if retained else chosen in eligible)
    veto = int(not retained and not eligible)
    if floor == 0:
        require(valid == row["gate"], "Inconsistent S3-B action")
    return dict(
        suite=row["suite"],
        task=row["task"],
        method=row["method"],
        n=n,
        valid_adopt=int(chosen in eligible),
        valid_retain=int(retained and not eligible),
        missed=int(retained and bool(eligible)),
        wrong=int(not retained and bool(eligible) and not valid),
        invalid=veto,
        bad=None if retained else 1 - valid,
        native=valid,
        parent=int(not eligible),
        oracle=valid + veto,
        random_edit=len(eligible) / n,
        random_parent=(len(eligible) + int(not eligible)) / (n + 1),
    )


OUTCOMES = ("valid_adopt", "valid_retain", "missed", "wrong", "invalid")
RATES = ("native", "parent", "invalid", "oracle", "random_edit", "random_parent")


def policies(data, macro):
    values = bootstrap(data, RATES, macro=macro)
    errors = 1 - values[:, 0]
    values[:, 2] = np.divide(
        values[:, 2], errors, out=np.full_like(errors, np.nan), where=errors > 1e-12
    )
    for v in values.T:
        if not np.isfinite(v[0]):
            yield "—"
        else:
            lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
            yield f"{pc(v[0])} [{pc(lo)}, {pc(hi)}]"


def matched_decisions(rows):
    """Match evaluable pools across all four edit targets before filtering S3-B."""
    targets = {m: t for m, t in zip(METHODS, MEDIUM, strict=True)
               if m not in {"evoprompt", "opro"}}
    guided = [r for r in rows if r["method"] in targets
              and r["B"] is not None and r["S2"] is not None]
    required = set(targets.values())
    covered = {key for key, members in group(guided, lambda r: r["raw"]).items()
               if {targets[r["method"]] for r in members} == required}
    return [r for r in guided if r["raw"] in covered and r["gate"] is not None]


def linked(rows, write):
    # Table 21 includes all methods with valid decision evidence.
    normal = [decision(r) for r in rows if r["gate"] is not None]

    mechanisms = dict(
        zip(
            NAMES,
            [
                "Greedy (off.)",
                "Hybrid",
                "Threshold",
                "Greedy",
                "Direct",
                "Threshold",
                "Thresh.+Greedy",
                "Direct",
                "Screen+Greedy",
                "Greedy",
                "Threshold",
                "Threshold",
                "Greedy",
                "Greedy",
            ],
        )
    )

    # Average unrounded method estimates after task and benchmark weighting.
    metrics = (*OUTCOMES, "native", "bad")
    estimates = {
        NAMES[METHODS.index(m)]: [hierarchical(g, k) for k in metrics]
        for m, g in group(normal, lambda r: r["method"]).items()
    }
    breakdown = [
        [name, mechanisms[name], *map(pc, values)]
        for name, values in estimates.items()
    ]
    overall = [
        "Overall",
        f"{len(estimates)} methods",
        *[pc(avg(column)) for column in zip(*estimates.values())],
    ]
    order = "ModularRSI AHE OPRO ADAS RRSI EvoPrompt EvoHarness ACE MetaHarness GEPA DarwinX SkillOpt SkillAdam Arbor".split()
    breakdown.sort(key=lambda row: order.index(row[0]))
    write(
        "table_08",
        "Method Mechanism ValidAd ValidRet Missed Wrong InvalidAd S3-B Bad/Acc",
        [*breakdown, overall],
    )
    # Tables 23–26 use the Appendix J four-group intersection.
    rows = matched_decisions(rows)
    if not rows:
        return
    normal = [decision(r) for r in rows]
    samples = {
        "Overall": normal,
        "Strict": [decision(r, 0.025) for r in rows],
        "Single": [r for r in normal if r["n"] == 1],
        "Multiple": [r for r in normal if r["n"] > 1],
    }
    write(
        "table_32",
        "Sample N ValidAd ValidRet Missed Wrong InvalidAd",
        (
            [k, len(g), *[sum(x[v] for x in g) for v in OUTCOMES]]
            for k, g in samples.items()
        ),
    )
    for table, macro in [("table_33", False), ("table_34", True)]:
        write(
            table,
            "Sample Native Parent Veto-fixable Ideal_veto Random_edit Random_+P",
            ([k, *policies(g, macro)] for k, g in samples.items() if g),
        )
    adopted = [(r, d) for r, d in zip(rows, normal, strict=True) if r["accepted"]]
    counts = []
    for key, label in [(1, "Eligible"), (0, "Ineligible"), (None, "Total")]:
        subset = [r for r, d in adopted if key is None or d["valid_adopt"] == key]
        full = sum(x["full"] for x in subset)
        counts.append([label, full, len(subset) - full, len(subset)])
    write("table_35", "Adopted_edit Full Incomplete Total", counts)


def static_checks(rows):
    for r in rows:
        if not r["accepted"]:
            continue
        ref = r["reference_audit"]
        for k in RUBRIC:
            native = r["s4_items"][k]["score"]
            other = ref[k]["score"] if ref else None
            yield dict(
                suite=r["suite"],
                task=r["task"],
                method=r["method"],
                item=k,
                native=native,
                reference=other,
                delta=other - native if ref else None,
            )


def static_tables(rows, write):
    checks = list(static_checks(rows))
    if not checks:
        return
    details = []
    for method, g in group(rows, lambda r: r["method"]).items():
        # Figure 9a uses S3-B decisions. Reweight the conditional metric on
        # accepted edits alone, preserving the native S4 sample for Figure 9b.
        decisions = [r for r in g if r["gate"] is not None]
        ac = hierarchical(decisions, "accepted")
        full = hierarchical(decisions, lambda r: r["full"] if r["accepted"] else 0)
        conditional = hierarchical([r for r in decisions if r["accepted"]], "full")
        details.append(
            [
                NAMES[METHODS.index(method)],
                pc(ac),
                pc(full),
                fmt(100 * conditional, 1) if conditional is not None else "—",
                *[
                    pc(
                        hierarchical(
                            g,
                            lambda r: r["s4_items"][k]["score"]
                            if r["accepted"]
                            else None,
                        )
                    )
                    for k in RUBRIC
                ],
            ]
        )
    write("fig_12", "Method Adopt_% Full_% Conditional_% " + " ".join(RUBRIC), details)
    if not any(x["reference"] is not None for x in checks):
        return
    require(
        all(x["reference"] is not None for x in checks),
        "Incomplete paired reference audits",
    )
    stats = [
        [k, *[hierarchical(g, v) for v in ("native", "reference", "delta")]]
        for k, g in group(checks, lambda x: x["item"]).items()
    ]
    stats.append(["Overall", *map(mean, list(zip(*stats))[1:])])
    write(
        "table_10",
        "Check Native_% Reference_% Delta_pp",
        ([k, *map(pc, vs)] for k, *vs in stats),
    )


def recipe_tables(primary, write):
    if not primary:
        return
    data = []
    groups = group(primary, lambda r: r["method"])
    order = ["ace", "evo_harness", "modular_rsi"]
    for m, g in [
        *((k, groups[k]) for k in dict.fromkeys(order + list(groups)) if k in groups),
        ("All", primary),
    ]:
        n, nt, delta, lo, hi = interval(
            g, "G", macro=False, draws=recipe_draws(g, "G", m == "All"), stratified=False
        )
        data.append(
            [
                NAMES[METHODS.index(m)] if m in METHODS else m,
                n,
                nt,
                pc(avg(x["native"] for x in g)),
                pc(avg(x["intervened"] for x in g)),
                pc(delta),
                pc(lo),
                pc(hi),
                *[
                    sum(sign * x[k] > 0 for x in g)
                    for sign in (-1, 1)
                    for k in ("native", "intervened")
                ],
            ]
        )
    write(
        "table_02",
        "Method Pairs Tasks Native_pts Intervened_pts Delta_pts CI_low CI_high Loss_N Loss_I Gain_N Gain_I",
        data,
    )
    evo = [x for x in primary if x["method"] == "evo_harness"]
    if evo:
        write(
            "table_30",
            "Native Negative Zero Positive Total",
            (
                [
                    label,
                    *[
                        sum(np.sign(z["intervened"]) == s for z in g)
                        for s in (-1, 0, 1)
                    ],
                    len(g),
                ]
                for sign, label in [
                    (-1, "Negative"),
                    (0, "Zero"),
                    (1, "Positive"),
                    (None, "Total"),
                ]
                for g in [
                    [x for x in evo if sign is None or np.sign(x["native"]) == sign]
                ]
            ),
        )


def target_effect(rows, source):
    """OLS with log pool size and method/suite fixed effects, bootstrapping entire tasks."""
    g = [
        x for x in rows if x["method"] in METHODS[:3] and x[source].get("T") is not None
    ]
    if not g:
        return None
    dummy = [(k, v) for k in ("suite", "method") for v in sorted({r[k] for r in g})[1:]]
    X = np.array(
        [[1, r[source]["T"], np.log(r["n"]), *[r[k] == v for k, v in dummy]] for r in g]
    )
    y = np.array([r["joint_pass"] for r in g])

    def slope(ids):
        z = X[ids]
        # Only the T coefficient needs to be identifiable.
        controls = z[:, [0, *range(2, z.shape[1])]]
        resid = z[:, 1] - controls @ np.linalg.lstsq(controls, z[:, 1], rcond=None)[0]
        if resid @ resid < 1e-12:
            return np.nan
        return 10 * (resid @ y[ids]) / (resid @ resid)

    point = slope(np.arange(len(g)))
    if not np.isfinite(point):
        return None
    rng = np.random.default_rng(SEED)
    tasks = group(range(len(g)), lambda j: (g[j]["suite"], g[j]["task"]))
    suites = group(sorted(tasks), lambda k: k[0])
    samples = []
    for _ in range(REGRESSION_DRAWS):
        ids = [
            j
            for keys in suites.values()
            for i in rng.integers(len(keys), size=len(keys))
            for j in tasks[keys[i]]
        ]
        samples.append(slope(ids))
    return [
        len(g),
        len(tasks),
        *[fmt(x, 2) for x in (point, *np.nanpercentile(samples, [2.5, 97.5]))],
    ]


def gate_quality(rows, write):
    estimates = []
    for m, g in group(rows, lambda x: x["method"]).items():
        if m not in ("skilladam", "skillopt"):
            continue
        # A missing gate decision is neither an acceptance nor a rejection.
        events = []
        for r in g:
            for cid, accepted in r["gate_events"].items():
                eligible = r["eligibility"].get(cid, {}).get("eligible")
                if accepted is None or eligible is None:
                    continue
                require(
                    type(accepted) is bool and type(eligible) is bool,
                    "Invalid candidate gate decision or eligibility",
                )
                events.append((accepted, eligible))
        if not events:
            continue
        estimates.append(
            [
                NAMES[METHODS.index(m)],
                len(events),
                pc(avg(a for a, e in events if not e)),
                pc(avg(not a for a, e in events if e)),
                pc(avg(a == e for a, e in events)),
            ]
        )
    if estimates:
        write("table_09", "Method Events FAR_% FRR_% Agree_%", estimates)


def sensitivity(rows, write):
    """Do not infer undocumented V4 perturbations or a ranking outcome from table values."""
    by_method = group(rows, lambda r: r["method"])

    def equal(r):
        cid = r["selection"]["final_choice"]
        if cid == PARENT:
            return 0.0
        chosen = next(c["profile"] for c in r["profiles"] if c["candidate_id"] == cid)
        return mean(chosen["normalized"].values()) - mean(
            r["parent_components"].values()
        )

    measures = [
        ("Equal weights", "G", equal),
        ("Stricter eligibility", "gate", lambda r: decision(r, 0.025)["native"]),
    ]
    for key, label in [
        ("double_v4_G", "Double V4 penalty"),
        ("deduplicated_v4_G", "Equal unique V4 weight"),
    ]:
        if all(r["sensitivity"].get(key) is not None for r in rows):
            measures.append((label, "G", lambda r, k=key: r["sensitivity"][k]))
    variants = []
    for label, metric, transform in measures:
        values = []
        for g in by_method.values():
            sample = [r for r in g if r["G"] is not None] if metric == "G" else g
            values.append((hierarchical(sample, metric), hierarchical(sample, transform)))
        tau, shift = compare_ranks(values)
        variants.append([label, metric, fmt(tau), shift])
    write("table_16", "Variant Metric Kendall_tau_b Max_shift", variants)
    metric = read(data_root() / "manifest.json").get("rank_metric")
    if metric is not None:
        require(metric in MAIN_KEYS, "Unknown rank metric")
        write(
            "table_17",
            "Methods Metric Scheme Runs Median_tau_b P2.5 P97.5 Median_shift Max_shift",
            sorted(rank_sensitivity(rows, metric), key=lambda row: row[0]),
        )


def rank_sensitivity(rows, metric, draws=1000):
    """Paired samples across methods. Keep suite and task identity through subsampling."""
    by_raw = group(rows, lambda r: r["raw"])
    ids = sorted(by_raw) if metric == "G" else list(by_raw)
    x = np.full((len(ids), len(METHODS)), np.nan)
    for i, raw in enumerate(ids):
        seen = set()
        for r in by_raw[raw]:
            method = r["method"]
            require(method not in seen, "Duplicate method on a trace")
            seen.add(method)
            if metric == "G" and r["A"] is None:
                continue
            x[i, METHODS.index(method)] = r[metric]
    if metric != "G":
        require(np.isfinite(x).all(), "Incomplete matrix for the specified metric")
    require(np.isfinite(x).any(axis=0).all(), "Missing method in rank comparison")

    def observed_mean(values, axis=0):
        count = np.isfinite(values).sum(axis=axis)
        return np.nansum(values, axis=axis) / np.where(count, count, np.nan)

    def cluster(i):
        row = by_raw[ids[i]][0]
        return row["suite"], row["task"]

    tasks = group(range(len(ids)), cluster)
    suites = group(sorted(tasks), lambda k: k[0])
    means = {k: observed_mean(x[ix]) for k, ix in tasks.items()}
    task_means = np.stack(list(means.values()))
    suite_means = {
        k: observed_mean([means[t] for t in keys]) for k, keys in suites.items()
    }
    base = observed_mean(list(suite_means.values()))

    def summary(label, vs):
        for n in (12, 14):
            stats = [
                compare_ranks([(float(a), float(b)) for a, b in zip(base[:n], v[:n])])
                for v in vs
                if np.isfinite(v[:n]).all()
            ]
            require(stats, "No draws represent all compared methods")
            tau = [a for a, _ in stats if a is not None]
            quant = (
                np.percentile(tau, [50, 2.5, 97.5])
                if len(tau) == len(stats)
                else [None] * 3
            )
            shifts = [s for _, s in stats]
            yield [
                n,
                metric,
                label,
                len(stats),
                *map(fmt, quant),
                np.median(shifts),
                max(shifts),
            ]

    yield from summary("Trace micro", [observed_mean(x)])
    yield from summary("Task macro", [observed_mean(task_means)])
    rng = np.random.default_rng(SEED)
    pools = [[i for k in keys for i in tasks[k]] for keys in suites.values()]
    if metric == "G":
        pools = [sorted(pool) for pool in pools]
    if len(pools) == 3 and min(map(len, pools)) >= 50:
        balanced = []
        for _ in range(draws):
            sample = np.concatenate(
                [rng.choice(pool, 50, replace=False) for pool in pools]
            )
            balanced.append(observed_mean(x[sample]))
        yield from summary("Balanced 50 x 3", balanced)
    if metric == "G":
        # One shared draw per task, weighted equally across available tasks.
        indices = np.column_stack([rng.choice(ix, draws) for ix in tasks.values()])
        singles = observed_mean(x[indices], axis=1)
    else:
        singles = [
            np.mean(
                [
                    x[[rng.choice(tasks[k]) for k in keys]].mean(axis=0)
                    for keys in suites.values()
                ],
                axis=0,
            )
            for _ in range(draws)
        ]
    yield from summary("One trace per task", singles)
    if len(suites) > 1:
        for suite in suites:
            yield from summary(
                "Without " + suite,
                [observed_mean([v for k, v in suite_means.items() if k != suite])],
            )


def manuscript_tables(index, rows, write):
    rows = main_sample(rows)
    sensitivity(rows, write)
    gate_quality(rows, write)

    def ci(g, k):
        _, _, pt, lo, hi = interval(g, k)
        if pt is None or lo is None:
            return "—"
        return f"[{pc(lo)}, {pc(hi)}]"

    write(
        "table_18",
        "Method " + MAIN_HEADER,
        (
            [NAMES[METHODS.index(m)], *[ci(g, k) for k in MAIN_KEYS]]
            for m, g in group(rows, lambda r: r["method"]).items()
        ),
    )
    linked(rows, write)
    static_tables(rows, write)
    _, primary = recipe_records(index)
    recipe_tables(primary, write)
    effects = []
    for key, label in [("post", "Unified"), ("fields", "Legacy frozen")]:
        vals = target_effect(rows, key)
        if vals:
            effects.append([label, *vals])
    if effects:
        write("table_31", "Judge Rounds Tasks Effect_pp CI_low CI_high", effects)
    write(
        "table_16_rank",
        "Cohort Methods Kendall_tau_b Max_shift",
        (
            [name, len(set(r["method"] for r in g)), fmt(tau), shift]
            for name, g in cohorts(rows)
            if g
            for tau, shift in [ranking(g)]
        ),
    )


def export(output):
    """Detailed analysis files retain raw utility and probability units."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    index = read(data_root() / "index.json")
    rows, _, cross = summaries(index)
    keys = "raw method round_id suite task S1 coverage S2 B A gate accepted G S4 full USD wall".split()
    save(out, "rounds", [{k: r[k] for k in keys} for r in rows])
    ci, rank = [], []
    for name, data in cohorts(main_sample(rows)):
        methods = group(data, lambda x: x["method"])
        if not methods:
            continue
        for m, g in methods.items():
            ci.extend(estimate(g, k, method=m, cohort=name) for k in MAIN_KEYS)
        tau, shift = ranking(data)
        rank.append(dict(cohort=name, methods=len(methods), tau_b=tau, max_shift=shift))
    save(out, "stage_ci", ci)
    save(out, "rank", rank)
    diffs = list(contrasts(rows, cross))
    save(
        out,
        "backbones",
        [
            estimate(g, k, method=m, model=md, policy=policy)
            for (m, md, policy), g in group(
                diffs, lambda r: (r["method"], r["model"], r["policy"])
            ).items()
            for k in (*MAIN_KEYS, "accepted")
        ],
    )
    save(
        out,
        "static",
        [
            dict(
                method=m,
                item=k,
                n=len(g),
                native=hierarchical(g, "native"),
                pairs=sum(r["reference"] is not None for r in g),
                reference=hierarchical(g, "reference"),
                paired_delta=hierarchical(g, "delta"),
            )
            for (m, k), g in group(
                static_checks(rows), lambda r: (r["method"], r["item"])
            ).items()
        ],
    )
    arms, primary = recipe_records(index)
    save(
        out,
        "recipe",
        [
            estimate(g, "G", recipe=True, cohort=k, method=m)
            for k, sub in [
                ("all", primary),
                *group(primary, lambda r: r["cohort"]).items(),
            ]
            if sub
            for m, g in [("all", sub), *group(sub, lambda r: r["method"]).items()]
        ],
    )
    save(
        out,
        "recipe_arms",
        [
            estimate(g, k, recipe=True, method=m, cohort=cohort, arm=a)
            for (m, cohort, a), g in group(
                arms, lambda r: (r["method"], r["cohort"], r["arm"])
            ).items()
            for k in ("G", "V4_loss", "full_per_round", "S4", "G_static")
        ],
    )
    return dict(rounds=len(rows), cross_pairs=len(cross), recipe_pairs=len(primary))
