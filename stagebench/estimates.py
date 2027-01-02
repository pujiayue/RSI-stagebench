"""Task-cluster estimands shared by the manuscript exports."""

from collections import defaultdict
from statistics import mean

import numpy as np

SEED = 2027
DRAWS = 10_000
RECIPE_DRAWS = 10_000
POOLED_RECIPE_DRAWS = 100_000
REGRESSION_DRAWS = 3_000


def avg(values):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else None


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def hierarchical(rows, metric):
    """Equal suites, equal observed source tasks per suite, equal records per task."""
    get = metric if callable(metric) else lambda r: r[metric]
    tasks = defaultdict(list)
    for r in rows:
        v = get(r)
        if v is not None:
            tasks[r["suite"], r["task"]].append(v)
    suites = defaultdict(list)
    for (suite, _), values in tasks.items():
        suites[suite].append(mean(values))
    return avg(mean(values) for values in suites.values())


def bootstrap(rows, metrics, *, macro=True, draws=DRAWS, stratified=True):
    """Return point then bootstrap estimates. All metrics share a complete sample."""
    tasks = group(rows, lambda r: (r["suite"], r["task"]))
    by_suite = defaultdict(list)
    for (suite, task), members in sorted(tasks.items()):
        values = [sum(float(x[k]) for x in members) for k in metrics]
        by_suite[suite if stratified else None].append(values + [len(members)])
    if not tasks:
        raise ValueError("No observations for bootstrap")
    rng = np.random.default_rng(SEED)
    result = np.zeros((draws + 1, len(metrics) + 1))
    for clusters in by_suite.values():
        z = np.asarray(clusters, dtype=float)
        if macro:
            z /= z[:, -1:]
            z /= len(z)
        result[0] += z.sum(axis=0)
        for start in range(1, draws + 1, 512):
            size = min(draws + 1 - start, 512)
            ix = rng.integers(len(z), size=(size, len(z)))
            result[start : start + size] += z[ix].sum(axis=1)
    return result[:, :-1] / result[:, -1:]


def interval(rows, metric, *, macro=True, draws=DRAWS, stratified=True):
    valid = [r for r in rows if r[metric] is not None]
    n = len({(x["suite"], x["task"]) for x in valid})
    if n < 2:
        return [len(valid), n, avg(x[metric] for x in valid), None, None]
    vals = bootstrap(valid, [metric], macro=macro, draws=draws, stratified=stratified)[
        :, 0
    ]
    return [
        len(valid),
        n,
        float(vals[0]),
        *map(float, np.percentile(vals[1:], [2.5, 97.5])),
    ]
