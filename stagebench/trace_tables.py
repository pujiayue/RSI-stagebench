"""Reproduce Table 1 and the gain analyses from a saved Trace Explorer page."""

import argparse
import csv
import json
from pathlib import Path

from .analysis import rank_sensitivity
from .estimates import group, interval
from .paper import MAIN_HEADER, METHODS, NAMES, main_sample, main_table, pc


def read_records(page):
    # Read embedded data only. No network requests or script execution.
    marker = '<script id="records" type="application/json">'
    _, sep, rest = page.partition(marker)
    if not sep:
        raise ValueError("Missing Trace Explorer records")
    data = json.loads(rest.split("</script>", 1)[0])
    seen = set()
    for trace in data["traces"]:
        raw = trace["raw"]
        if raw in seen:
            raise ValueError("Duplicate trace")
        seen.add(raw)
        for method, run in trace["runs"].items():
            if run["A"] is not None and run["G"] is None:
                raise ValueError("Missing kept gain on an evaluable decision")
            yield dict(
                run,
                raw=raw,
                method=method,
                suite=trace["suite"],
                task=trace["task"],
                S1=(run.get("g") or {}).get("S"),
            )


def export(page, out):
    rows = list(read_records(page))
    by_method = group(main_sample(rows), lambda r: r["method"])
    if set(by_method) != set(METHODS):
        raise ValueError("Expected all 14 methods")
    out.mkdir(parents=True, exist_ok=True)

    def write(name, header, records):
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(records)

    write("table_01.csv", "Method Class " + MAIN_HEADER, main_table(rows))
    write(
        "table_12.csv",
        "Methods Metric Scheme Runs Median_tau_b P2.5 P97.5 Median_shift Max_shift",
        sorted(rank_sensitivity(rows, "G"), key=lambda r: r[0]),
    )
    intervals = []
    for method, name in zip(METHODS, NAMES):
        n, tasks, point, lo, hi = interval(by_method[method], "G")
        intervals.append([name, n, tasks, pc(point), pc(lo), pc(hi)])
    write("table_13_G.csv", "Method Rounds Tasks G_pts Lower Upper", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.page.read_text(encoding="utf-8"), args.output)
