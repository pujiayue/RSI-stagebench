"""Command line for portable single-update evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

from .sources import PUBLIC_SCHEMAS
from .evaluate import data_root, locate, read, require, score


def verify():
    manifest = read(data_root() / "manifest.json")
    expected = manifest["files"]
    actual = {
        p.relative_to(data_root()).as_posix() for p in data_root().rglob("*.json") if p.name != "manifest.json"
    }
    require(set(expected) == actual, "Missing or unexpected files")
    for name, checksum in expected.items():
        path = data_root() / name
        require(
            not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum,
            name,
        )
    if manifest.get("schema") in PUBLIC_SCHEMAS:
        from .sources import verify_sources

        return verify_sources(data_root(), manifest)
    count, n, audits = 0, 0, 0
    index = read(data_root() / "index.json")
    require(
        len(set(t["raw"] for t in index)) == len(index) == manifest["traces"], "Duplicate source"
    )
    for t in index:
        root = data_root() / "traces" / t["raw"]
        panel = read(root / "evaluation.json")
        source = read(root / "source.json")
        require(
            source["raw"] == panel["raw"] == root.name
            and source["task_id"] == t["task"]
            and t["parent"] == panel["parent"] == source["parent"]
            and read(data_root() / "parents" / (t["parent"] + ".json"))["id"] == t["parent"],
            "Source mismatch",
        )
        rows = read(root / "rounds.json")
        require(
            len(rows) == int(t["methods"]) == len({r["method"] for r in rows}), "Attempt collision"
        )
        for r in rows:
            s = score(panel, r, archive=True)
            count += 1
            n += s["joint"]["scored_count"]
            audits += int(s["S4"] is not None)
    require(
        [count, n, audits]
        == [manifest[k] for k in ("rounds", "scored_candidates", "native_audits")],
        "Coverage differs from the release",
    )
    return dict(traces=len(index), rounds=count, scored_candidates=n, native_audits=audits)


def main():
    parser = argparse.ArgumentParser(prog="python -m stagebench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    sub.add_parser("list")
    sub.add_parser("summary")
    sub.add_parser("trace").add_argument("trace")
    for name in ("panel", "reference"):
        sub.add_parser(name).add_argument("trace")
    cmd = sub.add_parser("assets")
    cmd.add_argument("suite", choices=("AppWorld", "Terminal-Bench"))
    cmd.add_argument("root", type=Path)
    for name in ["replay", "example"]:
        p = sub.add_parser(name)
        p.add_argument("trace")
        p.add_argument("method", nargs="?" if name == "replay" else None)
    p = sub.add_parser("score")
    p.add_argument("observations", type=Path)
    p = sub.add_parser("run")
    p.add_argument("trace")
    p.add_argument("adapter", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("analysis")
    p.add_argument("output", type=Path)
    p = sub.add_parser("tables")
    p.add_argument("output", type=Path)
    p.add_argument("--manuscript", action="store_true", help="Use paper units and estimands (also the default)")
    a = parser.parse_args()
    try:
        data_root()
    except ValueError as exc:
        parser.error(str(exc))
    if a.cmd not in {"verify", "list", "summary", "trace", "panel", "reference", "assets", "tables"}:
        manifest = data_root() / "manifest.json"
        if manifest.is_file() and read(manifest).get("schema") in PUBLIC_SCHEMAS:
            parser.error("Parent traces only. This command requires a separate evaluation dataset.")
    if a.cmd == "verify":
        result = verify()
    elif a.cmd == "reference":
        result = read(locate(a.trace) / "s1.json")
    elif a.cmd == "panel":
        from .reference import panel_for
        result = panel_for(a.trace)
    elif a.cmd == "assets":
        from .reference import check_assets
        result = {"checked": check_assets(a.root, read(data_root() / "tasks.json"), a.suite)}
    elif a.cmd == "trace":
        result = read(locate(a.trace) / "source.json")
    elif a.cmd == "summary":
        from .sources import summary

        result = summary(read(data_root() / "index.json"))
    elif a.cmd == "list":
        for t in read(data_root() / "index.json"):
            value = t["methods"] if "methods" in t else t["steps"]
            print(t["raw"], t["suite"], t["task"], value, sep="\t")
        return
    elif a.cmd == "analysis":
        from .analysis import export

        verify()
        result = export(a.output)
    elif a.cmd == "tables":
        from .paper import tables

        verify()
        result = [str(f) for f in tables(a.output, manuscript=a.manuscript)]
    elif a.cmd == "score":
        r = read(a.observations)
        result = score(read(locate(r["raw"]) / "evaluation.json"), r)
    elif a.cmd == "replay":
        root = locate(a.trace)
        panel = read(root / "evaluation.json")
        result = [
            score(panel, r, archive=True)
            for r in read(root / "rounds.json")
            if a.method is None or r["method"] == a.method
        ]
        require(result, "Unknown method for this trace")
    elif a.cmd == "example":
        from .adapter import example

        result = example(a.trace, a.method)
    elif a.cmd == "run":
        from .adapter import run

        result = run(a.trace, a.adapter, a.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
