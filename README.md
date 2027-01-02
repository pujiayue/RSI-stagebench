# Lost in the Loop: A Stage-Wise Analysis of Recursive Self-Improvement in Language Agents

[Explore RSI Algorithm Evaluations by Trace](https://lively-wisp-70ca7a.netlify.app/)

[![RSI-StageBench Trace Explorer showing the four stages of a ModularRSI update](assets/trace-explorer.jpg)](https://lively-wisp-70ca7a.netlify.app/)

## Quick start

From the repository root with Python 3.10–3.13, inspect a frozen trace and its V1–V4 evaluation sets.

```bash
python -m pip install -r requirements.txt
export STAGEBENCH_DATA="$PWD/data"
python -m stagebench verify
python -m stagebench list
python -m stagebench trace 887b41e3
python -m stagebench panel 887b41e3
```

Run one S1–S4 update offline with the [example adapter](examples/toy.py).

```bash
work=$(mktemp -d)
python -m examples.toy "$work/input"
STAGEBENCH_DATA="$work/input" python -m stagebench run toy examples/toy.py "$work/run"
```

For your own method, implement `update`, `measure` and `judge` as in the example. Supply the executable parent and evaluation panel in the same input format.

```bash
STAGEBENCH_DATA=/path/to/input python -m stagebench run TRACE_ID adapter.py /path/to/new-run
```

## Evaluation coverage

The repository includes frozen traces, evaluation sets, and evaluation code.
The [Trace Explorer](https://lively-wisp-70ca7a.netlify.app/) displays English reference diagnoses, including summaries where indicated.
The corpus tables use benchmark-level fault counts from `data/corpus_counts.json`. Individual S1 annotations are excluded from this release.

All 14 methods were evaluated on 275 frozen traces from 157 source tasks. The Trace Explorer provides 3,424 published run records for inspecting individual updates. Coverage varies by method and evaluation stage. The paper specifies the sample and aggregation procedure for each analysis.

The `trace_tables` command below uses the current paper numbering. Other utilities accept separate evaluation archives and retain historical output filenames. For example, `fig_12` covers the adoption and static checks in Figure 9, and `table_32` through `table_35` cover the matched decisions in Tables 23–26.

## Table 1. Stage-wise performance of 14 RSI methods

| Method | Class | S1 partial (%) | S2 mean (pts) | S2 best (pts) | S3-A optimal (%) | S3-B valid (%) | Kept gain (pts) | S4 fidelity (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ACE | F | 63.30 | 6.19 | 6.38 | 62.15 | 60.42 | 1.87 | 99.83 |
| ModularRSI | F | 76.31 | 3.56 | 11.99 | 43.96 | 38.72 | 3.76 | 97.33 |
| RRSI | F | 92.70 | 4.98 | 11.54 | 42.52 | 52.00 | 3.58 | 98.46 |
| ADAS | F\* | — | 5.49 | 5.74 | 70.42 | 65.91 | 3.87 | 97.63 |
| AHE | F\* | — | 4.69 | 4.69 | 68.92 | 44.72 | 3.53 | 95.47 |
| Arbor | F\* | — | 4.82 | 6.43 | 51.25 | 49.70 | 0.44 | 82.03 |
| DarwinX | F\* | — | 4.23 | 4.23 | 61.64 | 61.64 | 1.21 | 94.51 |
| EvoHarness | F\* | — | 3.55 | 5.72 | 62.99 | 37.99 | 3.55 | 99.83 |
| GEPA | F\* | — | 4.86 | 4.86 | 58.34 | 58.73 | 0.43 | 100.00 |
| MetaHarness | F\* | — | 3.76 | 5.12 | 60.00 | 58.63 | 2.69 | 88.40 |
| SkillAdam | F\* | — | 5.59 | 6.09 | 59.19 | 56.38 | 1.33 | 93.59 |
| SkillOpt | F\* | — | 3.26 | 3.36 | 65.62 | 60.67 | 0.84 | 94.32 |
| EvoPrompt | N | — | 4.93 | 15.09 | 36.67 | 52.96 | 4.63 | 100.00 |
| OPRO | N | — | 4.55 | 11.46 | 52.55 | 56.81 | 4.92 | 100.00 |

Kept gain is averaged over rounds with an evaluable S3-A decision, including zero gain when the parent is retained. To reproduce the main table, gain rankings and 95% gain intervals from the published records, save the [Trace Explorer](https://lively-wisp-70ca7a.netlify.app/) HTML and run the following command.

~~~bash
python -m stagebench.trace_tables explorer.html results
~~~
