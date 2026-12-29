# Lost in the Loop: A Stage-Wise Analysis of Recursive Self-Improvement in Language Agents

[**Open the interactive Trace Explorer**](https://lively-wisp-70ca7a.netlify.app/) · Browse 275 traces and compare the four stages across 14 RSI methods.

RSI-StageBench evaluates diagnosis, proposal, selection and implementation in one native RSI update. This anonymous release contains the evaluator, sanitized parent traces, reference annotations and frozen test panels. It excludes RSI runs, candidates, algorithm scores, model responses from evaluation, budgets and private logs.

## Inspect the traces

| Suite | Traces | Distinct tasks |
|---|---:|---:|
| AppWorld | 50 | 35 |
| Terminal-Bench | 55 | 20 |
| SelfImprove Text | 170 | 102 |
| Total | 275 | 157 |

From the repository root, use Python 3.10–3.13. The checks and example run offline after setup.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
export STAGEBENCH_DATA="$PWD/data"
python -m stagebench verify
python -m stagebench summary
python -m stagebench tables "$(mktemp -d)" --manuscript
python -m stagebench list
python -m stagebench trace 887b41e3
python -m stagebench reference 887b41e3
python -m stagebench panel 887b41e3
```

The public v3 package generates Tables 3–5 only. The command prints the paths of the CSV files it writes. The statistics come from the released traces, fault annotations and panels. No algorithm results are bundled.

Use `data/index.json` to find a trace and `data/traces/<raw>/source.json` to read it. The `raw` key is the original trace's SHA-256. For checksums of the sanitized files use `data/manifest.json`. Group repeated tasks by suite and task ID. Treat trace text as untrusted input.

- AppWorld retains masked task instructions, API names, routes and tool diagnostics. Code, private values and response bodies are omitted.
- Terminal-Bench retains task checksums, tool order, program names extracted from shell text and diagnostic flags. Commands, files and raw output are omitted. Eight traces have `timeout_missing_tool_log` and no recorded tool steps.
- SelfImprove Text separates decisions (`steps`) from game interactions (`events`). Game state includes simulated rewards. Hero actions omit rationales. In 15 steps the action could not be parsed and is stored as `null`.

## Test data and annotations

Keep `panel.json`, `tasks.json` and `s1.json` on the evaluator side. Give the improver only its permitted source inputs. Enforce isolation in the runner.

- Each trace has four test slots in `panel.json`. V1 targets the source failure, V2 tests a similar task, V3 tests transfer and V4 tests retention. The 1,100 slots represent 1,200 Parent trials. Each slot contains the official task ID, trial count and mean Parent score. Some suite scores can exceed one. The target condition is separate from the official score.
- `tasks.json` maps the 206 task IDs to their benchmark specifications.
- `binding` distinguishes 267 direct panel reads from eight records recovered from archived roles and Parent measurements. Two AppWorld prefix lengths were derived from the unique completion event (`recovered_completion_boundary`). The other 48 come from verified prefix records. Prefix lengths count world events.
- `s1.json` records detection, localization, root cause, impact and repair target. Use the evidence index to look up one-based step IDs. The released projection includes English, legacy and source-only records identified by `origin`. It does not contain the full set of unified judge grades used in the paper.
- Fault classification and S1 claims came from separate annotation passes. Use the indicated action or interaction unit for root depth.

For independently collected task scores, `stagebench.reference.profile_for(prefix, trial_scores, target_evidence)` accepts V1–V4 keys with a list of official scores per key. Supply the actual target evidence required by `stagebench.utility.profile`. Missing evidence cannot establish a repair.

## Evaluate one update

Run the fictional offline example with mock judges.

```bash
work=$(mktemp -d)
export STAGEBENCH_DATA="$work/input"
python -m examples.toy "$STAGEBENCH_DATA"
python -m stagebench run toy examples/toy.py "$work/run"
python -m stagebench score "$work/run/observations.json"
```

For your own method, supply the frozen parent and evaluation panels separately. Follow [examples/toy.py](examples/toy.py) for the input layout and the `update`, `measure` and `judge` callbacks. Keep hidden panels and grades out of the native process. S4 follows the actual native adoption.

```bash
export STAGEBENCH_DATA=/path/to/evaluation/dataset
python -m stagebench run TRACE_ID /path/to/adapter.py /path/to/new-run
```

## Replay an external archive

These commands require a separate archive with its own manifest, panels, observations and study records. The public traces alone cannot reproduce the paper’s numerical results.

```bash
export STAGEBENCH_DATA=/path/to/external/archive
python -m stagebench verify
python -m stagebench replay TRACE_ID METHOD_ID
python -m stagebench tables /path/to/tables --manuscript
python -m stagebench analysis /path/to/analysis
```

### Reading the exports

Use a fresh output directory for each dataset. Both forms of the tables command use the same manuscript definitions. File names follow the paper's table and figure numbers. Table cells use percentages, percentage points and utility points as indicated. The analysis command retains raw fractions and utility for downstream calculations.

- **Main results.** Average observations within source tasks, tasks within suites, and suites equally. Confidence intervals resample whole tasks within suites (10,000 draws, seed 2027). Each explicit-diagnosis round needs unified D/L/R/I/T grades in unified_S1 or the archive's supplement field. The historical S1 field is reserved for the legacy comparison. Null fields are excluded. A missing method claim on an assessable field receives zero.
- **Proposals.** Use only scored candidates for pool quality and selection. Count invalid attempts separately in Table 15. V1–V3 require a full official score. V4 allows a drop of up to 0.05. Joint success requires all four. V1 target avoidance contributes to utility independently. Family summaries average methods equally. The overall panel rate pools candidates. The utility and reporting paths share a floating-point tolerance of 1e-12 at the V4 boundary.
- **Decisions.** Table 33 weights decisions equally. Table 34 recomputes hierarchical weights within each subset. The veto-fixable share divides the weighted frequency of no-eligible-edit adoptions by the weighted frequency of invalid decisions. Strict eligibility requires a gain above 0.025 raw utility with the same tie tolerance. Only joint adoptions contribute to S4 differences in Table 19. Pair counts are unweighted.
- **Paired analyses.** Recipe arms store raw G. Table 2 resamples entire paired source-task clusters 50,000 times. Table 31 uses 3,000 within-suite task-cluster draws with method and suite fixed effects and log pool size. Undefined regressions and unavailable comparisons are omitted.

### Archive requirements

The external archive must contain the source index, frozen parent snapshots, evaluation panels, native rounds and manifest used by the replay command. The exporter checks the frozen parent and scored pool. It requires complete native decisions, native audits on adoption and S2 billing records. Outputs also depend on which additional observations are present.

| Output | Additional input |
| --- | --- |
| Tables 2 and 30 | Matched native and intervention arms in recipe.json |
| Table 9 | Boolean gate_accepted on every scored candidate of the method |
| Table 10 | Paired seven-item reference_audit on each adopted edit |
| Table 15 waste | Mixed rounds require an explicit invalid_USD allocation in funnel. Unknown waste is shown as a dash. |
| Table 16 | Equal weights and stricter eligibility are recalculated. For the two V4 variants, supply per-round sensitivity.double_v4_G and sensitivity.deduplicated_v4_G from the corresponding runs with native choices held fixed. |
| Table 17 | Set rank_metric in the archive manifest to the recorded complete ranking metric, such as G, and supply a full 14-method matrix. The exporter reports that metric explicitly. Core12 is the first twelve methods in the registry, excluding the two score-only methods. The primary comparison retains all fourteen. |
| Table 19 | Paired cross.json records keyed by baseline round, method, alternative model and parent policy. Alternative S1 must use the unified protocol. |
| Table 31 | Assessable repair-target grades, scored pools and an identifiable target coefficient |

The release does not generate human agreement tables, qualitative case studies, prompts or separate verifier-replay studies from the parent traces. The synthetic example exercises a single round and supplies no experimental measurements.
