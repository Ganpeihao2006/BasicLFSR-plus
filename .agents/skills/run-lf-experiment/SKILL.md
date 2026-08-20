---
name: run-lf-experiment
description: Use whenever a FlatLight algorithm experiment, baseline, ablation or benchmark is run and must be reproducible. Do not use for quick code reading with no experiment.
---

# Run LF experiment

Before running:
1. Define hypothesis.
2. Define baseline.
3. Define success metric.
4. Define dataset/split.
5. Assign a unique experiment ID.

Create:
experiments/<exp_id>/
- README.md
- config/
- command.txt
- environment.txt
- code_state.txt
- logs/
- metrics/
- samples/
- conclusion.md

Rules:
- do not overwrite prior experiments;
- do not delete failed runs;
- save raw logs;
- use identical evaluation code across compared methods;
- use identical crop/resize rules for qualitative comparisons;
- note any OOM/crash/interruption;
- no manual metric editing.

Conclusion:
- evidence;
- baseline comparison;
- confounders;
- KEEP / MODIFY / REVERT / INCONCLUSIVE;
- required reviewer check.
