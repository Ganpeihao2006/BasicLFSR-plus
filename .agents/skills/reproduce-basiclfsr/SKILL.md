---
name: reproduce-basiclfsr
description: Use when setting up or reproducing upstream BasicLFSR-plus/EPIT before modifying the model. Do not use for speculative architecture changes.
---

# Reproduce BasicLFSR-plus / EPIT

Goal: establish a trusted upstream baseline.

Procedure:
1. Inspect repository state and upstream instructions.
2. Record commit/hash if available.
3. Create an environment record.
4. Do not modify model code during initial reproduction.
5. Verify dataset layout and angular ordering.
6. Run the smallest inference/sanity test first.
7. Verify expected tensor shapes.
8. Only then run a benchmark/training reproduction appropriate to available hardware.
9. Save:
   - commands;
   - config;
   - environment;
   - logs;
   - output samples;
   - metrics;
   - deviations from upstream instructions.
10. If results differ from reported values, do not tune blindly. List likely causes and test them one at a time.
11. Mark baseline status:
   REPRODUCED / PARTIALLY REPRODUCED / NOT REPRODUCED.
