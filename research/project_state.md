# FlatLight project state

## Current milestone
M1 — Validate measurable benefit of 3×3 multi-view/light-field input over single-image baselines.

## Status
NOT STARTED

## Verified
- None yet. Populate only from source/code/experiment evidence.

## Current hypotheses
- H1: A calibrated/synthetic 3×3 multi-view input can recover detail beyond a single-view SR baseline under controlled conditions.
- H2: EPIT-style epipolar non-local modeling can remain useful after reducing angular sampling to 3×3.
- H3: Real low-cost camera-array degradation will require explicit calibration and likely degradation-aware handling.

## Immediate next gate
Reproduce upstream BasicLFSR-plus / EPIT baseline and map all angular-resolution assumptions before changing code.

## Open risks
- angular sparsity;
- real-camera alignment;
- synchronization/motion;
- lens/sensor inconsistency;
- inference speed;
- product-level cost/thickness advantage not yet measured.
