---
name: camera-calibration
description: Use for designing or executing calibration/rectification of the real 3×3 camera array, including intrinsics, extrinsics, distortion, view ordering and validation.
---

# 3×3 camera-array calibration

1. Freeze camera IDs and physical angular coordinates.
2. Capture calibration target images with adequate spatial coverage and pose diversity.
3. Estimate per-camera intrinsics and distortion.
4. Estimate extrinsics relative to the center/reference camera.
5. Save calibration version and capture date.
6. Rectify/warp only into processed outputs; preserve raw captures.
7. Quantify reprojection or correspondence error.
8. Validate EPI/view ordering on a real scene.
9. Save parameters in machine-readable form.
10. Record:
   camera_id, row, col, intrinsics, distortion, rotation, translation, calibration_id.
11. If calibration quality is insufficient, fail the gate rather than hiding misalignment with aggressive cropping.
