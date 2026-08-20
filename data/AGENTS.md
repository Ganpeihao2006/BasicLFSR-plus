# Data-directory rules

- data/raw is immutable.
- Never overwrite original public or camera-capture data.
- Every processed dataset must be regenerable.
- Document view ordering, color space, crop, resize, rectification and degradation.
- Store calibration and metadata separately from raw pixels.
- Explicitly prevent train/val/test leakage.
