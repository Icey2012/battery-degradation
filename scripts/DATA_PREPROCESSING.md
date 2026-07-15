# Data Preprocessing Guide

Before running `feature_engineering.py`, your raw battery data must be converted into two CSV files with the exact same format as the training data.

## Required Files

### 1. `battery_metadata.csv`

| Column | Description | Example |
|--------|-------------|---------|
| battery_id | Battery identifier | "RW3", "RW4", "NewBattery_01" |
| op_id | Operation sequence number (integer) | 1, 2, 3, ... |
| type | Operation type: 'D' (discharge) or 'C' (charge) | "D" or "C" |
| comment | Operation description (used for reference discharge detection) | "reference discharge", "low current discharge at 0.04A" |
| amb_temp | Ambient temperature (°C) | 25 |

### 2. `battery_timeseries.csv`

| Column | Description | Example |
|--------|-------------|---------|
| battery_id | Battery identifier (must match metadata) | "RW3" |
| op_id | Operation sequence number (must match metadata) | 1 |
| rel_time | Elapsed time within this operation (seconds) | 0.0, 10.0, 20.0, ... |
| voltage | Terminal voltage (V) | 3.8 |
| current | Current (A); positive = charge, negative = discharge | -1.5 |
| temp | Battery temperature (°C) | 28.5 |
| type | Operation type: 'D' or 'C' | "D" |

## Critical Rules

1. **Column names must match exactly** (case-sensitive)
2. **battery_id** must be consistent across both CSV files
3. **op_id** must be sequential integers per battery (1, 2, 3, ...)
4. **rel_time** must be monotonically increasing within each (battery_id, op_id)
5. **type** column must be present in both files
6. **Reference discharges** must be labeled with `comment = "reference discharge"` in metadata (required for SOH ground truth)

## Workflow

```
Raw data (any format)
        ↓  [You write a custom conversion script]
battery_metadata.csv + battery_timeseries.csv
        ↓
feature_engineering.py  (standardized, no modification needed)
        ↓
(X_d, X_c) sequences → inference.py → SOH prediction
```
