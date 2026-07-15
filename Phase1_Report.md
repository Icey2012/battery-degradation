# Phase 1 — Summary

## Highlights

The first experiment used a single-channel LSTM to predict battery SOH, yielding poor results (full retrain R²=−0.06, LightGBM baseline R²=0.40). The root cause was identified as inadequate feature engineering, leading to a complete redesign.

## Data Processing

- Only discharge operations (type='D') were used; each operation was treated as one sample.
- Labels: SOH was estimated for every operation by linear interpolation of reference-discharge SOH over cum_cap.
- Sliding window: window=20, stride=1.
- Data leakage: `op_cap` and `factory_cap` were initially included, then removed due to leakage concerns. Post-hoc review concluded that `op_cap` does not actually cause leakage (only 0.5% of operations — the reference discharges — have a deterministic relation with SOH), but removal was still the correct decision. `factory_cap` must be excluded because it is unknowable for new cells at inference time.

## Features (15)

| Category | Features |
|----------|----------|
| Voltage statistics | voltage_mean, voltage_std, voltage_min, voltage_max, voltage_median |
| Voltage slope | voltage_slope |
| Voltage drop | voltage_drop (end-of-rest − end-of-discharge) |
| Current statistics | current_mean, current_std |
| Temperature statistics | temp_mean, temp_max, temp_warming_rate |
| Others | op_duration, cum_cap |

Excluded: op_cap, factory_cap, cycle_id (leakage or inference-unavailable), dcir_ohm (>95% missing), relative_cum_cap (constructed then abandoned).

## Model Strategy

- Primary model: single-channel LSTM (1.8M params); baseline: LightGBM.
- Hyperparameter search: hidden_size ∈ {32, 64, 128}, num_layers ∈ {1, 2}, dropout ∈ {0.2, 0.3, 0.5}, lr ∈ {0.001, 0.0005}.
- 3-fold cross-validation for hyperparameter selection; final model retrained on the full set.

## Results

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| LSTM (full retrain, early stop at epoch 14) | 8.26 | 7.03 | −0.06 |
| LightGBM baseline | 6.20 | 5.29 | 0.40 |

Cross-validation loss: Fold1=11.5, Fold2=120.76 (RW3 as validation set), Fold3=1.76. The RW3 temperature anomaly caused cross-battery generalization to fail.

## Failure Analysis

Hyperparameter tuning could not lift model performance — LSTM loss plateaued after epoch 4, suggesting the issue was not with model parameters. Retrospective analysis traced the root cause to a superficial understanding of the data: simple voltage, current, and temperature statistics under random-walk discharge patterns primarily capture current noise rather than aging signals. This motivated a full data restructure and feature redesign, leading to the second experiment.
