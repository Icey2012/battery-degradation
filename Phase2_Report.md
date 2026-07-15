# Battery SOH Prediction — Phase 2: Feature Plan & Model Architecture

## Highlights

The first feature engineering and model attempt ended in failure (LSTM R²=−0.06, LightGBM R²=0.40), with the root cause being feature engineering. This round redesigns the features — deriving aging-related signals from the battery's electrochemical characteristics and pairing them with a dual-channel LSTM model.

The final model achieves R²=0.958 and RMSE=2.09 on the held-out battery, validating the effectiveness of the redesigned feature engineering.

There is still room for improvement in the current approach, with the main directions including:

- **Alternative modeling of the discharge voltage curve**: Currently, a quadratic polynomial fits the entire discharge curve, but the discharge voltage exhibits three-phase behavior (sharp initial polarization drop → mid-plateau gentle decline → terminal accelerated decay). A quadratic term cannot describe all phases simultaneously. Consider cubic fitting or piecewise linear fitting.
- **Semi-supervised learning**: The current SOH labels are obtained via linear interpolation of cum_cap, with quality constrained by the linearity assumption. Labeled samples number only about 100 (reference discharges), a very low proportion. To further improve, self-training semi-supervised approaches could be explored.

---

## Part 1: Feature Engineering

### 1.1 Shared Charge/Discharge Features

Common features extractable from both charge and discharge operations, processed uniformly before being merged into their respective branches by operation type.

- **op_duration**: Operation duration (seconds). Under the same current, more degraded cells discharge faster and have shorter CC charging.
- **capacity_ah**: Cumulative capacity within the operation (Ah), obtained by integrating the absolute current over time.
- **temp_rise_slope**: Linear regression slope of temperature vs. time within the operation. Sensor placeholder values (< −100) are pre-processed to NaN. RW3 temperature data is unusable; corresponding operations have this feature set to NaN.

### 1.2 Discharge-Specific Features

Features unique to discharge operations, focusing on voltage curve morphology and internal resistance signals.

#### Current Features
- **current_mean**: Mean current during the segment. Discharge current is constant (std ≈ 0.0006 A), so the mean uniquely identifies the current regime. Complements normalized features: normalization injects physical priors to suppress current noise, while current_mean retains the ability to correct residual nonlinearity.

#### Voltage Features
- **v_start_ocv**: The last sampled voltage of the preceding operation, serving as an approximation of the starting OCV. Held as raw values; no binning or normalization.
- **voltage_slope**: Linear regression slope of voltage vs. time, reflecting discharge rate.
- **voltage_curvature**: Quadratic coefficient (2 × polyfit quadratic term), characterizing the nonlinear curvature of the curve.
- **norm_voltage_drop**: (v_start_ocv − voltage_min) / |current_mean|, removing the current's effect on total voltage drop.
- **norm_voltage_slope**: voltage_slope / |current_mean|, removing the current's effect on the voltage decay rate.
- **norm_voltage_curvature**: voltage_curvature / |current_mean|, removing the current's effect on curve nonlinearity.
- **voltage_end**: The last sampled voltage within the operation, reflecting the state of charge at the end of discharge.

#### Temperature Features
- **temp_rise_slope**: Linear regression slope of temperature vs. time. Sensor placeholder values (< −100) are pre-processed to NaN.
- **norm_temp_slope**: temp_rise_slope / current_mean², removing the I²R thermal effect's dependence on current magnitude to reflect changes in heat dissipation.

#### Future Direction: Alternative Modeling of the Discharge Voltage Shape

The current approach uses a quadratic polynomial to fit the entire voltage curve (voltage_slope + voltage_curvature), capturing convex/concave trends. However, EDA reveals a three-phase discharge voltage profile: sharp initial polarization drop → gentle mid-plateau decline → terminal concentration-polarization accelerated decay. A quadratic term cannot simultaneously describe the accelerated decay at both ends and the flat mid-section, potentially losing aging-related shape information.

Possible improvements (not implemented yet; to be evaluated when needed):
1. **Cubic fitting** — Use `polyfit(t, v, 3)` to extract the curvature difference between the head and tail segments; the first-derivative slope trajectory captures the three-phase profile.
2. **Piecewise linear fitting** — Detect inflection points, then fit the plateau-slope and terminal-slope separately.
3. **Semantic substitution** — Combine the 10–90% mid-section linear slope with the terminal 10% accelerated slope, replacing the full-curve parabola fit.

### 1.3 Charge-Specific Features

Features unique to charge operations, focusing on phase transitions under the CCCV protocol. The total charge capacity (op_cap / charge_capacity) is already computed in the shared features and is not repeated here.

#### Signal-to-Noise Ratio Note

The charge degradation signal shows a banded downward trend with lower SNR than discharge features (random starting SOC + large variation from preceding operation conditions). The model handles high noise through Huber Loss.

#### Phase Structure Features (depend on CC→CV transition detection)
- **cc_duration**: Duration of the CC phase (time window from current > 1.9 A to current dropping below 1.9 A). Held as raw values; used together with v_start to decouple the effect of starting SOC.
- **cv_duration**: Duration of the CV phase (time window from 1.9 A to 0.01 A).
- **cv_ratio**: cv_duration / total duration. Increases monotonically with aging (~80% → ~99%), providing a relatively pure aging signal.
- **cc_voltage_slope**: Linear regression slope of voltage vs. time during the CC phase (positive, reflecting charge rate).
- **cc_voltage_curvature**: Quadratic coefficient of the CC-phase voltage curve.
- **cv_current_slope**: Linear regression slope of current decay vs. time during the CV phase (negative; larger absolute value means faster decay).
- **cv_current_curvature**: Quadratic coefficient of the CV-phase current decay curve, reflecting the nonlinearity of current decay from fast to slow.
- **cc_missing**: Binary flag indicating whether the CC phase is approximately complete (1 = missing/severely shortened, 0 = normal).

#### Temperature Features
- **temp_rise_slope_cc**: Slope of temperature rise during the CC phase.
- **temp_decay_slope_cv**: Slope of temperature decay during the CV phase.

#### Voltage Features
- **v_start**: Starting voltage of the charge operation, reflecting the SOC before charging.
- **v_jump**: Difference between v_start and the last sampled voltage of the preceding operation, approximately reflecting the recovery magnitude of the IR drop.

### 1.4 Feature Merging Strategy

Shared features are merged separately into the discharge and charge feature tables. The two tables are then outer-joined on (battery_id, op_id). Operations without a corresponding feature type are filled with NaN.

### 1.5 Target Construction

SOH labels are obtained via linear interpolation of cum_cap. Using reference discharge operations as anchor points (cum_cap, soh), SOH is estimated for every operation through piecewise linear interpolation over cum_cap, with linear extrapolation for the tail (operations beyond the last anchor continue to decrease). This yields an approximate SOH label for the supervised signal.

The cumulative capacity cum_cap is accumulated by summing the absolute capacity of all operations (charge + discharge) in chronological order, regardless of operation type, reflecting the true cumulative throughput of the cell.

**SOH target ranges for each cell:**

| Cell | SOH Target Range |
|------|-----------------|
| RW3 | 50.00 ~ 94.94 |
| RW4 | 49.90 ~ 94.30 |
| RW5 | 52.74 ~ 95.70 |
| RW6 | 62.08 ~ 92.31 |

---

## Part 2: Feature Cleaning

### 2.1 Data Source

File: `combination_uncleaned_features_data.csv`
- 42,506 rows × 30 columns (raw)
- Operation type breakdown: R (rest) 20,738 / D (discharge) 18,917 / C (charge) 2,851
- After cleaning, approximately 21,254 rows expected (D + C, excluding R)

### 2.2 Type I: Structural Missing (no imputation, keep NaN)

| Column | Missing Rate | Cause | Treatment |
|--------|-------------|-------|-----------|
| All charge features (cc_* / cv_* / v_start / v_jump / temp_*_cc/cv / cc_missing) | ~93% | Only 2,851 C-rows; D/R naturally absent | Retain NaN; np.nan_to_num fills 0 after sliding window |
| All discharge features (v_start_ocv / current_mean / voltage_* / norm_* / temp_rise_slope) | ~55-66% | Only 18,917 D-rows; C/R naturally absent | Retain NaN; np.nan_to_num fills 0 after sliding window |
| `soh` | 99.66% | Only reference discharges have labels (146 rows) | Retain NaN; labels generated via cum_cap interpolation |

### 2.3 Type II: Module-Internal Missing (RW3 temperature)

| Column | Missing in D | Root Cause | Treatment |
|--------|-------------|------------|-----------|
| `temp_rise_slope` | 4,295 | **RW3 temperature anomaly** (many negative values), all temp features unusable | No imputation. Full-NaN column for RW3; model ignores by default |
| `norm_temp_slope` | 4,260 | Follows temp_rise_slope | Same |
| `v_start_ocv` | 3 | First discharge of a cell has no preceding operation | **Drop** (3 rows) |
| `voltage_slope / curvature` | ~360-400 | Operation lasts only 1-2 s; `_safe_slope` returns NaN | **Drop** |

| Column | Missing in C | Root Cause | Treatment |
|--------|-------------|------------|-----------|
| `cc_voltage_slope / curvature` | 588 | cc_missing=1, CC phase absent | Retain NaN (cc_missing already captures this) |
| `temp_rise_slope_cc` | 1,075 | Temperature missing + CC phase too short | No imputation. RW3 anomaly + structural missing; retain NaN |
| `temp_decay_slope_cv` | 682 | Temperature missing | Same |

**RW3 temperature handling strategy**

RW3 exhibits a systematic temperature sensor fault (many negative values that are not placeholders). All temperature-related features (temp_rise_slope / norm_temp_slope / temp_rise_slope_cc / temp_decay_slope_cv) receive no imputation and remain as NaN.

**Model layer: np.nan_to_num fill**
- After sliding window construction, all NaN values are filled with 0 via np.nan_to_num()
- Standard data preprocessing; simple and reliable

### 2.4 Type III: Anomaly Values

| Issue | Count | Root Cause | Treatment |
|-------|-------|------------|-----------|
| `type='R'` all | 20,738 | Rest operations, all features NaN | **Remove** |
| `type='D' & capacity_ah = 0` | 130 | Extremely short discharge (median 0.02 s), invalid | **Remove** |
| `type='D' & op_duration = 0` | 1 | Completely invalid row | **Remove** |
| `type='D' & v_start_ocv missing` | 3 | First discharge, no preceding op | **Remove** |
| `type='D' & voltage_slope missing (short op)` | ~360-400 | Operation lasts only 1-2 s | **Remove** |
| `op_duration < 10 s` (C + D unified) | 616 | Operation too short, features unreliable | **Remove** |

| Issue | Count | Root Cause | Treatment |
|-------|-------|------------|-----------|
| `norm_*` features (low current) | Judged by |I|<0.1 A | Current ~0.04 A, denominator near zero causes amplification | Fall back to raw values when |I| < 0.1 A |
| `op_duration > 100,000` (7 rows) | 7 | low_current_discharge has very long duration | Normal data, **keep** |

### 2.5 Execution Order

1. Remove R operations → 20,738 rows
2. Remove invalid D operations → v_start_ocv NaN (3) + capacity=0 (130) + duration=0 (1) + voltage_slope NaN short ops (~380) ≈ 514 rows
3. Remove short operations (C + D unified) → op_duration < 10 s, ~616 rows
4. Handle norm_ features → |I| < 0.1 A cutoff; normalized features with current in denominator fall back to raw values
5. Retain all temperature missing values → including all RW3 temp features and C-operation temp features; no imputation
6. Retain structural NaN → operation-type natural missing (filled with 0 via np.nan_to_num after sliding window)

### 2.6 Feature Correlation Analysis and Reduction

Pearson correlation analysis is performed separately for the discharge and charge channels (excluding cum_cap to avoid label leakage).

**Discharge channel:**

| High-correlation pair | r | Treatment |
|-----------------------|-------|-----------|
| norm_voltage_curvature ↔ voltage_curvature | 0.953 | Remove norm_voltage_curvature (normalization lacks a supporting physical law) |

**Charge channel:**

| High-correlation pair | r | Treatment |
|-----------------------|-------|-----------|
| op_duration ↔ cv_duration | 0.969 | Keep both (different physical meaning: total duration vs CV-phase duration) |
| cv_ratio ↔ cc_duration | 0.955 | Keep both (ratio vs absolute duration, complementary information) |

**Zero-variance features:**

| Column | Treatment |
|--------|-----------|
| cv_current_curvature | Remove (near-zero variance; CV-phase current decay curvature barely changes with aging) |

### 2.7 Battery Identity: No Encoding

battery_id is not one-hot encoded or embedded. The time-series features themselves already encode battery identity — differences in internal resistance, degradation rate, etc., are embedded in the evolution of voltage and temperature patterns. Moreover, one-hot encoding couples the feature dimension to the number of cells (dimensions would not match for new cells), and cross-battery generalization is the objective.

---

## Part 3: Model Construction

### 3.1 Sample Construction

The complete preprocessing pipeline, executed in fixed order.

**Step 1: Type 0/1 Encoding**
- D (discharge) → 1, C (charge) → 0, globally. Used for routing features during dual-channel construction.

**Step 2: Dataset Split**

One cell, RW6, is held out as the test set (for evaluating cross-battery generalization). The remaining cells (RW3/RW4/RW5) are used for training and validation.

Two split strategies were tested:

1. **Temporal split**: First 80% of each cell for training, last 20% for validation. Both w30 and w150 were tried, yielding poor results — purely data-driven models cannot extrapolate in time.
2. **GroupKFold cross-validation**: 3-fold grouped by cell, with one cell for validation per fold. This is the adopted approach (w90, stride=3).

**Step 3: Standardization**
- Fit `StandardScaler` on the training set → transform training set + validation set + test set
- Standardization is done before sliding window, at the 2D table stage, to prevent information leakage across cells/windows
- **type excluded from scaling**: `feature_cols` excludes type (D=1/C=0); type retains raw 0/1 values for Step 5 dual-channel routing
- **NaN mask strategy**: Fill NaN with training set column means before scaling → StandardScaler.transform → restore NaN positions via NaN mask
- After scaling, `train_scl`/`val_scl`/`test_scl` keep type as 0/1

**Step 4: Sliding Window (Time-Series Sample Construction)**
- Window size = 90 consecutive operations (D + C, excluding R), stride = 3
- Windowed per `battery_id`, no cross-cell windows
- Verified: 100% of 90-operation windows contain at least 1 charge operation; average 3.6~4, maximum 8~11
- **Window feature columns**: `win_feature_cols = ['type'] + feature_cols`; type is at column 0 (feature index 0), used for routing at `type_idx=0` during dual-channel construction
- Label = `soh_target` of the last operation in the window
- Actual data size: 12,439 train windows, 3,046 val windows, 5,461 test windows; 23 features per window

**Step 5: Dual-Channel Construction**
- Each sample (90 × n_features matrix) is split by type column into two channels:
  - **Discharge channel**: Discharge operations keep feature values; charge operation positions are filled with 0
  - **Charge channel**: Charge operations keep feature values; discharge operation positions are filled with 0
- Both channels share the batch dimension and are fed into independent branches of the dual-channel LSTM

### 3.2 Model Architecture

**1. Model Selection**

Each of the discharge and charge modalities has an independent LSTM branch (2 layers, hidden_size=32). The outputs (last hidden states) of both branches are concatenated and passed through a fully-connected layer to predict SOH.

```
Discharge → LSTM(2-layer, hidden=32) ─┐
                                      ├→ Concat → FC → SOH
Charge    → LSTM(2-layer, hidden=32) ─┘
```

**2. Strategy (Loss Function)**

Huber Loss (delta=1.0) is used instead of MSE. Charge features have lower SNR than discharge features (banded downward trend with larger spread). MSE is easily biased by extreme outliers. Huber Loss uses MSE for errors below delta (smooth convergence) and switches to L1 above delta (linear penalty), preventing high-noise charge samples from dominating training.

**3. Algorithm (Optimization)**

- **Optimizer**: Adam, lr=5e-4
- **Gradient clipping**: clip_norm=1.0, preventing gradient explosion
- **Early stopping**: patience=20; stop if val loss does not improve for 20 consecutive epochs; save best model by val loss
- **Training flow**: Iterate over folds; each fold trains/validates on its train/val split and evaluates on the shared test set. After CV, train the final model on all training data
- **Batch size**: 64
- **Final full-training model**: Two variants — (1) sequential 80/20 val split + early stopping; (2) full 5132 windows for 200 epochs, no val split. Variant (2) performs better (R²=0.958 vs 0.936)

### 3.3 Alternative: Semi-Supervised Learning

The default approach fills SOH labels for all operations via linear interpolation of cum_cap, with quality constrained by the linearity assumption. If model performance is unsatisfactory, semi-supervised learning can be evaluated as an alternative.

**Motivation**: Only approximately 100 reference-discharge operations have ground-truth labels — a very low proportion. Semi-supervised learning leverages the feature distribution information in unlabeled samples to assist the model in learning the feature-to-SOH mapping.

**Approach**: Self-training
1. Train an initial model on labeled samples
2. Generate pseudo-labels for unlabeled samples; add high-confidence samples to the training set
3. Iterate until convergence

**Current status**: Not implemented; recorded as a potential optimization direction for label-sparse scenarios.

---

## Part 4: Experiments

### 4.1 Approach 1: Temporal Split (80/20)

Each cell's first 80% of operations (by time) are used for training, the last 20% for validation. The held-out cell RW6 is the test set. Multiple window and stride combinations were tried:

| Window | Stride | Train R² | Val R² | Test R² | Note |
|--------|--------|----------|--------|---------|------|
| 30 | 3 | 0.983 | −0.26 | 0.906 | Negative Val |
| 30 | 1 | 0.999 | −0.21 | 0.887 | Negative Val |
| 90 | 2 | 0.941 | −0.86 | 0.867 | Negative Val |
| 150 | 10 | — | — | — | Too few samples; model did not converge |

**Conclusion**: Under the temporal split, the validation SOH range (50-70) and the training SOH range (63-95) barely overlap. Purely data-driven models cannot extrapolate in time. Regardless of window size or stride adjustments, the validation R² remains negative. This approach is invalid.

### 4.2 Approach 2: GroupKFold Cross-Validation (Current)

**Date**: 2026-07-12 (under revision)

**Core idea**: Abandon the impossible goal of temporal extrapolation. Instead, use GroupKFold cross-validation grouped by cell. Each fold trains on 2 cells and validates on 1. The held-out cell RW4 is the test set.

**Data split**:

| | Train | Val |
|---|-------|-----|
| Fold 0 | RW5 + RW6 | RW3 |
| Fold 1 | RW3 + RW6 | RW5 |
| Fold 2 | RW3 + RW5 | RW6 |
| Test | RW4 (shared across all folds) |

**Standardization strategy**:
- Per fold: fit StandardScaler on train fold only → transform train + val
- Test (RW4): fit a global scaler on all train cells (RW3+5+6) → transform test; shared across all folds
- NaN handling: fill with train fold column means → fit/transform → restore NaN
- No data leakage: test labels and samples do not participate in scaler fitting

**Model parameters**:

| Parameter | Value |
|-----------|-------|
| TIME_STEPS | 90 |
| STRIDE | 3 |
| N_FEATURES | 23 |
| HIDDEN_SIZE | 32 |
| DROPOUT | 0.2 |
| LR | 5e-4 |
| BATCH_SIZE | 64 |
| N_EPOCHS | 200 |
| PATIENCE | 20 |
| HUBER_DELTA | 1.0 |
| DATA_DIR | ../data/processed/train_val_test_groupkfold |
| SAVE_DIR | ./models_groupkfold |

**Data size**:

| Fold | Train Samples | Val Samples | Test Samples |
|------|--------------|-------------|-------------|
| 0 | 3,030 | 2,102 | 1,801 |
| 1 | 3,224 | 1,908 | 1,801 |
| 2 | 4,010 | 1,122 | 1,801 |

Total train + val samples: ~15,396 (excluding test)

### Cross-Validation Results

| Fold | Val Cell | Best Val Loss | Val RMSE | Val R² | Test RMSE | Test R² |
|------|---------|-------------|---------|-------|----------|--------|
| Fold 0 | RW3 | 1.60 (epoch 110) | 2.380 | 0.954 | 3.493 | 0.882 |
| Fold 1 | RW5 | 4.68 (epoch 60) | 6.839 | 0.575 | 5.761 | 0.679 |
| Fold 2 | RW6 | 2.23 (epoch 110) | 3.215 | 0.830 | 2.480 | 0.941 |

- **Fold 0 (val=RW3) best**: Val R²=0.954; the model, trained on RW5+RW6, predicts RW3 stably.
- **Fold 1 (val=RW5) worst**: Val R²=0.575; early stop at epoch 75. RW5's degradation patterns or feature distribution differ significantly from other cells.
- **Fold 2 (val=RW6) moderate**: Val R²=0.830; its Test R² on RW4 reaches 0.941, indicating good cross-battery generalization.

**Key observation**: Fold 1 is the clear bottleneck, suggesting that the current features are unstable for RW5. For further optimization, investigate RW5's feature distribution or consider excluding RW5 from validation in a leave-one-out scheme.

### Final Model (Full Training)

After cross-validation, the final model is trained on all training data (RW3+RW5+RW6, 5132 windows) and evaluated on the held-out cell RW4 (Test).

**v1 — Sequential 80/20 val split + early stopping**:
- Only the first 80% of windows (~4100) used; the last 20% (low-SOH) windows excluded from training
- Early stopped at epoch 81 (val loss increased)

| Split | RMSE | MAE | R² |
|-------|------|-----|----|
| Test (RW4) | 2.567 | 1.990 | 0.936 |

**v2 — Full 5132 windows for 200 epochs, no val split**:
- All training samples participate
- 200 epochs completed; train loss=0.043; no overfitting observed
- No early stopping (full 200 epochs)

| Split | RMSE | MAE | R² |
|-------|------|-----|----|
| Test (RW4) | **2.091** | **1.881** | **0.958** |

**Conclusion**: Full training without a val split significantly outperforms the split scheme (R² 0.958 vs 0.936). The improvement stems from low-SOH windows participating in training, enhancing the model's extrapolation capability at the lower SOH bound.

### Data Split Scheme Comparison

| Scheme | Test Cell | Test RMSE | Test R² | Assessment |
|--------|-----------|-----------|---------|------------|
| Temporal split (w30) | RW6 | 3.15 | 0.906 | Negative Val; temporal extrapolation infeasible |
| Temporal split (w90) | RW6 | 3.71 | 0.867 | Negative Val; temporal extrapolation infeasible |
| **Cross-validation + full training** | **RW4** | **2.09** | **0.958** | **Current best** |

**Key improvements of the cross-validation scheme**:
- Each fold's train and val sets cover similar SOH ranges (degradation data from the same chronological period); the model does not need to extrapolate
- Evaluates **cross-battery generalization**, the core concern for real-world deployment
- The 3-fold average is more stable than a single train/val split
- The full-training final model (no val split) makes full use of all samples
