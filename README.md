[🇨🇳 中文版](archive/中文报告/README.md)

# Battery Degradation Prediction 🔋

Lithium-ion battery SOH prediction model based on physics-driven feature engineering and a dual-channel LSTM.

## Overview

Battery degradation is a critical factor in the lifecycle management of electric vehicles and energy storage systems. This project constructs features grounded in the electrochemical characteristics of battery operations, feeding them into a dual-channel LSTM for accurate SOH prediction.

**Core idea**: The project was not a straight path. An early attempt treating all data as a single sequence produced negative R² — the model learned noise, not degradation.

Root cause analysis showed why: charge and discharge are fundamentally different electrochemical processes (lithium intercalation vs. deintercalation). Mixing them together canceled out the signal. The first design used a discharge-only LSTM with charge data as weak auxiliary input; it never converged reliably.

The fix was a dual-channel architecture — independent LSTM branches for charge and discharge, each with its own feature engineering pipeline. This change drove R² from negative to 0.958.

Accurate SOH prediction enables better battery lifecycle management, reducing warranty costs for EV manufacturers and improving second-life battery valuation.

**Key result**: **R²=0.958, RMSE=2.09** on held-out battery.

![SOH prediction vs ground truth](images/soh_prediction.png)

## Dataset

Public battery dataset from NASA Ames Research Center.

- **Cells**: RW3, RW4, RW5, RW6 (4 cells total)
- **Operation types**: D (discharge), C (charge), R (rest)

## Requirements

- Python 3.9+
- PyTorch
- numpy, pandas, scikit-learn

## Project Structure

```
Battery_Degradation/
├── config/         # Model configuration
├── notebooks/      # EDA, feature engineering, training notebooks
├── scripts/        # Feature engineering & inference pipelines
├── models/         # Trained model weights
├── images/         # Result visualizations
└── data/           # Raw & processed datasets
```

<details>
<summary>Full project structure (click to expand)</summary>

```
Battery_Degradation/
├── config/
│   └── config_groupkfold.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── test/
├── notebooks/
│   ├── 01_data_conversion.ipynb
│   ├── 02_data_exploration.ipynb
│   ├── 03_feature_engineering_reversion_groupkfold.ipynb
│   └── 04_model_training_reversion_groupkfold.ipynb
├── scripts/
│   ├── feature_engineering.py
│   ├── inference.py
│   ├── run_inference.py
│   ├── USAGE.md
│   └── DATA_PREPROCESSING.md
├── models/
│   └── groupkfold/
├── images/
├── archive/
└── README.md
```
</details>

## Features

23 physics-based features grouped into charge-specific, discharge-specific, and shared categories, covering voltage shape, current regime, temperature response, and phase transition structure. See `Phase2_Report.md` Part 1 for full details.

## Model

- **Architecture**: Dual-channel LSTM (independent 2-layer LSTMs for discharge and charge, hidden=32)
- **Input**: Sliding window of 90 consecutive operations × 23 features per channel
- **Output**: SOH at the 90th operation
- **Loss**: Huber Loss (delta=1.0)
- **Optimizer**: Adam (lr=5e-4) with gradient clipping (norm=1.0)
- **Early stopping**: patience=20
- **Validation**: 3-fold GroupKFold (grouped by battery)

## Training

Two-level data split:
- **Test**: Held-out battery RW4 (entirely unseen)
- **Train + Val**: RW3 + RW5 + RW6, 3-fold GroupKFold

Each fold trains on 2 batteries and validates on 1. After cross-validation, the final model is trained on all 3 batteries (5132 windows) for 200 epochs with no validation split.

## Results

| Approach | Test RMSE | Test R² |
|----------|-----------|----------|
| Temporal split (80/20) | 3.15~16.01 | −1.53~0.906 |
| **GroupKFold + full training (current)** | **2.09** | **0.958** |

All temporal-split variants fail because the validation SOH distribution does not overlap with the training range — the model cannot extrapolate beyond seen degradation levels. Only the cross-validation approach with held-out batteries produces generalizable results. See `Phase2_Report.md` Part 4.

## Quick Start

```bash
cd /Users/iceyfan/Desktop/Deep_Learning_Icey/Battery_Degradation

python scripts/run_inference.py \
    --metadata data/raw/battery_metadata.csv \
    --timeseries data/raw/battery_timeseries.csv \
    --model models/groupkfold/best_model_final_fulltrain.pth \
    --show
```

On completion, the script outputs a side-by-side comparison plot (predicted SOH vs ground truth) saved as `prediction_results.png`.

See `scripts/USAGE.md` for details.

## Related Documents

- `EDA.ipynb` — Exploratory data analysis (Chinese)
- `archive/中文报告/EDA_Report.ipynb` — Exploratory data analysis (English)
- `Phase1_Report.md` — Initial feature engineering and model plan (deprecated)
- `Phase2_Report.md` — Current complete plan (features, cleaning, model, experiments)

## License

MIT

## Acknowledgments

- NASA Ames Prognostics Center of Excellence
- [Battery Data Set](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
