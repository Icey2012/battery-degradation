# Battery Degradation Prediction 🔋

Lithium-ion battery SOH prediction model based on physics-driven feature engineering and a dual-channel LSTM.

## Overview

Battery degradation is a critical factor in the lifecycle management of electric vehicles and energy storage systems. This project constructs features grounded in the electrochemical characteristics of battery operations, feeding them into a dual-channel LSTM for accurate SOH prediction.

**Core idea**: Treat charge (C) and discharge (D) operations as two physically distinct time-series modalities. Features are engineered separately for each modality and fed into independent LSTM branches whose outputs are concatenated to predict SOH.

**Key result**: **R²=0.958, RMSE=2.09** on held-out battery.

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
├── config/
│   └── config_groupkfold.py       # Current config (TIME_STEPS=90, HIDDEN_SIZE=32)
├── data/
│   ├── raw/
│   │   ├── battery_metadata.csv    # Cell metadata
│   │   └── battery_timeseries.csv  # Time-series data
│   ├── processed/
│   │   ├── combination_uncleaned_features_data.csv  # Raw features
│   │   ├── combination_cleaned_features_data.csv    # Cleaned features
│   │   ├── train_val_test_groupkfold/               # GroupKFold data (current)
│   │   ├── train_val_test_w30/                      # w30 ablation data
│   │   ├── train_val_test_w150/                     # w150 ablation data
│   │   └── train_val_test_w90_last20/               # w90_last20 ablation data
│   └── test/                       # Test data for inference
├── notebooks/
│   ├── 01_data_conversion.ipynb              # Data format conversion
│   ├── 02_data_exploration.ipynb             # EDA
│   ├── 03_feature_engineering_reversion_groupkfold.ipynb  # Feature engineering
│   └── 04_model_training_reversion_groupkfold.ipynb       # Model training
├── scripts/
│   ├── feature_engineering.py    # Feature engineering pipeline
│   ├── inference.py              # Model inference
│   ├── run_inference.py          # Inference entry point
│   ├── USAGE.md                  # Inference usage guide
│   └── DATA_PREPROCESSING.md     # Data preprocessing notes
├── models/
│   └── groupkfold/               # Trained model weights + scaler
├── archive/
│   ├── notebooks/                # Archived notebooks (previous iterations)
│   ├── config/                   # Archived config files (w30/w150/w90_last20)
│   ├── models/                   # Archived model weights
│   ├── archive/                  # Deep archive
│   └── 中文报告/                 # Chinese version of reports
├── EDA.ipynb                      # Exploratory data analysis
├── Phase1_Report.md               # Initial plan document
├── Phase2_Report.md               # Current plan document
└── README.md
```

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

All temporal-split variants fail because the validation SOH range does not overlap with the training range. Only the cross-validation approach is effective. See `Phase2_Report.md` Part 4.

## Usage

```bash
cd /Users/iceyfan/Desktop/Deep_Learning_Icey/Battery_Degradation

python scripts/run_inference.py \
    --metadata data/raw/battery_metadata.csv \
    --timeseries data/raw/battery_timeseries.csv \
    --model models/groupkfold/best_model_final_fulltrain.pth \
    --show
```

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
