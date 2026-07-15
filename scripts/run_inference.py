#!/usr/bin/env python3
"""
Battery SOH Prediction — User Entry Point.

Reads battery_metadata.csv + battery_timeseries.csv, runs
feature engineering and model inference, outputs SOH predictions.

Usage:
    python run_inference.py --metadata <path> --timeseries <path> [--model <path>] [--scaler <path>] [--output <path>]

Example:
    python run_inference.py \\
        --metadata ../data/raw/battery_metadata.csv \\
        --timeseries ../data/raw/battery_timeseries.csv \\
        --model ../models/groupkfold/best_model_final_fulltrain.pth \\
        --output results.csv
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

# Project root (one level up from scripts/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from feature_engineering import build_pipeline
from inference import load_model, predict_soh


def main():
    parser = argparse.ArgumentParser(description='Battery SOH Prediction')
    parser.add_argument('--metadata', required=True,
                        help='Path to battery_metadata.csv')
    parser.add_argument('--timeseries', required=True,
                        help='Path to battery_timeseries.csv')
    parser.add_argument('--model', default=None,
                        help='Path to model .pth file (default: project default fulltrain model)')
    parser.add_argument('--scaler', default=None,
                        help='Path to StandardScaler .pkl file')
    parser.add_argument('--output', default=None,
                        help='Output CSV path (default: soh_predictions.csv in current dir)')
    parser.add_argument('--show', action='store_true',
                        help='Print predictions to stdout')
    args = parser.parse_args()

    # Set defaults relative to project root
    if args.model is None:
        args.model = os.path.join(PROJECT_ROOT, 'models', 'groupkfold',
                                  'best_model_final_fulltrain.pth')
    if args.output is None:
        args.output = 'soh_predictions.csv'

    # Validate files
    for f in [args.metadata, args.timeseries, args.model]:
        if not os.path.exists(f):
            print(f"❌ File not found: {f}")
            sys.exit(1)

    # Run inference
    print(f"📊 Loading data: {os.path.basename(args.metadata)}, {os.path.basename(args.timeseries)}")
    X_d, X_c, _ = build_pipeline(args.metadata, args.timeseries, scaler_path=args.scaler)
    print(f"✅ Sequences built: {X_d.shape[0]} windows, shape {X_d.shape}")

    print(f"📦 Loading model: {os.path.basename(args.model)}")
    model = load_model(args.model)
    print("✅ Model loaded")

    print("🔮 Predicting SOH...")
    soh_pred = predict_soh(model, X_d, X_c)
    print(f"✅ Predictions: {len(soh_pred)} samples")

    # Save to CSV
    df_out = pd.DataFrame({
        'window_idx': np.arange(len(soh_pred)),
        'soh_pred': soh_pred,
    })
    df_out.to_csv(args.output, index=False)
    print(f"💾 Saved to: {args.output}")

    if args.show or len(soh_pred) <= 20:
        print("\n📋 Predictions:")
        print(df_out.to_string(index=False))


if __name__ == '__main__':
    main()
