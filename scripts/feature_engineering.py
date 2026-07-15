"""
Feature Engineering Module for Battery SOH Prediction.

Input: battery_metadata.csv + battery_timeseries.csv (see DATA_PREPROCESSING.md)
Output: (X_d, X_c, y) sequences ready for model inference.

Pipeline:
    1. Load & merge raw CSV files
    2. Build common features (duration, capacity, slopes, SOH target)
    3. Build discharge-specific features (voltage shape, IR, etc.)
    4. Build charge-specific features (CCCV transition, etc.)
    5. Merge & clean (remove low-current discharge rows, outlier filtering)
    6. Standardize using a saved per-column StandardScaler
    7. Sliding window → dual-channel sequences (X_d, X_c)

Usage:
    from feature_engineering import build_pipeline
    X_d, X_c = build_pipeline(
        metadata_csv='path/to/battery_metadata.csv',
        timeseries_csv='path/to/battery_timeseries.csv',
        scaler_path='path/to/full_scaler.pkl'
    )
"""

import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ============================================
# Constants (must match training config)
# ============================================
TIME_STEPS = 90
STRIDE = 3

# CC-CV transition detection
CC_TOL_V = 4.15
CC_TOL_I = 1.88
MIN_CC_PTS = 5

# Column names
ID_COLS = ['battery_id', 'op_id']
TARGET_COL = 'soh_target'


# ============================================
# 1. Load raw data
# ============================================
def load_raw_data(metadata_csv, timeseries_csv):
    """Read and merge battery metadata + timeseries CSV files."""
    meta = pd.read_csv(metadata_csv)
    ts = pd.read_csv(timeseries_csv)
    df_all = ts.merge(meta, on=['battery_id', 'op_id'], suffixes=('', '_meta'))
    return df_all, meta, ts


# ============================================
# 2. Common features (per operation)
# ============================================
def _per_op_common(group):
    t = group['rel_time'].to_numpy()
    duration = t[-1]
    cap = np.trapz(abs(group['current'].values), t) / 3600
    temp = group['temp'].to_numpy()
    if np.isnan(temp).sum() >= len(temp) - 3:
        slope = np.nan
    else:
        valid = ~np.isnan(temp)
        slope = linregress(t[valid], temp[valid])[0]
    return pd.Series({'op_duration': duration, 'capacity_ah': cap, 'temp_rise_slope': slope})


def _safe_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~np.isnan(y)
    xv, yv = x[valid], y[valid]
    if len(xv) < 3 or xv.ptp() < 1e-10:
        return np.nan
    return linregress(xv, yv)[0]


def _fit_voltage_shape(t, v):
    if len(t) < 4:
        return _safe_slope(t, v), np.nan
    try:
        coeffs = np.polyfit(t, v, 2)
        return coeffs[1], 2 * coeffs[0]
    except (np.linalg.LinAlgError, ValueError):
        return _safe_slope(t, v), np.nan


def build_common_features(df_all, meta):
    """Build per-operation common features: duration, capacity, temp slope,
       and per-battery factory capacity / cumulative capacity / SOH."""
    # Per-op common features
    common = (
        df_all.groupby(['battery_id', 'op_id'])
        .apply(_per_op_common, include_groups=False)
        .reset_index()
        .sort_values(['battery_id', 'op_id'])
        .reset_index(drop=True)
    )
    # Factory capacity from low-current discharge
    low_cur = df_all[df_all['comment'] == 'low current discharge at 0.04A']
    if not low_cur.empty:
        low_cap = (
            low_cur.groupby(['battery_id', 'op_id'])
            .apply(lambda g: np.trapz(abs(g['current'].values), g['rel_time'].values) / 3600)
            .reset_index(name='factory_cap')
        )
        factory_cap = low_cap.loc[
            low_cap.groupby('battery_id')['op_id'].idxmin(),
            ['battery_id', 'factory_cap']
        ]
        common = common.merge(factory_cap, on='battery_id', how='left')
    else:
        common['factory_cap'] = np.nan

    # Cumulative capacity
    common['cum_cap'] = common.groupby('battery_id')['capacity_ah'].cumsum()

    # SOH for reference discharge only
    ref_ops = meta[meta['comment'] == 'reference discharge'][['battery_id', 'op_id']].drop_duplicates()
    ref_ops['is_ref'] = True
    common = common.merge(ref_ops, on=['battery_id', 'op_id'], how='left')
    common['soh'] = np.where(
        common['is_ref'] == True,
        common['capacity_ah'] / common['factory_cap'],
        np.nan
    )
    common.drop(columns=['is_ref'], inplace=True)
    return common


# ============================================
# 3. Discharge-specific features
# ============================================
def build_discharge_features(df_all):
    """Build per-operation features for discharge (type='D')."""
    df = df_all.copy()
    df.loc[df['temp'] < -100, 'temp'] = np.nan
    df_d = df[df['type'] == 'D'].copy()

    # v_start_ocv: previous op's last voltage
    prev_v = (
        df[['battery_id', 'op_id', 'voltage']]
        .groupby(['battery_id', 'op_id'])['voltage']
        .last()
        .reset_index()
        .sort_values(['battery_id', 'op_id'])
        .reset_index(drop=True)
    )
    prev_v['v_prev_last'] = prev_v.groupby('battery_id')['voltage'].shift(1)
    prev_v['v_start_ocv'] = prev_v['v_prev_last']
    d_ops = df_d[['battery_id', 'op_id']].drop_duplicates().merge(
        prev_v[['battery_id', 'op_id', 'v_start_ocv']],
        on=['battery_id', 'op_id'], how='left'
    )

    def _per_op(grp):
        t = grp['rel_time'].values
        v = grp['voltage'].values
        i = grp['current'].values
        temp_vals = grp['temp'].values
        i_mean = i.mean()
        v_slope, v_curv = _fit_voltage_shape(t, v)
        v_min = v.min()
        norm_v_drop = (v[0] - v_min) / i_mean if i_mean > 1e-6 else np.nan
        norm_v_slope = v_slope / i_mean if i_mean > 1e-6 else np.nan
        norm_v_curv = v_curv / i_mean if i_mean > 1e-6 else np.nan
        t_slope = _safe_slope(t, temp_vals)
        norm_t_slope = (
            t_slope / (i_mean ** 2)
            if (i_mean > 1e-6 and not np.isnan(t_slope))
            else np.nan
        )
        v_end = v[-1]
        return pd.Series({
            'current_mean': i_mean,
            'voltage_slope': v_slope,
            'voltage_curvature': v_curv,
            'norm_voltage_drop': norm_v_drop,
            'norm_voltage_slope': norm_v_slope,
            'norm_voltage_curvature': norm_v_curv,
            'norm_temp_slope': norm_t_slope,
            'voltage_end': v_end,
        })

    features = (
        df_d.groupby(['battery_id', 'op_id'], group_keys=False)
        .apply(_per_op, include_groups=False)
        .reset_index()
    )
    result = d_ops.merge(features, on=['battery_id', 'op_id'], how='left')
    result['type'] = 'D'
    return result


# ============================================
# 4. Charge-specific features (CCCV)
# ============================================
def _per_op_charge(grp):
    t = grp['rel_time'].values
    v = grp['voltage'].values
    i = grp['current'].values
    temp_vals = grp['temp'].values
    abs_i = np.abs(i)
    v_start = v[0]

    # CC->CV switch detection
    mask = (v >= CC_TOL_V) & (abs_i < CC_TOL_I)
    match = np.where(mask)[0]
    if len(match) == 0:
        cc_switch = len(v)
        cc_missing = 0
    elif match[0] < MIN_CC_PTS:
        cc_switch = 0
        cc_missing = 1
    else:
        cc_switch = match[0]
        cc_missing = 0

    # CC stage features
    cc_t, cc_v = t[:cc_switch], v[:cc_switch]
    if cc_switch >= MIN_CC_PTS:
        cc_duration = cc_t[-1] - cc_t[0]
        if len(cc_t) >= 4:
            try:
                coeffs = np.polyfit(cc_t, cc_v, 2)
                v_cc_slope, v_cc_curv = coeffs[1], 2 * coeffs[0]
            except (np.linalg.LinAlgError, ValueError):
                v_cc_slope, v_cc_curv = _safe_slope(cc_t, cc_v), np.nan
        else:
            v_cc_slope, v_cc_curv = _safe_slope(cc_t, cc_v), np.nan
    else:
        cc_duration, v_cc_slope, v_cc_curv = np.nan, np.nan, np.nan

    # CV stage features
    cv_t, cv_i = t[cc_switch:], i[cc_switch:]
    if len(cv_t) >= 3:
        cv_duration = cv_t[-1] - cv_t[0]
        i_decay_slope = _safe_slope(cv_t, cv_i)
        i_decay_curv = np.nan
        try:
            coeffs = np.polyfit(cv_t, cv_i, 2)
            i_decay_curv = 2 * coeffs[0]
        except (np.linalg.LinAlgError, ValueError):
            pass
    else:
        cv_duration, i_decay_slope, i_decay_curv = np.nan, np.nan, np.nan

    duration = t[-1]
    cap = np.trapz(abs(i), t) / 3600
    q_cc = np.trapz(abs(i[:cc_switch]), t[:cc_switch]) / 3600 if cc_switch >= MIN_CC_PTS else np.nan
    temp_slope = _safe_slope(t, temp_vals)
    return pd.Series({
        'v_start': v_start, 'v_end': v[-1], 'v_max': v.max(),
        'duration': duration, 'capacity_ah': cap,
        'q_cc': q_cc, 'q_cv': cap - q_cc if not np.isnan(q_cc) else np.nan,
        'cc_duration': cc_duration, 'cv_duration': cv_duration,
        'v_cc_slope': v_cc_slope, 'v_cc_curv': v_cc_curv,
        'i_decay_slope': i_decay_slope, 'i_decay_curv': i_decay_curv,
        'cc_missing': cc_missing,
        'temp_rise_slope': temp_slope,
    })


def build_charge_features(df_all):
    df = df_all.copy()
    df_c = df[df['type'] == 'C'].copy()
    if df_c.empty:
        return pd.DataFrame()
    out = (
        df_c.groupby(['battery_id', 'op_id'])
        .apply(_per_op_charge, include_groups=False)
        .reset_index()
    )
    out['type'] = 'C'
    return out


# ============================================
# 5. Merge and clean
# ============================================
def _interp_soh(grp):
    mask = grp['soh'].notna()
    anchors = grp.loc[mask, ['cum_cap', 'soh']].drop_duplicates().sort_values('cum_cap')
    xa, ya = anchors['cum_cap'].values, anchors['soh'].values
    x = grp['cum_cap'].values
    y = np.interp(x, xa, ya)
    if len(xa) >= 2:
        slope = (ya[-1] - ya[-2]) / (xa[-1] - xa[-2])
        tail = x > xa[-1]
        y[tail] = ya[-1] + slope * (x[tail] - xa[-1])
        head = x < xa[0]
        slope_head = (ya[1] - ya[0]) / (xa[1] - xa[0])
        y[head] = ya[0] + slope_head * (x[head] - xa[0])
    grp = grp.copy()
    grp[TARGET_COL] = y
    return grp


def merge_and_clean(df_all, common, discharge, charge, meta):
    """Merge all feature sets, interpolate SOH, clean outliers."""
    # Merge discharge + charge features by operation
    d_clean = discharge.drop(columns=['current_mean', 'current_std', 'v_start_ocv'], errors='ignore')
    c_clean = charge.drop(columns=['capacity_ah'], errors='ignore')

    # Combine D and C features
    op_features = pd.concat([d_clean, c_clean], ignore_index=True)
    op_features = op_features.sort_values(['battery_id', 'op_id']).reset_index(drop=True)

    # Start from meta (battery_id, op_id, type) and merge up
    df_main = meta[['battery_id', 'op_id', 'type']]
    merged = df_main.merge(common, on=['battery_id', 'op_id'], how='left') \
                     .merge(op_features, on=['battery_id', 'op_id'], how='left',
                            suffixes=('', '_dup'))
    # Drop duplicate columns from merge
    dup_cols = [c for c in merged.columns if c.endswith('_dup')]
    merged.drop(columns=dup_cols, inplace=True)

    # Fill NaN introduced by type-specific features (e.g. norm_voltage_* for D ops
    # without a reference discharge in the data slice)
    norm_cols = [c for c in merged.columns if c.startswith('norm_') or c.startswith('voltage_')]
    merged[norm_cols] = merged[norm_cols].fillna(0)

    # Interpolate SOH target
    merged = merged.groupby('battery_id', group_keys=False).apply(_interp_soh)

    # Clean: remove low-current discharge rows
    mask_low_i = (merged['type'] == 'D') & (merged['current_mean'].abs() < 0.1) if 'current_mean' in merged.columns else pd.Series(False, index=merged.index)
    merged = merged[~mask_low_i].reset_index(drop=True)

    # Remove 'soh' column (redundant with soh_target)
    if 'soh' in merged.columns:
        merged.drop(columns=['soh'], inplace=True)

    # Keep only the final feature set matching the training clean CSV
    # These are the 23 features (excluding id_cols, type, soh_target)
    final_feature_cols = [
        'op_duration', 'capacity_ah', 'temp_rise_slope', 'cum_cap',
        'v_start_ocv', 'current_mean',
        'voltage_slope', 'voltage_curvature',
        'norm_voltage_drop', 'norm_voltage_slope',
        'norm_temp_slope', 'voltage_end',
        'cc_duration', 'cv_duration', 'cv_ratio',
        'v_start', 'v_jump',
        'cc_voltage_slope', 'cc_voltage_curvature',
        'cv_current_slope', 'temp_rise_slope_cc',
        'temp_decay_slope_cv', 'cc_missing',
    ]

    keep_cols = ID_COLS + ['type', TARGET_COL] + [c for c in final_feature_cols if c in merged.columns]
    cleaned = merged[keep_cols].copy()
    return cleaned


# ============================================
# 6. Sliding window & dual-channel
# ============================================
def build_windows(df, time_steps, stride, feature_cols, target_col):
    """Slide window over sorted (battery_id, op_id) within each battery."""
    X_list, y_list = [], []
    for bat, grp in df.groupby('battery_id'):
        vals = grp.sort_values('op_id')[feature_cols].values
        tgt = grp[target_col].values
        n = len(vals)
        for i in range(0, n - time_steps + 1, stride):
            X_list.append(vals[i:i + time_steps])
            y_list.append(tgt[i + time_steps - 1])
    return np.array(X_list), np.array(y_list)


def build_dual_channel(X, type_idx=0):
    """Split type embedding from features, zero-mask opposite channel."""
    type_mask = X[:, :, type_idx:type_idx + 1]
    X_other = X[:, :, type_idx + 1:]
    X_d = X_other * type_mask
    X_c = X_other * (1.0 - type_mask)
    X_d = np.nan_to_num(X_d)
    X_c = np.nan_to_num(X_c)
    return X_d, X_c


# ============================================
# 7. Full pipeline
# ============================================
def build_pipeline(metadata_csv, timeseries_csv, scaler_path=None, time_steps=TIME_STEPS, stride=STRIDE):
    """
    Run full feature engineering pipeline.

    Parameters
    ----------
    metadata_csv : str
        Path to battery_metadata.csv
    timeseries_csv : str
        Path to battery_timeseries.csv
    scaler_path : str or None
        Path to saved StandardScaler .pkl file.
        If None, fit a new scaler on the input data (for training usage).
    time_steps : int
        Sliding window length (default 90).
    stride : int
        Sliding window stride (default 3).

    Returns
    -------
    X_d : np.ndarray, shape (n_windows, time_steps, n_features)
    X_c : np.ndarray, shape (n_windows, time_steps, n_features)
    y : np.ndarray or None, shape (n_windows,)
        SOH target. Returns None if 'soh_target' column is not present (inference mode).
    """
    # 1-5: Feature extraction (mirrors training notebook)
    df_all, meta, ts = load_raw_data(metadata_csv, timeseries_csv)
    common = build_common_features(df_all, meta)
    discharge = build_discharge_features(df_all)
    charge = build_charge_features(df_all)
    cleaned = merge_and_clean(df_all, common, discharge, charge, meta)

    # Determine if SOH target is available
    has_target = TARGET_COL in cleaned.columns

    # Encode type: C→1, D→0
    cleaned['type'] = (cleaned['type'] == 'C').astype(float)

    # Feature columns (type first for dual-channel split)
    win_feature_cols = ['type'] + [c for c in cleaned.columns
                                    if c not in ID_COLS + [TARGET_COL, 'type']]

    # 6. Standardize
    feature_cols_inner = [c for c in win_feature_cols if c != 'type']

    if scaler_path and os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        expected = scaler.n_features_in_
        actual = len(feature_cols_inner)
        if actual < expected:
            # Pad missing columns with 0
            missing = expected - actual
            for c in range(missing):
                cleaned[f'_pad_{c}'] = 0.0
            feature_cols_inner = [c for c in cleaned.columns
                                   if c not in ID_COLS + [TARGET_COL, 'type']]
            win_feature_cols = ['type'] + feature_cols_inner
        elif actual > expected:
            print(f'Warning: more features ({actual}) than scaler expects ({expected}), truncating')
            feature_cols_inner = feature_cols_inner[:expected]
            win_feature_cols = ['type'] + feature_cols_inner
        # Re-sort to match scaler feature order
        cleaned = cleaned[ID_COLS + [TARGET_COL, 'type'] + feature_cols_inner].copy()
    else:
        scaler = StandardScaler()
        X_fit = cleaned[feature_cols_inner].values
        # Impute NaN with column mean for scaler fitting
        col_means = np.nanmean(X_fit, axis=0)
        inds = np.where(np.isnan(X_fit))
        X_fit[inds] = col_means[inds[1]]
        scaler.fit(X_fit)

    # Transform
    X_vals = cleaned[feature_cols_inner].values
    nan_mask = np.isnan(X_vals)
    col_means = np.nanmean(X_vals, axis=0) if nan_mask.any() else np.zeros(X_vals.shape[1])
    if nan_mask.any():
        X_vals[nan_mask] = col_means[np.where(nan_mask)[1]]
    scaled = cleaned.copy()
    scaled[feature_cols_inner] = scaler.transform(X_vals)
    scaled[feature_cols_inner] = np.where(nan_mask, np.nan, scaled[feature_cols_inner])

    # 7. Sliding window
    X_win, y_win = build_windows(scaled, time_steps, stride, win_feature_cols, TARGET_COL if has_target else None)

    # 8. Dual-channel
    X_d, X_c = build_dual_channel(X_win)

    return X_d, X_c, (y_win if has_target else None)
