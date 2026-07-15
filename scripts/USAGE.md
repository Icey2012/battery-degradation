# Battery SOH Prediction — Usage Guide

## 运行预测

```bash
cd /Users/iceyfan/Desktop/Deep_Learning_Icey/Battery_Degradation

python scripts/run_inference.py \
    --metadata data/raw/battery_metadata.csv \
    --timeseries data/raw/battery_timeseries.csv \
    --model models/groupkfold/best_model_final_fulltrain.pth \
    --show
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--metadata` | 必填 | metadata CSV 路径 |
| `--timeseries` | 必填 | timeseries CSV 路径 |
| `--model` | 默认 fulltrain 模型 | 模型 .pth 文件路径 |
| `--scaler` | 自动加载默认 scaler | 标准化器 .pkl 路径 |
| `--output` | soh_predictions.csv | 输出 CSV 路径 |
| `--show` | 不打印 | 加上则在终端打印预测值 |

## 输出

- `soh_predictions.csv`: `window_idx`（窗口序号）、`soh_pred`（预测 SOH 值）
- 终端也会打印（带上 `--show` 时）

## 依赖

Anaconda Python + PyTorch，无需额外安装。
