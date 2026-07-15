# Battery Degradation Prediction 🔋

基于物理特征体系 + 双通道 LSTM 的锂电池健康状态（SOH）预测模型。

## Overview

电池退化是电动汽车和储能系统寿命管理的关键指标。本项目从电池的物理化学特性出发构造特征，配合双通道 LSTM 模型实现精准的 SOH 预测。

**核心思路**：将充电（C）与放电（D）操作视为两种物理模式不同的时间序列，分别构造特征后作为双通道 LSTM 的输入，各自独立提取退化信号后拼接输出 SOH。

**关键成果**：在留出电池上达到 **R²=0.958，RMSE=2.09**。

## Dataset

原始数据来源：NASA Ames 研究中心公开电池数据集。

- **电池列表**：RW3、RW4、RW5、RW6（共 4 颗）
- **操作类型**：D（放电）、C（充电）、R（静置）

## Requirements

- Python 3.9+
- PyTorch
- numpy, pandas, scikit-learn

## Project Structure

```
Battery_Degradation/
├── config/
│   └── config_groupkfold.py       # 当前方案配置（TIME_STEPS=90, HIDDEN_SIZE=32）
├── data/
│   ├── raw/
│   │   ├── battery_metadata.csv    # 电池元数据
│   │   └── battery_timeseries.csv  # 充放电时序数据
│   ├── processed/
│   │   ├── combination_uncleaned_features_data.csv  # 清洗前特征
│   │   ├── combination_cleaned_features_data.csv    # 清洗后特征
│   │   ├── train_val_test_groupkfold/               # GroupKFold 数据（当前）
│   │   ├── train_val_test_w30/                      # w30 对照组数据
│   │   ├── train_val_test_w150/                     # w150 对照组数据
│   │   └── train_val_test_w90_last20/               # w90_last20 对照组数据
│   └── test/                       # 推理用测试数据
├── notebooks/
│   ├── 01_data_conversion.ipynb              # 数据格式转换
│   ├── 02_data_exploration.ipynb             # 探索性数据分析
│   ├── 03_feature_engineering_reversion_groupkfold.ipynb  # 特征工程
│   └── 04_model_training_reversion_groupkfold.ipynb       # 模型训练
├── scripts/
│   ├── feature_engineering.py    # 特征工程脚本
│   ├── inference.py              # 模型推理
│   ├── run_inference.py          # 推理入口
│   ├── USAGE.md                  # 推理使用说明
│   └── DATA_PREPROCESSING.md     # 数据处理说明
├── models/
│   └── groupkfold/               # 训练好的模型权重 + scaler
├── archive/
│   ├── notebooks/                # 归档 notebook（历史迭代）
│   ├── config/                   # 归档配置（w30/w150/w90_last20）
│   ├── models/                   # 归档模型权重
│   ├── archive/                  # 深层归档
│   └── 中文报告/                 # 中文版报告
├── EDA.ipynb                      # 探索性数据分析
├── Phase1_Report.md               # 初次方案文档（英文）
├── Phase2_Report.md               # 本期方案文档（英文）
├── 一期方案报告.md               # 初次方案文档（中文）
├── 二期方案报告.md               # 本期方案文档（中文）
└── README.md
```

## Features

共 23 个物理特征，按充电/放电/共有三类分组，涵盖电压曲线形态、电流工况、温度响应和阶段结构信息。详见 `二期方案报告.md` Part 1 特征工程。

## Model

- **架构**: 双通道 LSTM（放电 + 充电各独立 2 层 LSTM，hidden=32）
- **输入**: 90 个连续操作的滑动窗口 × 23 个特征（每个通道）
- **输出**: 第 90 个操作的 SOH 预测值
- **Loss**: Huber Loss（delta=1.0）
- **优化器**: Adam（lr=5e-4），梯度裁剪（clip_norm=1.0）
- **早停**: patience=20
- **验证策略**: GroupKFold 3 折交叉验证（按电池分组）

## Training

数据划分采用两层策略：
- **测试集**：留出电池 RW4（完全未见过的电池）
- **训练+验证**：RW3 + RW5 + RW6，3 折 GroupKFold

每折以 2 颗电池训练、1 颗电池验证。交叉验证完成后，使用全量 3 颗电池 5132 个窗口训满 200 epoch 作为最终模型。

## Results

| 方案 | Test RMSE | Test R² |
|------|-----------|----------|
| 时间切分（前80%/后20%） | 3.15~16.01 | −1.53~0.906 |
| **交叉验证 + 全量训练（当前）** | **2.09** | **0.958** |

时间切分方案因验证集与训练集 SOH 区间不重叠全部失效，仅交叉验证方案有效。详见 `二期方案报告.md` Part 4。

## Usage

```bash
cd /Users/iceyfan/Desktop/Deep_Learning_Icey/Battery_Degradation

python scripts/run_inference.py \
    --metadata data/raw/battery_metadata.csv \
    --timeseries data/raw/battery_timeseries.csv \
    --model models/groupkfold/best_model_final_fulltrain.pth \
    --show
```

详见 `scripts/USAGE.md`。

## 相关文档

- `EDA.ipynb` — 探索性数据分析（中文）
- `archive/中文报告/EDA_Report.ipynb` — 探索性数据分析（英文）
- `一期方案报告.md` — 初次特征工程与模型方案（已废弃）
- `二期方案报告.md` — 本期完整方案（特征工程、清洗、模型构造、实验结果）

## License

MIT

## Acknowledgments

- NASA Ames Prognostics Center of Excellence
- [Battery Data Set](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
