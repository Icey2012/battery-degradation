# Battery Degradation Prediction 🔋

基于物理特征体系 + 双通道 LSTM 的锂电池健康状态（SOH）预测模型。

## Overview

电池退化是电动汽车和储能系统寿命管理的关键指标。本项目从电池的物理化学特性出发构造特征，配合双通道 LSTM 模型实现精准的 SOH 预测。

**核心思路**：项目并非一步到位。早期方案将所有充放电数据当作单一时间序列处理，R² 为负值——模型完全无法捕捉退化信号。

分析根因后发现：充电和放电遵循完全不同的电化学过程（充电是锂离子嵌入，放电是脱嵌），两者的电压曲线、内阻变化、温度响应模式截然不同。将两类数据混在一起，信号互相抵消，模型学到的是噪声而非退化模式。

改进方案是将充电（C）与放电（D）操作视为两种物理模式不同的时间序列，分别构造特征后作为双通道 LSTM 的输入，各自独立提取退化信号后拼接输出 SOH。这一改动将 R² 从负值提升至 0.958。

精准的 SOH 预测能够优化电池全生命周期管理，为车企降低保修成本，并提升退役电池梯次利用的估值准确性。

**关键成果**：在留出电池上达到 **R²=0.958，RMSE=2.09**。

![SOH 预测值与真实值对比](images/soh_prediction.png)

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
├── config/         # 模型配置
├── notebooks/      # EDA、特征工程、训练 notebook
├── scripts/        # 特征工程 & 推理流水线
├── models/         # 训练好的模型权重
├── images/         # 结果可视化图
└── data/           # 原始 & 处理后数据
```

<details>
<summary>完整目录结构（点击展开）</summary>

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

时间切分方案全部失效，原因在于验证集与训练集的 SOH 分布不重叠——模型无法外推到未见过的退化程度。只有留出电池的交叉验证方案才能产生泛化可用的结果。详见 `二期方案报告.md` Part 4。

## 快速开始

```bash
cd /Users/iceyfan/Desktop/Deep_Learning_Icey/Battery_Degradation

python scripts/run_inference.py \
    --metadata data/raw/battery_metadata.csv \
    --timeseries data/raw/battery_timeseries.csv \
    --model models/groupkfold/best_model_final_fulltrain.pth \
    --show
```

运行结束后会输出一张 SOH 预测值与真实值的对比图，保存为 `prediction_results.png`。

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
