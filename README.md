# GDPO-original - Super Resolution with Reference-Ratio Optimization

基于GDPO (Generative Diffusion Policy Optimization)的图像超分辨率项目，加入reference-ratio SAPO-GDPO优化以提高训练稳定性。

## 项目特点

- ✅ **Reference-ratio SAPO-GDPO优化**: 使用软门控机制避免训练后期NaN问题
- ✅ **高质量数据集**: 智能筛选古画数据集，过滤低质量图片
- ✅ **混合数据集训练**: 支持古画+DIV2K混合训练，提升泛化能力
- ✅ **在线降质**: 使用RealESRGAN降质模型生成训练对
- ✅ **自适应奖励**: 基于MANIQA和MUSIQ的质量评估

## 环境配置

```bash
conda create -n GDPO python=3.10
conda activate GDPO
pip install -r requirements.txt
```

## 数据集准备

### 古画数据集（已筛选高质量）
- 位置: `ancient_painting_train_high_quality/gt/`
- 图片数: 1106张
- 筛选标准: 分辨率≥512x512, 清晰度≥50, 边缘密度≥0.02

### DIV2K数据集
- 训练集: 800张高质量图片
- 自动从 `/root/ljr/datasets/DIV2K/DIV2K_train_HR` 加载

### 验证集
- 位置: `AncientPaintingVal/`

## 训练

### 1. 仅高质量古画训练
```bash
bash scripts/train/train_GDPOSR_reference_ratio_hq.sh
```

### 2. 高质量古画 + DIV2K混合训练（推荐⭐）
```bash
bash scripts/train/train_GDPOSR_reference_ratio_hq_mixed.sh
```
- 总图片数: 1906张 (1106古画 + 800 DIV2K)
- 训练步数: 8000
- 输出目录: `experiment/GDPOSR_reference_ratio_hq_mixed/`

## 测试推理

```bash
# 测试指定checkpoint
bash scripts/test/test_GDPOSR_reference_ratio.sh [步数]

# 例如测试5000步的模型
bash scripts/test/test_GDPOSR_reference_ratio.sh 5000
```

## Reference-Ratio优化原理

原始GDPO在训练后期容易出现NaN和权重污染。Reference-ratio版本通过引入软门控机制解决这个问题：

**原始GDPO公式:**
```
s_GDPO = Σ A_i * [-ω(ℓ_i^θ - ℓ_i^ref)]
```

**Reference-ratio SAPO-GDPO公式:**
```
s_ref-ratio = Σ A_i * log(2σ(τ±(exp[-ω(ℓ_i^θ - ℓ_i^ref)] - 1)) + ε)
```

关键参数:
- `--use_reference_ratio_gdpo`: 启用优化
- `--sapo_tau_pos=1.0`: 正优势样本温度
- `--sapo_tau_neg=1.0`: 负优势样本温度
- `--sapo_ratio_clip=20.0`: Ratio裁剪范围
- `--sapo_eps=1e-8`: 数值稳定项

## 项目结构

```
GDPO-original/
├── GDPOSR/                          # 核心代码
│   ├── train/
│   │   └── train_GDPOSR.py         # 训练主程序
│   ├── inferences/
│   │   └── test.py                  # 测试推理
│   ├── my_utils/
│   │   └── training_utils_realsr.py # 训练工具和数据加载
│   ├── modelfile/
│   │   └── GDPOSR.py               # 模型定义
│   └── losses/
│       └── grpo.py                  # 奖励函数
├── scripts/
│   ├── train/                       # 训练脚本
│   │   ├── train_GDPOSR_reference_ratio_hq.sh
│   │   └── train_GDPOSR_reference_ratio_hq_mixed.sh
│   └── test/                        # 测试脚本
│       └── test_GDPOSR_reference_ratio.sh
├── filter_ancient_paintings.py      # 数据集质量筛选工具
├── params_GDPO.yml                  # 降质参数配置
└── README.md
```

## 训练监控指标

- `loss`: GDPO损失
- `implicit_acc`: 隐式准确率
- `rewards_mean/std`: 奖励均值/标准差
- `sapo_ratio_mean/std/min/max`: Ratio统计（优化版独有）
- `sapo_gated_eta_mean/std/min/max`: Gated eta统计（优化版独有）

## 实验结果

使用reference-ratio优化后：
- ✅ 训练稳定性提升，无NaN问题
- ✅ 可完整训练5000+步
- ✅ Checkpoint权重保持有效

## 致谢

本项目基于GDPO框架，加入了reference-ratio SAPO优化机制。

## License

MIT License
