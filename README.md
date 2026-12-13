# 基于轻量级深度网络的自监督图像表征学习方法比较与优化

项目使用 Fashion-MNIST 和统一的轻量 CNN 编码器，比较自监督预训练对少标签服饰分类的影响。仓库包含种子 42 的 6 组预训练、15 组下游评价，以及固定比例与渐进式掩码的消融结果。

- [项目报告](docs/项目报告.docx)说明模型、实验设计和结果。代码目录和运行命令见下文。
- [分类结果总表](results/summary.csv)记录官方测试集的 Accuracy、Macro-F1 与下游训练耗时。
- [预训练汇总](results/pretrain/summary.csv)记录预训练损失、权重轮次与耗时。

## 实验设置

官方训练集划分为 54,000 张训练图像和 6,000 张验证图像。从训练图像中分层抽取 540 张（1%）或 5,400 张（10%）作为标注训练样本，1% 子集包含在 10% 子集内。验证集用于选模，最终指标在 10,000 张官方测试图像上计算。

| 编号 | 方法 | 命令参数 | 标签预算 |
| --- | --- | --- | --- |
| B0 | 随机编码器 | `random` | 1%、10% |
| B1 | 普通自编码器 | `ae` | 1%、10% |
| B2 | 去噪自编码器 | `dae` | 1%、10% |
| B3 | 固定 40% 掩码 | `masked_ae` | 1%、10% |
| B3a | 固定 25% 掩码 | `masked_ae --config configs/masked_ae_25.json` | 10% |
| B4 | 旋转预测 | `rotation` | 1%、10% |
| B5 | 端到端监督 CNN | `supervised`（评价入口） | 1%、10% |
| M1 | 渐进式掩码 | `progressive_masked_ae` | 1%、10% |

6 组预训练均运行 10 轮。AE、DAE 和固定掩码组使用验证目标损失最低的编码器，M1 和 B4 使用第 10 轮编码器。线性评估冻结编码器，在标注训练子集上估计特征标准化参数，上限为 200 轮。监督基线端到端训练，上限为 40 轮。两种下游训练均按验证准确率选模，早停耐心为 20 轮。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [prepare_data.py](prepare_data.py) | 数据加载、分层划分和可选的 NPZ 导出 |
| [train_pretrain.py](train_pretrain.py) | 重建与旋转预测预训练的统一入口 |
| [linear_probe.py](linear_probe.py) | 特征提取与标准化、线性分类头训练、选模和权重折回 |
| [train_supervised.py](train_supervised.py) | 端到端监督基线训练 |
| [evaluate.py](evaluate.py) | 验证和测试评价、逐样本预测、混淆矩阵与测试结果汇总 |
| [models/](models/) | 共享编码器、解码器、重建模型、旋转预测头和十分类头 |
| [utils/](utils/) | 数据、随机种子、输入扰动、训练流程、评价指标和绘图 |
| [configs/](configs/) | 公共设置与固定 25% 掩码消融配置 |
| [docs/](docs/) | 项目报告 |
| [data/](data/) | Fashion-MNIST 原始文件及 [固定划分](data/splits/seed-42.json) |
| [checkpoints/](checkpoints/) | 预训练编码器、分类模型和监督基线编码器权重 |
| [results/](results/) | 训练配置、日志、逐样本预测、重建图、分类图和汇总表 |
| [scripts/plot_comparison.py](scripts/plot_comparison.py) | 根据测试结果总表生成分类对比图 |
| [tests/](tests/) | 数据划分、模型、训练与评价的单元测试 |

## 运行方法

以下命令在项目根目录执行。安装 [requirements.txt](requirements.txt) 中的依赖后，所有入口均可使用 CPU。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 校验数据并生成划分

仓库已包含原始数据和种子 42 的划分文件。以下命令用本地数据复查并重建同一划分。

```powershell
python prepare_data.py --no-download --skip-export
```

需要导出包含图像与标签的 NPZ 时，去掉 `--skip-export`。训练和评价直接使用 `data/FashionMNIST/raw/`。

### 复核现有模型

`evaluate.py` 默认按方法、种子和标注比例读取现有分类权重，可用 `--checkpoint` 指定其他文件。以 AE 的 10% 标签结果为例。

```powershell
python evaluate.py --method ae --seed 42 --label-ratio 0.1 --device cpu --split validation
python evaluate.py --method ae --seed 42 --label-ratio 0.1 --device cpu --split test
```

评价会更新该组预测 CSV 和混淆矩阵。测试评价同时更新 `results/summary.csv` 对应记录。预测包含 `sample_id`、`true_label`、`pred_label`，可用于重算指标和配对分析。复核 B3a 时使用 `--method masked_ae --config configs/masked_ae_25.json --label-ratio 0.1`。

### 重跑训练

以下命令演示 AE 和固定 25% 掩码。运行其他预训练组时替换 `--method`。固定 25% 掩码在预训练、线性评估和测试评价三个阶段均使用同一份消融配置。

```powershell
python train_pretrain.py --method ae --seed 42 --device cpu
python linear_probe.py --method ae --seed 42 --label-ratio 0.01 --device cpu
python linear_probe.py --method ae --seed 42 --label-ratio 0.1 --device cpu

python train_pretrain.py --method masked_ae --config configs/masked_ae_25.json --seed 42 --device cpu
python linear_probe.py --method masked_ae --config configs/masked_ae_25.json --seed 42 --label-ratio 0.1 --device cpu
python evaluate.py --method masked_ae --config configs/masked_ae_25.json --seed 42 --label-ratio 0.1 --device cpu --split test
```

随机编码器可用上面 AE 的线性评估命令，将 `--method ae` 改为 `--method random`，随后用同一方法名运行 `evaluate.py`。正式监督基线通过 `--epochs 40` 设置训练上限，命令默认训练两档标签。

```powershell
python train_supervised.py --seed 42 --epochs 40 --device cpu
python evaluate.py --method supervised --seed 42 --label-ratio 0.01 --device cpu --split test
python evaluate.py --method supervised --seed 42 --label-ratio 0.1 --device cpu --split test
```

训练与评价会写入相同实验标识对应的权重和结果。需要保留本次结果时，可另存一份配置，为 `outputs.checkpoints_dir` 和 `outputs.results_dir` 指定新的仓库内目录，随后给训练和评价命令传入同一个 `--config`。

### 检查与绘图

```powershell
python -m unittest discover -s tests
python scripts/plot_comparison.py
```

预训练配置、逐轮日志与诊断图保存在 `results/pretrain/`。线性头逐轮记录保存在 `results/logs/`，监督训练摘要保存在 `results/supervised/`。结果图保存在 `results/figures/`，其中包含分类对比、掩码消融、混淆矩阵和 PCA 投影。
