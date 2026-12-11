# 自监督图像表征学习

这是一个四人协作的机器学习课程项目。项目使用 Fashion-MNIST 和轻量 CNN，比较不同自监督任务学到的图像表征，并检验渐进式掩码能否改善少标签分类表现。课程提交截止时间为 **2027 年 1 月 10 日 23:59:59**（按课程实施方案）。

**当前进度**　仓库已建立项目骨架。成员 1 已交付共享编码器、固定划分、公共种子与日志、监督基线（B5），
成员 4 已实现线性分类头、冻结编码器评价、测试预测导出和图表，随机基线 B0 与监督基线 B5 均已完成种子 42 的两档标签评估。
成员 2 的重建模块可直接使用共享编码器；成员 3 的 `rotate_batch`、`mask_ratio` 仍为占位，
接入 `train_pretrain.py` 的方法分支后即可开始 B1–B4 与 M1 的正式训练。

## 研究问题

1. 与随机初始化的编码器相比，AE、DAE、Masked AE 和旋转预测能否提高下游分类性能？
2. 在相同的编码器结构和标签预算下，重建式和预测式任务学到的表征有什么差异？
3. 当实际平均掩码比例接近时，渐进式掩码能否优于固定比例掩码？

## 实验设计

从 Fashion-MNIST 官方训练集分层划分 54,000 张训练图像和 6,000 张验证图像，保留官方的 10,000 张测试图像。预训练只读取训练图像，分类使用同一批嵌套的分层标签子集，默认比例为 **1% 和 10%**。验证集用于选模和调参，测试集用于最终评价。

各自监督方法复用同一个轻量 CNN 结构，独立预训练并输出 128 维特征。线性评估冻结编码器，只训练十分类头。直接监督基线使用相同编码器结构和标签子集进行端到端训练。

| 编号 | 方法 | 实验设置 |
| --- | --- | --- |
| B0 | 随机编码器 | 冻结随机初始化的编码器，训练线性头 |
| B1 | AE | 重建原图，使用全图 MSE |
| B2 | DAE | 给输入添加高斯噪声，重建干净图像 |
| B3 | 固定 Masked AE | 遮挡约 40% 的 4×4 像素块，仅计算遮挡区域的 MSE |
| B4 | 旋转预测 | 预测程序生成的 0°、90°、180°、270° 旋转角度类别 |
| B5 | 监督 CNN | 使用类别标签进行端到端训练 |
| M1 | 渐进式 Masked AE | 将掩码比例从 10% 线性提高到 70%，记录每轮实际比例 |

### 默认实验范围

- **主实验。** 用种子 42 跑八种方法（含固定 25% 掩码），在 1% 和 10% 标签预算下完成 15 组分类。各自监督方法统一预训练 10 轮；下游一律训练到验证集收敛并回退最优轮，线性头上限 200 轮、监督基线上限 40 轮。
- **掩码消融。** 只额外预训练一组固定 25% 掩码，在 10% 标签预算下与主实验的固定 40% 和渐进策略对比。直接复用这两组权重和分类结果。
- **结果。** 汇总 Accuracy、Macro-F1 和训练耗时，附代表性的混淆矩阵和一组重建对照图。单种子结果用于描述本次实验的观察。
- **可选扩展。** 时间允许时，优先给固定 40% 和渐进策略增加种子。100% 标签、固定 50% 和 75% 掩码、额外重建指标和表征投影也可按需要补做。

默认参数见 [configs/default.json](configs/default.json)，正式实验以各次运行保存的配置为准。预训练轮数统一为 10 轮；下游轮数不固定，由验证集早停决定，理由见 [项目状态快照](docs/项目状态快照.md) 第 3 节。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `data/`、`data/splits/` | 本地数据与训练、验证、测试及少标签子集的划分索引 |
| [models/](models/) | CNN 编码器、解码器、重建模型、旋转预测和分类头 |
| [utils/](utils/) | 数据加载、输入扰动、掩码调度、指标和绘图 |
| [configs/](configs/) | 数据、预训练和分类的初始配置 |
| [docs/](docs/) | 接口清单、成员对接说明与报告初稿 |
| `checkpoints/` | 编码器与分类头权重 |
| `results/` | 日志、预测、重建、图表与计划生成的 `summary.csv` |
| `tests/` | 数据划分、张量形状、掩码及权重加载的测试预留目录 |
| 根目录的五个 Python 脚本 | 数据准备、预训练、直接监督、线性评估与测试评价入口 |
| [requirements.txt](requirements.txt) | 方案中的 Python 依赖清单，版本在正式实验前记录 |

## 四人分工

每位成员负责自己的核心代码、实验记录、结果和报告初稿。

| 成员 | 职责 | 代码与后续交付 |
| --- | --- | --- |
| 成员 1 · wyy | 公共框架、数据处理、编码器、监督基线和集成 | `prepare_data.py`、`utils/dataset.py`、`models/encoder.py`、`train_supervised.py` 和公共配置；交付固定划分、B5 结果及数据与环境说明 |
| 成员 2 · yx | AE、DAE、固定掩码 Masked AE 和重建实验 | `models/decoder.py`、`models/autoencoder.py`、`utils/corruption.py` 和预训练重建分支；交付 B1–B3 编码器权重、重建图和指标 |
| 成员 3 · yds | 旋转预测、渐进式掩码和固定 25% 消融训练 | `models/rotation.py`、`utils/mask_scheduler.py` 和对应预训练分支；交付 B4、M1 及消融权重、掩码曲线和耗时记录 |
| 成员 4 · tfl | 线性评估、指标、可视化和报告整合 | `models/classifier.py`、`linear_probe.py`、`evaluate.py`、`utils/evaluation.py`、`utils/metrics.py`、`utils/visualize.py`；交付 B0 和自监督方法的分类结果、预测 CSV、对比图与汇总表 |

### 模块交接

| 接口 | 约定 |
| --- | --- |
| `Encoder.forward(x)` | 成员 1 提供。输入 `[B, 1, 28, 28]`，输出 `[B, 128]`。 |
| `Decoder.forward(z)` | 成员 2 提供。输入 `[B, 128]`，输出 `[B, 1, 28, 28]`。 |
| `make_mask(x, ratio, generator)` | 成员 2 提供给成员 3。返回 `masked_x` 和 `mask`，两者与输入同形，`mask = 1` 表示遮挡。 |
| `rotate_batch(x, generator)` | 成员 3 提供。返回旋转图像和形状为 `[B]` 的角度类别标签。 |
| `mask_ratio(epoch, total_epochs, config)` | 成员 3 提供。返回指定轮的掩码比例，轮次从 0 开始。 |
| 编码器权重 | 成员 2、3 用 PyTorch 字典交付预训练权重，包含 `encoder_state_dict`、`method`、`seed`、`config` 和 `epoch`。成员 4 可用 `--encoder-checkpoint` 指定文件。 |
| 监督基线权重 | 成员 1 使用共享的 `Classifier` 类，提交含 `encoder_state_dict`、`classifier_state_dict`、`method: supervised`、`seed`、`label_ratio` 和 `train_seconds` 的权重字典。 |
| 下游评价 | 成员 4 按固定划分、标签比例和种子产出预测及指标，与成员 1 共同维护评价配置。预测记录 `sample_id`、`true_label`、`pred_label`。 |

## 在个人电脑上运行

项目以 CPU 可运行为目标，GPU 可用于加速。Fashion-MNIST 的压缩原始文件合计约 30 MB，图像分辨率为 28×28。[数据集说明](https://github.com/zalandoresearch/fashion-mnist#readme)

### 四人配置与训练量

以下是按分工安排组内电脑的参考配置。各成员可先用 CPU 联调。硬盘建议预留约 10 GB，供虚拟环境、数据、权重和实验结果使用。

| 成员 | 单种子主要计算任务 | 电脑配置建议 |
| --- | --- | --- |
| 成员 1 | 准备数据和划分，训练 2 个标签比例的监督基线 | 4 核 CPU、8 GB 内存可作为起点。16 GB 更适合同时跑训练和开发工具，独显可选。 |
| 成员 2 | 完整训练 AE、DAE、固定 40% Masked AE 共 3 组，并生成重建结果 | 优先使用较快的多核 CPU 和 16 GB 内存。有可用 GPU 时可缩短训练时间。 |
| 成员 3 | 完整训练旋转预测、渐进式掩码和固定 25% 掩码共 3 组，复用成员 2 的固定 40% 权重 | 建议 16 GB 内存。可与成员 2 轮流使用组内较快的电脑。 |
| 成员 4 | 加载组员权重，提取冻结特征，训练线性头并汇总图表 | 4 核 CPU、8 GB 内存可作为起点，独显可选。 |

按默认配置，54,000 张图像、批量 128、保留最后一个不满批次时，每轮 422 批。主实验和消融共 6 次预训练，每次 10 轮，合计 60 轮。成员 2 和 3 各训练 3 组，可用各组的一轮实测耗时估算剩余时间。若每轮平均耗时 1–2 分钟，6 组串行预训练约需 1–2 小时，另外计入验证、数据准备和分类评估。做训练耗时对比时使用同一台电脑或记录每组的硬件差异。

### 安装与联调

组员可按各自电脑选择 CPU 版或 GPU 版 PyTorch。Windows 组员可在项目根目录用兼容的 Python 创建独立环境，例如 Python 3.13。

```powershell
python --version
python -m venv .venv
```

**CPU 版。** 在 Windows PowerShell 中安装 CPU 版 PyTorch 和 TorchVision。

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**GPU 版。** 在 PyTorch 官方安装页选择实际系统和 GPU 对应的选项，例如受支持的 NVIDIA 显卡选择 CUDA。用项目虚拟环境的 Python 执行页面给出的安装命令。在 Windows PowerShell 可将命令开头的 `pip` 或 `pip3` 换成 `.\.venv\Scripts\python.exe -m pip`。[PyTorch 官方安装页](https://pytorch.org/get-started/locally/)

装好所选版本后，再安装项目依赖并自检。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('GPU available:', torch.cuda.is_available())"
```

CPU 环境显示 `GPU available: False` 是预期结果。支持的 GPU 版环境显示 `True` 时，可给线性评估和测试入口传 `--device cuda`。默认使用 CPU。`--help` 可以查看参数。

联调先用少量样本跑 1 轮，确认数据、权重和线性评估可以衔接。正式对比先做种子 42，同一组对照保持相同的数据划分、标签子集和训练预算。线性评估在一次运行中提取一次冻结特征，后续训练轮复用这些特征。多种子复跑优先安排固定 40% 与渐进式掩码的对照。

## 命令入口

在项目根目录运行以下命令查看参数。这些入口只依赖 Python 标准库。

```powershell
python prepare_data.py --help
python train_pretrain.py --help
python train_supervised.py --help
python linear_probe.py --help
python evaluate.py --help
```

各模块接通后，先用 AE 验证数据准备 → 预训练 → 权重保存 → 线性分类 → 测试评价的流程。以下命令默认在项目根目录运行。

组员可通过 Git 提交 `checkpoints/` 中的 `.pt` 权重。实验需要的数据及划分索引、预测、日志和图表也可随代码提交，最终按课程要求整理提交包。

### 成员 4 线性评估

可运行 `python -m unittest discover -s tests`，用合成图像检查冻结权重、预测导出和汇总。

准备 torchvision 格式的 Fashion-MNIST，以及成员 1 提供的共享划分 JSON。默认读取 `data/splits/seed-42.json`，也可传 `--split-file`。JSON 使用 `validation_indices` 和 `label_indices`，索引均指向官方训练集。下面仅示例字段格式。

```json
{
  "validation_indices": [9, 10],
  "label_indices": {"0.01": [0, 1], "0.1": [0, 1, 2, 3]}
}
```

随机编码器 B0 已使用共享划分跑完 1% 和 10% 两档标签预算，测试指标见 [结果汇总](results/summary.csv)。
以下命令复跑 1% 的线性头和评估，将标签比例改为 `0.1` 即可复跑 10%。

```powershell
python linear_probe.py --method random --label-ratio 0.01 --seed 42
python evaluate.py --method random --label-ratio 0.01 --seed 42 --split validation
python evaluate.py --method random --label-ratio 0.01 --seed 42 --split test
```

换成预训练方法时，给 `linear_probe.py` 传入对应的 `--method` 和 `--encoder-checkpoint`。同一份带有 `label_ratio=None` 的预训练编码器权重可用于两档标签预算。随后用 `evaluate.py` 加载生成的分类权重，使用相同的标签比例。固定 25% 消融使用 `--method masked_ae`，训练和测试均传同一份把 `pretrain.mask.fixed_ratio` 设为 `0.25` 的 `--config`，并使用 `--label-ratio 0.1`。成员 1 的监督权重可通过 `evaluate.py --method supervised --label-ratio 0.1 --checkpoint <文件>` 评价。

线性评估按验证 Accuracy 保存最佳分类头和编码器权重。确定配置后运行 `evaluate.py --split test` 并带上相同的方法、标签比例和种子。评价会导出预测 CSV 和混淆矩阵。测试结果写入 `results/summary.csv`，同一实验复跑会更新原行。固定 25%、固定 40% 和渐进掩码三条测试结果齐全后生成消融图。`train_seconds` 记录分类训练用时，线性评估计入训练和验证特征提取。自监督预训练耗时另见对应日志。

## 进度与贡献记录

### 成员 1 模块进度

共享编码器 `Encoder`（128 维、420 352 参数）、数据准备 `prepare_data.py`、
数据访问 `utils/dataset.py`（分层划分与嵌套少标签子集）、公共种子与日志
`utils/seed.py`、`utils/logging_utils.py`、预训练公共参数 `train_pretrain.py`
以及监督基线 `train_supervised.py` 均已实现并通过测试（现为 50 个用例）。
划分文件 `data/splits/seed-42.json` 已入库：训练 54 000、验证 6 000、1% 标签 540、10% 标签 5 400。

监督基线种子 42 结果（评价协议修正后）：1% 标签 accuracy 0.8042 / Macro-F1 0.8017；
10% 标签 accuracy 0.8734 / Macro-F1 0.8715。权重与预测 CSV 已产出，
成员 4 的 `evaluate.py` 可加载同一份权重复核，数字一致。

评价协议说明：线性头与监督基线不再固定 10 轮，改为训练到验证集收敛并回退最优轮
（线性头上限 200 轮、监督基线上限 40 轮），线性头输入特征按标注训练子集标准化后在训练结束时
折回原始特征空间。修正原因与前后对比见 [项目状态快照](docs/项目状态快照.md) 第 3 节。

接口契约、可用性说明与报告初稿见：
[接口清单](docs/接口清单.md)、[成员对接说明](docs/成员对接说明.md)、
[报告初稿（2.2 节与第 3 章）](docs/报告初稿-2.2与第3章.md)。

`train_pretrain.py` 已接入成员 2 的 AE、DAE、固定掩码分支，成员 3 分支待接入。

### 成员 2 模块进度

已实现解码器 `Decoder`、支持注入编码器的 `Autoencoder`、高斯噪声
`add_gaussian_noise`、块遮挡 `make_mask` 和 `reconstruction_loss`。
AE/DAE 使用全图 MSE；Masked AE 传入掩码后仅对遮挡像素求均值。
这些模块暂按 `[0, 1]` 图像范围实现，解码器输出使用 Sigmoid，噪声后裁剪到该范围；
已确认与成员 1 的 ToTensor 预处理约定一致。

遮挡在每张图上随机选取不重复的完整块，以最接近的整数块数实现比例
（半整数向上取整）。28×28 图像共有 49 个 4×4 块，40% 对应 20 块，
实际比例为 20/49；日志应记录 `mask.mean()`。零掩码损失返回可求导的零。
显式传入 `torch.Generator` 可以复现扰动，不修改原始图片。

运行 `python -m unittest discover -s tests -p test_reconstruction.py`，
可用合成图片和测试编码器检查三种重建方法的梯度、块遮挡、噪声及损失。
测试编码器仅用于测试，不用于正式实验。

已实现 `train_pretrain.py` 的重建训练分支、最佳权重保存、重建图和实验日志。
成员 1 已于 2026-12-08 交付共享 `Encoder`、`build_pretrain_loader` 与划分文件，
`Autoencoder()` 可无参构造并已实测前向通过，重建任务可直接对接，详见
[成员对接说明](docs/成员对接说明.md)。成员 3 可先复用 `make_mask`；共同训练入口尚需协调。

- [x] 建立项目骨架、初始配置与分工表。
- [x] 确认四人分工并实现成员 4 的线性评估与结果导出。
- [x] 交付公共编码器、固定划分、种子/日志与监督基线 B5（成员 1）。
- [ ] 联调共享数据与权重接口，跑通 AE 的端到端流程。
- [ ] 完成四种基础预训练方法和监督基线。
- [ ] 完成主实验、渐进式掩码与比例消融。
- [ ] 复核测试结果，汇总报告并整理提交材料。

组员完成模块或交接时，更新分工表、进度及对应的运行说明。在报告中根据实际提交记录填写负责的代码文件、实验编号、结果产出和报告章节。

成员二重建训练现已接入公共框架，运行方式与交付说明见 [成员2重建交接](docs/成员2重建交接.md)。
