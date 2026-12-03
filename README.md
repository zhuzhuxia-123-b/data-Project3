当代人工智能实验三：CIFAR-10 图像分类

本项目使用 PyTorch 在 CIFAR-10 上训练并评估图像分类模型。实验从自行设计的五层 CNN 出发，比较数据增强、通道注意力、学习率调度和标签平滑的影响，再使用 ResNet-18 研究预训练与可训练层范围之间的关系。最后通过混淆矩阵、错分样本和 Grad-CAM 遮挡实验分析模型判断。

共完成  **21 次正式训练** ，包括 17 次自建 CNN 训练和 4 次 ResNet-18 训练。10 个检查点在官方测试集上完成评估。另使用 12 个已有 CNN 检查点，在固定的 5,000 张验证图像上评估预测置信度。实验报告单独提交，本仓库提供源码、实验记录、图表及复现说明。

## 1. 主要结果

| 模型                                | 实验设置                       |   官方测试准确率 |
| ----------------------------------- | ------------------------------ | ---------------: |
| 自建 CNN 基线                       | 三个训练种子的均值             |           82.81% |
| 自建 CNN＋余弦退火                  | 三个训练种子的均值             |           84.46% |
| ResNet-18 随机初始化                | 仅训练最后一个残差阶段和分类头 |           55.76% |
| ResNet-18 ImageNet 预训练           | 仅训练最后一个残差阶段和分类头 |           89.41% |
| ResNet-18 随机初始化                | 训练全部层                     |           86.01% |
| **ResNet-18 ImageNet 预训练** | **训练全部层**           | **92.54%** |

- **自建 CNN。** 在种子 101、202、303 上，余弦退火分别提高测试准确率 1.83、1.61、1.49 个百分点。模型参数量保持为 105,922。
- **预训练对照。** 四组 ResNet-18 均使用种子 101 和 10 轮训练预算。仅更新最后阶段时，预训练组领先 33.65 个百分点；允许全部层学习后，差距缩小至 6.53 个百分点。
- **可解释性。** 从验证集每类抽取 20 张图像，共 200 张。在其中 170 张上，遮挡 Grad-CAM 高响应区域比随机遮挡造成了更大的原预测类别得分下降。

## 2. 仓库目录

```text
.
├── README.md
├── requirements.txt
├── core.py                       # 数据划分、预处理、增强及模型结构
├── train.py                      # 单组训练、验证、检查点保存与恢复
├── evaluate.py                   # 官方测试评估、曲线、混淆矩阵、错分图与热图
├── study.py                      # 原始对照实验、验证集选模与测试结果汇总
├── run_cloud.sh                  # 云端环境检查与训练入口
├── CLOUD_README.md               # 原始云端运行说明
├── data/
│   └── split_seed314159.json     # 固定训练集与验证集索引
├── runs/
│   ├── summary.json              # 原始实验的汇总结果
│   ├── decisions.json            # 测试前确定的配置与检查点校验值
│   └── 各原始运行目录/
├── supplements/
│   └── 各补充运行目录/           # 两组 ResNet 全量训练和四组 CNN 消融
└── gradcam_validation/
    ├── validate_occlusion.py     # 200 张验证图的遮挡检验
    └── validation_occlusion.json # 逐图结果及分组统计
```

每个正式训练目录中的 `run.json` 保存配置、逐轮指标及最佳验证轮次。完成官方测试的运行另有 `evaluation/metrics.json`，其中包含测试样本数、总体准确率、每类准确率、混淆矩阵和检查点 SHA-256。仅用于验证集消融的运行保留训练记录。

## 3. 环境与数据

### 3.1 运行环境

| 用途               | 环境                                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------------------- |
| 云端正式训练与测试 | Linux、NVIDIA GeForce RTX 3080 Ti（12 GB）、Python 3.12.3、PyTorch 2.3.0+cu121、TorchVision 0.18.0+cu121 |
| 本地 CPU 复核      | Windows、Python 3.9.12、PyTorch 2.8.0、TorchVision 0.23.0                                                |

在 Windows 中打开仓库根目录，在 PowerShell 执行：

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r '.\requirements.txt'
```

以下 Windows 命令均从仓库根目录执行。已有 `.venv` 时可直接使用该环境。

### 3.2 数据划分

CIFAR-10 包含 10 类 32×32 RGB 图像。使用划分种子 `314159`，从官方训练集每类抽取 500 张作为验证集。所有模型使用相同的数据划分。

| 划分       | 样本数 | 每类数量 | 用途                         |
| ---------- | -----: | -------: | ---------------------------- |
| 训练集     | 45,000 |    4,500 | 更新模型参数                 |
| 验证集     |  5,000 |      500 | 比较配置、选择检查点         |
| 官方测试集 | 10,000 |    1,000 | 评估总体与逐类性能、分析错分 |

固定索引位于 `data/split_seed314159.json`。训练时优先选择验证准确率最高的检查点，同分时取硬标签交叉熵更低者。自建 CNN 使用 32×32 输入和 CIFAR-10 标准化，ResNet-18 使用 64×64 输入和 ImageNet 标准化。

首次运行需要联网下载 CIFAR-10，或将官方 Python 版数据提前准备在 `data/` 下。从头训练 ImageNet 预训练组还需要相应的 ResNet-18 初始权重。数据来源见 [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html)。

## 4. 下载模型权重

从本仓库 **Releases → Assets** 下载所需权重。两个附件下载后分别放入下表指定的目录，在各自目录内重命名为 `best.pt`。

| 复现目标                                | Release 附件                            | 仓库内的目标路径                                    |
| --------------------------------------- | --------------------------------------- | --------------------------------------------------- |
| 自建 CNN 的测试结果与 Grad-CAM 遮挡检验 | `cosine_s101_best.pt`                 | `runs/cosine_s101/best.pt`                        |
| 最佳 ResNet-18 的官方测试结果           | `resnet_pretrained_full_s101_best.pt` | `supplements/resnet_pretrained_full_s101/best.pt` |

两个文件的大小分别为 **436,854 字节**和 **44,805,054 字节**。如需手动校验，在 PowerShell 执行：

```powershell
Get-FileHash '.\runs\cosine_s101\best.pt' -Algorithm SHA256
Get-FileHash '.\supplements\resnet_pretrained_full_s101\best.pt' -Algorithm SHA256
```

各自的预期哈希值位于对应运行目录的 `evaluation/metrics.json`，字段名为 `checkpoint_sha256`。

## 5. 用 CPU 复核最佳模型

本节使用已训练好的权重，对 10,000 张官方测试图重新推理。为保留仓库中的云端指标，先把模型配置和权重复制到独立的本地复核目录：

```powershell
$model = '.\supplements\resnet_pretrained_full_s101'
$check = '.\local_check\resnet_pretrained_full_s101'

New-Item -ItemType Directory -Force $check | Out-Null
Copy-Item -LiteralPath "$model\run.json" -Destination $check
Copy-Item -LiteralPath "$model\best.pt" -Destination $check

& '.\.venv\Scripts\python.exe' '.\evaluate.py' --run $check --device cpu
```

新生成的指标位于 `local_check/resnet_pretrained_full_s101/evaluation/metrics.json`。本项目实际复核结果如下：

| 环境                 |   检查点 | 正确数 / 测试总数 | 准确率 |
| -------------------- | -------: | ----------------: | -----: |
| 云端 GPU 正式评估    | 第 10 轮 |    9,254 / 10,000 | 92.54% |
| Windows CPU 独立复核 | 第 10 轮 |    9,255 / 10,000 | 92.55% |

两端使用的权重 SHA-256 相同：

```text
7c3c99cb3ed3b5a21cfaf8903c0dab9cf92bd37daf2d7621ee3928b8ccb3e63d
```

逐项核对混淆矩阵，本地的鸟类正确预测数由云端的 909 增至 910，鸟被判为猫的数量由 17 减至 16，其余单元格计数一致。模型对照表统一采用云端正式评估结果。

## 6. 复现 Grad-CAM 遮挡检验

将自建 CNN 权重放到 `runs/cosine_s101/best.pt` 后，在仓库根目录运行：

```powershell
& '.\.venv\Scripts\python.exe' '.\gradcam_validation\validate_occlusion.py' '.'
```

脚本直接读取 `runs/cosine_s101/` 下的权重和训练记录，并依据 `runs/decisions.json` 校验模型与数据划分。抽样种子为 `20261201`，随机遮挡种子为 `20261202`。

每张图均以模型**遮挡前预测的类别**作为目标，比较遮挡前后该类别的原始得分（logit）。遮挡块大小为 8×8 像素，填充值为通道均值。高响应区和低响应区依据热图窗口均值选择，二者互不重叠。随机对照取同一张图上 10 个不同位置的平均降分。

| 分组       | 样本数 | 高响应区比随机区降分更多 | 高响应区比低响应区降分更多 |
| ---------- | -----: | -----------------------: | -------------------------: |
| 全部       |    200 |             170（85.0%） |               175（87.5%） |
| 原预测正确 |    171 |             144（84.2%） |               150（87.7%） |
| 原预测错误 |     29 |              26（89.7%） |                25（86.2%） |

脚本将结果写入 `gradcam_validation/validation_occlusion.json`，复跑时会更新该文件。`groups` 保存分组计数，`records` 保存逐图索引、真实类别、原预测类别、遮挡位置和各位置的得分变化。本地 CPU 复跑得到与表中一致的计数。

## 7. 从头复现训练

以下命令用于已配置 PyTorch 和 CUDA 的 Linux 环境。仓库中的 `runs/` 和 `supplements/` 已含正式实验记录。独立复跑时，从**新的空训练目录**开始，避免训练入口复用历史运行状态。

### 7.1 原始对照实验

先在仓库根目录执行下面几行，将源码和相同的数据划分复制到新的工作目录：

```bash
workdir=$(mktemp -d "$PWD/../cifar10-retrain-XXXXXX")
mkdir -p "$workdir/data"
cp core.py train.py evaluate.py study.py "$workdir/"
cp data/split_seed314159.json "$workdir/data/"
cd "$workdir"
```

再启动原始实验：

```bash
python -u study.py \
  --cnn-epochs 24 \
  --transfer-epochs 10 \
  --batch-size 128 \
  --threads 6 \
  --device cuda
```

脚本先在种子 101 上比较基线、SE 注意力、随机擦除、余弦退火、标签平滑与组合方案，再用种子 202、303 重复基线和入选方案，同时完成两组 ResNet-18 局部训练。验证集选模结束后，脚本将检查点及选择信息写入 `runs/decisions.json`，随后执行官方测试评估，输出 `runs/summary.json`。

### 7.2 ResNet-18 全量训练对照

在同一训练工作目录下，分别训练随机初始化组和 ImageNet 预训练组。两组共享数据划分、种子 101、批大小 128 和 10 轮训练预算：

```bash
python -u train.py --preset resnet-scratch --train-scope all \
  --seed 101 --epochs 10 --batch-size 128 --device cuda \
  --run supplements/resnet_scratch_full_s101

python -u train.py --preset resnet-transfer --train-scope all \
  --seed 101 --epochs 10 --batch-size 128 --device cuda \
  --run supplements/resnet_pretrained_full_s101
```

训练结束后分别评估最佳验证检查点：

```bash
python -u evaluate.py \
  --run supplements/resnet_scratch_full_s101 --device cuda

python -u evaluate.py \
  --run supplements/resnet_pretrained_full_s101 --device cuda
```

随机初始化组和预训练组的最佳验证准确率分别为 **85.94%** 和 **92.82%**，官方测试准确率分别为 **86.01%** 和 **92.54%**。

### 7.3 标签平滑与学习率调度的配对消融

原始实验已包含种子 101 的四种配置，以及种子 202、303 的基线与余弦退火记录。以下四次训练补齐其余配置。标签平滑系数为 0.1，训练预算为 24 轮：

```bash
for seed in 202 303; do
  python -u train.py --preset smoothing --seed "$seed" \
    --epochs 24 --batch-size 128 --device cuda \
    --run "supplements/smoothing_s${seed}"

  python -u train.py --preset smoothing --schedule cosine --seed "$seed" \
    --epochs 24 --batch-size 128 --device cuda \
    --run "supplements/cosine_smoothing_s${seed}"
done
```

从各次运行的 `run.json` 读取 `best_val_acc`。下表为**最佳验证准确率**：

| 训练种子   | 固定学习率 | 固定学习率＋标签平滑 |         余弦退火 | 余弦退火＋标签平滑 |
| ---------- | ---------: | -------------------: | ---------------: | -----------------: |
| 101        |     83.04% |               83.32% |           84.58% |             84.38% |
| 202        |     82.80% |               82.98% |           84.36% |             83.88% |
| 303        |     82.78% |               83.78% |           84.64% |             84.72% |
| 三种子均值 |     82.87% |               83.36% | **84.53%** |             84.33% |

固定学习率下，标签平滑在三个种子上均有提升。采用余弦退火时，加入标签平滑带来的变化分别为 −0.20、−0.48 和 +0.08 个百分点。本实验最终选择三种子平均验证准确率最高的单独余弦退火方案。

### 7.4 基础数据增强的三种子对照

在固定学习率的自建 CNN 上，保持网络结构、训练轮数、数据划分和批大小一致，比较关闭数据增强与使用随机裁剪和水平翻转时的最佳验证准确率。

| 训练种子 | 无增强 | 随机裁剪＋水平翻转 | 提升（百分点） |
| -------- | -----: | -----------------: | -------------: |
| 101      | 79.42% |             83.04% |          +3.62 |
| 202      | 79.58% |             82.80% |          +3.22 |
| 303      | 79.80% |             82.78% |          +2.98 |
| 均值     | 79.60% |             82.87% |          +3.27 |

三个种子上，基础增强都提高了验证准确率。无增强训练记录位于 `supplements/noaug_s101/run.json`、`supplements/noaug_s202/run.json` 和 `supplements/noaug_s303/run.json`。基础增强对照记录位于 `runs/baseline_s101/`、`runs/baseline_s202/` 和 `runs/baseline_s303/`。

### 7.5 标签平滑与预测置信度

对四种配置各取三个种子的最佳验证检查点，在相同的 5,000 张验证图像上计算准确率、负对数似然（NLL）和期望校准误差（ECE）。ECE 使用 10 个等宽置信度区间，按各区间样本数加权。下表为三个种子的均值。

| 配置                 | 验证准确率 | 平均置信度 | NLL ↓ | ECE ↓（百分点） |
| -------------------- | ---------: | ---------: | -----: | ---------------: |
| 固定学习率           |     82.87% |     84.65% | 0.5052 |             1.91 |
| 固定学习率＋标签平滑 |     83.36% |     75.27% | 0.5417 |             8.19 |
| 余弦退火             |     84.53% |     85.63% | 0.4583 |             1.22 |
| 余弦退火＋标签平滑   |     84.33% |     75.52% | 0.5206 |             8.83 |

固定学习率下，标签平滑使准确率提高 0.49 个百分点，但平均置信度降至 75.27%，比实际准确率低 8.09 个百分点。单用余弦退火取得了四组中最高的平均验证准确率，以及最低的 NLL 和 ECE。

评估脚本为 `supplements/calibration/evaluate_calibration.py`，逐模型及逐区间结果保存在 `supplements/calibration/calibration_results.json`。从第 7.1 节和第 7.3 节的训练得到这 12 个检查点后，可在仓库根目录运行 `python supplements/calibration/evaluate_calibration.py` 复算指标。该脚本使用 CUDA。

## 8. 报告图表与指标

报告中的四张代表性图均由 `evaluate.py` 生成，保存于 `runs/cosine_s101/evaluation/`：

| 文件              | 内容                                                        |
| ----------------- | ----------------------------------------------------------- |
| `curves.png`    | 逐轮训练与验证交叉熵、准确率                                |
| `confusion.png` | 测试集混淆矩阵计数及按行归一化结果                          |
| `errors.png`    | 主要混淆方向上的高置信错分样本                              |
| `gradcam.png`   | 相同图像、相同目标类别下基线与余弦退火 CNN 的 Grad-CAM 对照 |
| `metrics.json`  | 总体准确率、逐类准确率、混淆计数及样本索引                  |

混淆矩阵按行表示真实类别，按列表示预测类别。每类准确率等于该行对角线计数除以该类测试样本数。绘图所用自建 CNN 的种子 101 单次测试成绩为 **84.30%**；三个种子的平均测试成绩为 **84.46%**；预训练 ResNet-18 全量微调的云端正式成绩为 **92.54%**。
