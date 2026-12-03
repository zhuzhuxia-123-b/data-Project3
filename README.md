# 当代人工智能实验三 · CIFAR-10 图像分类

使用 PyTorch 在 CIFAR-10 上比较轻量 CNN 和 ResNet-18，考察数据增强、SE 注意力、学习率调度、标签平滑、预训练及训练预算。共完成 **33 次正式训练**（19 次自建 CNN、14 次 ResNet-18），对 **20 个检查点**进行官方测试评估。Word 报告按课程要求单独提交。

**最高单次测试准确率为 93.24%**，来自 ImageNet 预训练 ResNet-18，全部层参与训练，30 轮预算，种子 202。该运行的最佳验证准确率为 93.40%。其第 30 轮检查点在云端 GPU 和本地 CPU 上均正确分类 9,324/10,000 张，混淆矩阵逐格一致。相同训练方案在三个种子上的平均测试准确率为 **93.02%**。

## 1. ResNet-18 的官方测试结果

各组共享训练与验证划分、64×64 输入、ImageNet 标准化、AdamW、初始学习率 0.001 和批大小 128。10 轮与 30 轮方案均从各自的初始权重开始，余弦学习率周期与各自的预算对应。表中各次运行均按验证集选定检查点。

| 全量训练方案 | 种子 101 | 种子 202 | 种子 303 | 平均测试准确率 |
|---|---:|---:|---:|---:|
| 随机初始化，10 轮 | 86.01% | 85.37% | 86.12% | 85.83% |
| ImageNet 预训练，10 轮 | 92.54% | 92.72% | 92.52% | 92.59% |
| 随机初始化，30 轮 | 89.07% | 88.78% | 89.53% | 89.13% |
| ImageNet 预训练，30 轮 | 93.02% | **93.24%** | 92.81% | **93.02%** |

预训练相对随机初始化的平均领先幅度从 10 轮的 **6.76 个百分点**缩小到 30 轮的 **3.90 个百分点**，三个配对种子均出现同方向变化。另在种子 101、10 轮预算下仅训练最后一个残差阶段与分类头，随机初始化和预训练模型分别取得 **55.76%** 和 **89.41%**。冻结范围的比较只涉及种子 101。

## 2. 自建 CNN 与训练策略

五层 CNN 包含 105,922 个参数，使用两次最大池化、BatchNorm、ReLU、分组卷积、全局平均池化及 Dropout。训练预算 24 轮，批大小 128，优化器 AdamW，初始学习率 0.0025，权重衰减 0.0005。基础增强为反射填充后随机裁剪和水平翻转。

| 配置 | 种子 101 | 种子 202 | 种子 303 | 平均最佳验证准确率 |
|---|---:|---:|---:|---:|
| 无增强，固定学习率 | 79.42% | 79.58% | 79.80% | 79.60% |
| 基础增强，固定学习率 | 83.04% | 82.80% | 82.78% | 82.87% |
| 基础增强，固定学习率＋SE | 82.46% | 82.54% | 82.86% | 82.62% |
| 基础增强，固定学习率＋标签平滑 | 83.32% | 82.98% | 83.78% | 83.36% |
| 基础增强，余弦退火 | 84.58% | 84.36% | 84.64% | **84.53%** |
| 基础增强，余弦退火＋标签平滑 | 84.38% | 83.88% | 84.72% | 84.33% |

基础增强平均提高验证准确率 3.27 个百分点。SE 增加 2,412 个参数，三个种子的配对变化分别为 −0.58、−0.26、+0.08 个百分点。另一项单种子对照在基础增强之上追加随机擦除，种子 101 的验证准确率为 82.70%。

在**官方测试集**上，基线三个种子的准确率为 82.47%、82.81%、83.16%，均值 82.81%；余弦退火分别为 84.30%、84.42%、84.65%，均值 **84.46%**。学习曲线、混淆矩阵、错分样本和 Grad-CAM 对照图见 [种子 101 的评估目录](runs/cosine_s101/evaluation/)。

## 3. 置信度校准与可解释性

在固定的 5,000 张验证图上，对四种配置各取三个检查点评估。NLL 为硬标签负对数似然，ECE 使用十个等宽置信度区间、按样本数加权。

| 配置 | 验证准确率 | 平均置信度 | NLL ↓ | ECE ↓（百分点） |
|---|---:|---:|---:|---:|
| 固定学习率 | 82.87% | 84.65% | 0.5052 | 1.91 |
| 固定学习率＋标签平滑 | 83.36% | 75.27% | 0.5417 | 8.19 |
| 余弦退火 | 84.53% | 85.63% | 0.4583 | 1.22 |
| 余弦退火＋标签平滑 | 84.33% | 75.52% | 0.5206 | 8.83 |

固定学习率下，标签平滑降低了平均置信度。对最高预测概率落在 90%～100% 的预测按样本数合并，固定学习率组共有 8,810 次预测进入该区间，平均置信度 98.05%，实际准确率 96.97%；加入平滑后为 5,625 次、95.93% 和 99.25%。这些是三个模型对同一验证集的预测次数，各组进入区间的图像集合可能不同。[可靠性图](supplements/calibration/reliability_diagram.png) · [逐模型及分区间统计](supplements/calibration/calibration_results.json)

Grad-CAM 遮挡检验使用种子 101 的余弦退火 CNN，从验证集每类抽取 20 张，共 200 张。对同一张图固定原预测类别，采用相同的 8×8 遮挡块和通道均值填充，随机对照取 10 个位置的平均降分。在 **170/200** 张图上，高响应区遮挡比随机遮挡降分更多；在 **175/200** 张上，高响应区遮挡比低响应区降分更多。[逐图记录](gradcam_validation/validation_occlusion.json)

## 4. 环境与数据

正式训练使用 RTX 3080 Ti（12 GB）、Linux、Python 3.12.3、PyTorch 2.3.0+cu121 和 TorchVision 0.18.0+cu121。本地复核使用 Windows、Python 3.9.12、PyTorch 2.8.0 和 TorchVision 0.23.0。Windows 环境可在仓库根目录创建：

~~~powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r '.\requirements.txt'
~~~

数据来源为 [CIFAR-10 官方数据集](https://www.cs.toronto.edu/~kriz/cifar.html)。从官方训练集按类别抽取每类 500 张作为验证集，得到 45,000 张训练图和 5,000 张验证图；官方测试集含 10,000 张图。固定划分种子为 314159，[索引文件](data/split_seed314159.json)随仓库提供。首次加载时需能下载 CIFAR-10，或在 data/ 中提前放入官方数据。检查点优先按验证准确率选取，同分时选硬标签交叉熵较低者。

## 5. 下载权重和本地评估

从 [GitHub Releases](https://github.com/zhuzhuxia-123-b/data-Project3/releases) 下载对应附件，放在项目根目录下表所示的路径。每个附件在所属运行目录中均使用文件名 best.pt。

| 发布附件名 | 下载后放置的相对路径 | 对应实验 |
|---|---|---|
| resnet_pretrained_full_30ep_s202_best.pt | supplements/resnet_pretrained_full_30ep_s202/best.pt | **当前最佳，93.24%** |
| resnet_pretrained_full_s101_best.pt | supplements/resnet_pretrained_full_s101/best.pt | 原 10 轮对照，92.54% |
| cosine_s101_best.pt | runs/cosine_s101/best.pt | 自建 CNN，84.30%；Grad-CAM 遮挡检验 |

**复核 93.24%。** 以下 PowerShell 命令使用独立目录评估，以便保留仓库里的云端结果：

~~~powershell
$model = '.\supplements\resnet_pretrained_full_30ep_s202'
$check = '.\local_check\resnet_pretrained_full_30ep_s202'
New-Item -ItemType Directory -Force $check | Out-Null
Copy-Item -LiteralPath "$model\run.json", "$model\best.pt" -Destination $check
& '.\.venv\Scripts\python.exe' '.\evaluate.py' --run $check --device cpu
~~~

该权重的 SHA-256 为 **dc2e113ccfbe663495c2ee1c1e0140df806a7ac596b5b2c209e10f2a4e3ffe2f**。预期输出包含 **official test accuracy 93.24% (n=10000)**。云端记录见 [metrics.json](supplements/resnet_pretrained_full_30ep_s202/evaluation/metrics.json)。旧的 10 轮种子 101 权重在本地 CPU 上得到 92.55%，对应云端记录 92.54%。

**复核 Grad-CAM。** 放好 cosine_s101 的权重后执行以下命令。复跑会更新脚本同目录下的 validation_occlusion.json。

~~~powershell
& '.\.venv\Scripts\python.exe' '.\gradcam_validation\validate_occlusion.py' '.'
~~~

## 6. 从头复现训练和补充评估

以下命令在装有 CUDA 版 PyTorch 的 Linux 环境中执行。为保留仓库附带的结果，先从仓库根目录创建一个独立训练目录，并复制代码及固定索引。首次训练预训练模型时需要 ImageNet 初始权重，TorchVision 可自动下载。

~~~bash
workdir=$(mktemp -d "$PWD/../cifar10-retrain-XXXXXX")
mkdir -p "$workdir/data" "$workdir/supplements/calibration"
cp core.py train.py evaluate.py study.py "$workdir/"
cp data/split_seed314159.json "$workdir/data/"
cp supplements/calibration/evaluate_calibration.py "$workdir/supplements/calibration/"
cd "$workdir"
~~~

**原始 12 次训练。** 包含 CNN 筛选、入选方案与基线的多种子复验，以及种子 101 的两组局部更新 ResNet。运行后查看 runs/summary.json 和 runs/decisions.json。

~~~bash
python -u study.py --cnn-epochs 24 --transfer-epochs 10 --batch-size 128 --threads 6 --device cuda
~~~

**补齐自建 CNN 消融。** 以下共 9 次训练，与原始记录一起形成 19 次自建 CNN 训练。补充四组平滑实验后，校准脚本可直接评估四种配置的 12 个检查点。

~~~bash
for seed in 101 202 303; do
  python -u train.py --preset baseline --augmentation none --seed "$seed" --epochs 24 --batch-size 128 --device cuda --run "supplements/noaug_s${seed}"
done

for seed in 202 303; do
  python -u train.py --preset smoothing --seed "$seed" --epochs 24 --batch-size 128 --device cuda --run "supplements/smoothing_s${seed}"
  python -u train.py --preset smoothing --schedule cosine --seed "$seed" --epochs 24 --batch-size 128 --device cuda --run "supplements/cosine_smoothing_s${seed}"
  python -u train.py --preset attention --seed "$seed" --epochs 24 --batch-size 128 --device cuda --run "supplements/attention_s${seed}"
done

python -u supplements/calibration/evaluate_calibration.py
~~~

**ResNet-18 全量训练。** 以下为 2 种初始化 × 2 种轮数预算 × 3 个种子的 12 次训练。10 轮目录名称沿用原始命名。固定全部配置后，对各运行的最佳验证检查点执行测试评估。

~~~bash
for epochs in 10 30; do
  for seed in 101 202 303; do
    for init in scratch pretrained; do
      preset=resnet-scratch
      if [ "$init" = pretrained ]; then preset=resnet-transfer; fi
      tag=""
      if [ "$epochs" = 30 ]; then tag="_30ep"; fi
      run="supplements/resnet_${init}_full${tag}_s${seed}"
      python -u train.py --preset "$preset" --train-scope all --seed "$seed" --epochs "$epochs" --batch-size 128 --device cuda --run "$run"
      python -u evaluate.py --run "$run" --device cuda
    done
  done
done
~~~

## 7. 源码与结果位置

| 路径 | 内容 |
|---|---|
| core.py、train.py、evaluate.py、study.py | 数据与模型、训练、评估、原始实验编排 |
| run_cloud.sh、CLOUD_README.md | 原始云端运行环境的启动脚本与记录 |
| runs/ | 原始训练记录、配置选择、测试指标及代表性图表 |
| supplements/ | 无增强、SE、标签平滑补充实验，以及 ResNet 全量训练的各次运行记录 |
| supplements/calibration/ | GPU 校准评估脚本、12 个模型的分箱结果及可靠性图 |
| gradcam_validation/ | Grad-CAM 定量遮挡实验脚本和结果 |

run.json 记录配置、逐轮损失与准确率、最佳轮次等。evaluation/metrics.json 记录官方测试准确率、各类准确率、混淆矩阵及检查点校验值。混淆矩阵的行为真实类别、列为预测类别。官方测试评估数按不同模型检查点统计，本地重复复核不重复计数。
