# 实验三 AutoDL 运行说明

在 AutoDL 容器的 PyTorch 环境中执行。正式实验使用固定索引文件
`data/split_seed314159.json`。云端从零训练，便于所有正式对照共享同一 CUDA 环境。

```bash
cd /root/autodl-tmp
unzip -n Project3_cloud.zip -d Project3_gpu
cd Project3_gpu
bash run_cloud.sh --check
nohup bash run_cloud.sh > train_cloud.log 2>&1 &
tail -f train_cloud.log
```

`--check` 验证 NumPy 互操作、CUDA 和三种模型的前向及反向传播。脚本使用当前镜像内匹配的
PyTorch 与 TorchVision，先校验或下载 CIFAR-10 和 ResNet-18 权重，再完整运行训练与评估。
如果提示缺少 Matplotlib 或 NumPy 互操作有问题，可先执行
`python -m pip install "numpy==1.26.4" "matplotlib==3.9.4"`，再运行检查。

在 `tail -f` 中按 Ctrl+C 仅退出日志查看，后台训练继续。正式结果完成的标记是
`runs/summary.json` 出现且日志打印完成行。每轮写入检查点，重启同一容器后可从最近的完整轮次继续。
完成后下载 `runs/`、`train_cloud.log`，再在控制台关机。CIFAR-10 归档和虚拟环境无需下载。
