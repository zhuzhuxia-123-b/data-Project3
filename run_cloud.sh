#!/usr/bin/env bash
# Run the complete experiment on the AutoDL PyTorch image.
set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

python - <<'PY'
import numpy as np
import matplotlib
import torch
import torchvision
from core import create_model, augment
from train import setup

assert torch.cuda.is_available(), "This PyTorch interpreter does not have CUDA access."
assert torch.from_numpy(np.zeros(1, dtype=np.float32)).numpy().shape == (1,)
device = setup(101, 6, "cuda")
for architecture, resolution in (("cnn", 32), ("se_cnn", 32), ("resnet18", 64)):
    model = create_model(architecture).to(device=device, memory_format=torch.channels_last)
    data = torch.rand(4, 3, resolution, resolution, device=device)
    labels = torch.arange(4, device=device)
    data = augment(data, "strong", torch.Generator().manual_seed(101))
    scores = model(data.contiguous(memory_format=torch.channels_last))
    torch.nn.functional.cross_entropy(scores, labels).backward()
    assert scores.shape == (4, 10)
    del model, data, scores
print(f"CUDA check passed: {torch.cuda.get_device_name()}, torch {torch.__version__}, "
      f"torchvision {torchvision.__version__}, numpy {np.__version__}")
PY

if [[ "${1:-}" == "--check" ]]; then
    exit 0
fi

mkdir -p data/weights/checkpoints

fetch_verified() {
    local method="$1" expected="$2" path="$3" url="$4"
    if printf '%s  %s\n' "$expected" "$path" | "$method" -c --status; then
        return
    fi
    printf 'Downloading %s\n' "$path"
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 20 \
        --output "$path.part" "$url"
    printf '%s  %s\n' "$expected" "$path.part" | "$method" -c
    mv -- "$path.part" "$path"
}

fetch_verified md5sum c58f30108f718f92721af3b95e74349a \
    data/cifar-10-python.tar.gz \
    https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
fetch_verified sha256sum f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec \
    data/weights/checkpoints/resnet18-f37072fd.pth \
    https://download.pytorch.org/models/resnet18-f37072fd.pth

exec python -u study.py --device cuda --cnn-epochs 24 --transfer-epochs 10 --threads 6
