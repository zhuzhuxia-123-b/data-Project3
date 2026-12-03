"""CIFAR-10 splits, preprocessing, augmentation, and classification models."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity
from torchvision.models import ResNet18_Weights, resnet18


CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
_CIFAR10_STATS = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
_NORMALIZATION = {
    "cifar10": _CIFAR10_STATS,
    "cifar": _CIFAR10_STATS,
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class _OfficialSplit(CIFAR10):
    """Validate only the official partition requested by the caller."""

    def _check_integrity(self) -> bool:
        files = self.train_list if self.train else self.test_list
        root = Path(self.root) / self.base_folder
        return all(check_integrity(str(root / name), md5) for name, md5 in files)


class _CifarView(Dataset):
    """View a fixed subset, keeping the source image array in uint8."""

    def __init__(self, images, labels, indices, resolution, normalization):
        self.images = images
        self.labels = labels
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.resolution = resolution
        mean, std = _NORMALIZATION[normalization]
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        # DataLoader can preprocess a whole minibatch in one operation.
        source_indices = self.indices[indices]
        images = self.images.index_select(0, source_indices).permute(0, 3, 1, 2)
        images = images.to(dtype=torch.float32).div_(255.0)
        if self.resolution != 32:
            images = F.interpolate(
                images,
                size=(self.resolution, self.resolution),
                mode="bilinear",
                align_corners=False,
            )
        images.sub_(self.mean).div_(self.std)
        labels = self.labels[source_indices]
        return list(zip(images.unbind(0), labels.tolist(), source_indices.tolist()))


def _read_official(data_dir, *, train):
    source = _OfficialSplit(root=str(data_dir), train=train, download=True)
    expected_size = 50_000 if train else 10_000
    if tuple(source.classes) != CLASSES or source.data.shape != (expected_size, 32, 32, 3):
        raise ValueError("CIFAR-10 classes or image dimensions differ from the official dataset")
    images = torch.from_numpy(np.ascontiguousarray(source.data))
    labels = torch.as_tensor(source.targets, dtype=torch.long)
    return images, labels


def _stratified_indices(labels, val_per_class, split_seed):
    rng = np.random.default_rng(split_seed)
    train_groups = []
    validation_groups = []
    for label in range(len(CLASSES)):
        members = np.flatnonzero(labels == label)
        if not 1 <= val_per_class < len(members):
            raise ValueError("val_per_class must leave at least one sample per class for each split")
        shuffled = rng.permutation(members)
        validation_groups.append(shuffled[:val_per_class])
        train_groups.append(shuffled[val_per_class:])
    return train_groups, validation_groups


def _save_or_check_split(path, *, train, val, val_per_class, split_seed):
    record = {
        "source": "CIFAR-10 official training set",
        "split_seed": split_seed,
        "val_per_class": val_per_class,
        "train_indices": train.tolist(),
        "val_indices": val.tolist(),
    }
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            saved = json.load(stream)
        if saved != record:
            raise ValueError(f"Saved split disagrees with the requested data protocol: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(record, stream)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_datasets(
    data_dir: Path,
    split_path: Path,
    resolution: int,
    normalization: str,
    val_per_class: int = 500,
    split_seed: int = 314159,
    train_limit: Optional[int] = None,
):
    """Use only official training data for fitting and checkpoint selection."""
    images, labels = _read_official(data_dir, train=True)
    train_groups, validation_groups = _stratified_indices(
        labels.numpy(), val_per_class, split_seed,
    )
    train = np.sort(np.concatenate(train_groups))
    val = np.sort(np.concatenate(validation_groups))
    _save_or_check_split(
        Path(split_path), train=train, val=val,
        val_per_class=val_per_class, split_seed=split_seed,
    )
    if train_limit is not None:
        if not 1 <= train_limit <= len(train):
            raise ValueError(f"train_limit must be in [1, {len(train)}]")
        # Smoke-test subsets still distribute examples across classes.
        base, remainder = divmod(train_limit, len(CLASSES))
        train = np.sort(np.concatenate([
            group[:base + int(label < remainder)]
            for label, group in enumerate(train_groups)
        ]))
    return (
        _CifarView(images, labels, train, resolution, normalization),
        _CifarView(images, labels, val, resolution, normalization),
    )


def load_test(data_dir: Path, resolution: int, normalization: str):
    """Load the official test partition for final evaluation only."""
    images, labels = _read_official(data_dir, train=False)
    return _CifarView(images, labels, torch.arange(len(labels)), resolution, normalization)


def denormalize(tensor: torch.Tensor, normalization: str) -> torch.Tensor:
    """Invert channel normalization on a CHW or NCHW tensor for plotting."""
    mean, std = _NORMALIZATION[normalization]
    mean = tensor.new_tensor(mean).view(3, 1, 1)
    std = tensor.new_tensor(std).view(3, 1, 1)
    return (tensor * std + mean).clamp(0.0, 1.0)


def augment(images: torch.Tensor, mode: str, generator=None) -> torch.Tensor:
    """Apply independent spatial transforms to normalized training images."""
    if mode == "none":
        return images
    if mode not in ("basic", "strong"):
        raise ValueError(f"Unknown augmentation mode: {mode}")

    batch, _, height, width = images.shape
    device = images.device
    random_device = device if generator is None else generator.device
    pad = max(1, height // 8)
    offsets = torch.randint(
        0, 2 * pad + 1, (batch, 2), device=random_device, generator=generator,
    ).to(device)
    flip = torch.rand(batch, device=random_device, generator=generator).to(device) < 0.5
    rows = torch.arange(height, device=device)[None, :, None]
    cols = torch.arange(width, device=device)[None, None, :]
    crop_rows = rows + offsets[:, 0, None, None]
    crop_cols = torch.where(flip[:, None, None], width - 1 - cols, cols)
    crop_cols = crop_cols + offsets[:, 1, None, None]
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect").permute(0, 2, 3, 1)
    items = torch.arange(batch, device=device)[:, None, None]
    images = padded[items, crop_rows, crop_cols].permute(0, 3, 1, 2)
    if mode == "basic":
        return images

    # Erasing is applied after crop and flip. Zeros represent the normalized mean.
    draw = torch.rand((batch, 5), device=random_device, generator=generator).to(device)
    area = (0.03 + 0.15 * draw[:, 0]) * height * width
    aspect = torch.exp((2.0 * draw[:, 1] - 1.0) * np.log(2.0))
    rect_h = torch.sqrt(area / aspect).round().long().clamp(1, height)
    rect_w = torch.sqrt(area * aspect).round().long().clamp(1, width)
    top = ((height - rect_h + 1) * draw[:, 2]).long()[:, None, None]
    left = ((width - rect_w + 1) * draw[:, 3]).long()[:, None, None]
    erase = (
        (draw[:, 4, None, None] < 0.5)
        & (rows >= top)
        & (rows < top + rect_h[:, None, None])
        & (cols >= left)
        & (cols < left + rect_w[:, None, None])
    )
    return images.masked_fill(erase[:, None], 0.0)


def _conv_block(in_channels, out_channels, *, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SqueezeExcitation(nn.Module):
    """Learn an image-dependent gate for each feature channel."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.gate(features)


class CompactCNN(nn.Module):
    """Five convolutional blocks with two reductions in spatial resolution."""

    def __init__(self, attention: bool):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 24),
            nn.MaxPool2d(2),
            _conv_block(24, 48),
            _conv_block(48, 48, groups=2),
            nn.MaxPool2d(2),
            _conv_block(48, 96),
            _conv_block(96, 96, groups=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(96, len(CLASSES)),
        )
        # Initialize all shared layers before the optional gate for paired seeds.
        self.attention = SqueezeExcitation(96) if attention else nn.Identity()

    def forward(self, images):
        features = self.attention(self.features(images))
        return self.classifier(features)


def create_model(architecture: str, pretrained: bool = False) -> nn.Module:
    if architecture == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model
    if architecture not in ("cnn", "se_cnn") or pretrained:
        raise ValueError(f"Unsupported model setting: architecture={architecture}, pretrained={pretrained}")
    return CompactCNN(attention=architecture == "se_cnn")


def target_layer(model: nn.Module) -> nn.Module:
    """Return the final spatial feature tensor's producer for Grad-CAM."""
    if isinstance(model, CompactCNN):
        return model.attention
    return model.layer4[-1]
