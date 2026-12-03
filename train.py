"""Train and validate CIFAR-10 classifiers without opening the official test set."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision

from core import augment, create_model, load_datasets


BASE = dict(architecture="cnn", pretrained=False, resolution=32,
            normalization="cifar", augmentation="basic", schedule="constant",
            smoothing=0.0, lr=0.0025, train_scope="all")
TRANSFER = dict(architecture="resnet18", resolution=64, normalization="imagenet",
                schedule="cosine", lr=0.001, train_scope="last-stage")
PRESETS = {
    "baseline": {},
    "attention": {"architecture": "se_cnn"},
    "augmentation": {"augmentation": "strong"},
    "cosine": {"schedule": "cosine"},
    "smoothing": {"smoothing": 0.1},
    "resnet-scratch": TRANSFER,
    "resnet-transfer": {**TRANSFER, "pretrained": True},
}


def save_json(path, obj):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_weights(path, obj):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def setup(seed, threads, requested_device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested_device)


def make_trainable(model, scope):
    if scope == "last-stage":
        model.requires_grad_(False)
        model.layer4.requires_grad_(True)
        model.fc.requires_grad_(True)
    return [param for param in model.parameters() if param.requires_grad]


def epoch_pass(loader, model, device, optimizer=None, config=None, rng=None, progress=0):
    training = optimizer is not None
    model.train(training)
    if training and config["train_scope"] == "last-stage":
        # Keep earlier batch-normalization statistics fixed along with their weights.
        model.eval()
        model.layer4.train()
        model.fc.train()

    hard_ce = nn.CrossEntropyLoss()
    objective = nn.CrossEntropyLoss(label_smoothing=config["smoothing"]) if training else hard_ce
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    n = 0
    with torch.set_grad_enabled(training):
        for batch_number, (images, labels, _) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                images = augment(images, config["augmentation"], rng)
                optimizer.zero_grad(set_to_none=True)
            logits = model(images.contiguous(memory_format=torch.channels_last))
            loss = objective(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                batch_size = len(labels)
                comparable_loss = hard_ce(logits, labels) if training and config["smoothing"] else loss
                totals[0] += comparable_loss.detach() * batch_size
                totals[1] += (logits.argmax(dim=1) == labels).sum()
                totals[2] += loss.detach() * batch_size
                n += batch_size
            if progress and batch_number % progress == 0:
                print(f"  batch {batch_number}/{len(loader)}", flush=True)
    return (totals / n).cpu().tolist()


def replay_early_stop(history, patience=5, min_delta=0.001):
    """Replay an accuracy stopping rule on the recorded validation trajectory."""
    threshold, wait = float("-inf"), 0
    for row in history:
        if row["val_acc"] > threshold + min_delta:
            threshold, wait = row["val_acc"], 0
        else:
            wait += 1
        if wait >= patience:
            break
    stop_epoch = row["epoch"]
    best = max(history[:stop_epoch], key=lambda row: (row["val_acc"], -row["val_loss"]))
    return dict(patience=patience, min_delta=min_delta, stop_epoch=stop_epoch,
                best_epoch=best["epoch"], best_val_acc=best["val_acc"],
                epochs_saved=len(history) - stop_epoch)


def train(args):
    device = setup(args.seed, args.threads, args.device)
    config = {
        **BASE, **PRESETS[args.preset],
        **{key: val for key, val in {
            "architecture": args.architecture, "augmentation": args.augmentation,
            "schedule": args.schedule, "smoothing": args.smoothing, "lr": args.lr,
            "resolution": args.resolution, "train_scope": args.train_scope,
        }.items() if val is not None},
        "preset": args.preset, "seed": args.seed, "split_seed": 314159,
        "val_per_class": 500, "epochs": args.epochs, "batch_size": args.batch_size,
        "train_limit": args.train_limit, "weight_decay": 0.0005,
        "device": str(device), "threads": args.threads,
    }
    if config["train_scope"] == "last-stage" and config["architecture"] != "resnet18":
        raise ValueError("Last-stage freezing is defined for ResNet-18 only.")
    if not 0 <= config["smoothing"] < 1 or config["lr"] <= 0:
        raise ValueError("Smoothing must be in [0, 1) and learning rate must be positive.")
    run = args.run
    last_path = run / "last.pt"
    if run.exists() and any(run.iterdir()) and not args.resume:
        raise FileExistsError(f"{run} is not empty. Choose a new directory or use --resume.")
    if args.resume and not last_path.is_file():
        raise FileNotFoundError(f"No resumable checkpoint at {last_path}.")
    run.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(args.data / "weights"))
    split = args.data / "split_seed314159.json"
    train_data, val_data = load_datasets(
        args.data, split, config["resolution"], config["normalization"],
        val_per_class=config["val_per_class"], split_seed=config["split_seed"],
        train_limit=args.train_limit,
    )
    split_sha256 = hashlib.sha256(split.read_bytes()).hexdigest()
    pin = device.type == "cuda"
    ordering = torch.Generator()
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              generator=ordering, pin_memory=pin, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size * 2, shuffle=False,
                            pin_memory=pin, num_workers=0)

    model = create_model(config["architecture"], pretrained=config["pretrained"] and not args.resume)
    model = model.to(device=device, memory_format=torch.channels_last)
    trainable = make_trainable(model, config["train_scope"])
    optimizer = torch.optim.AdamW(trainable, lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = None
    if config["schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=config["lr"] * 0.02,
        )

    def write_run_record(history, best, seconds):
        save_json(run / "run.json", dict(
            config=config, split_sha256=split_sha256, history=history, train_n=len(train_data),
            val_n=len(val_data), best_epoch=best["epoch"], best_val_acc=best["val_acc"],
            best_val_loss=best["val_loss"], seconds=seconds,
            parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in trainable),
            early_stop_replay=replay_early_stop(history),
            complete=len(history) == args.epochs,
            environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                             torchvision=str(torchvision.__version__), platform=platform.platform()),
        ))

    best = None
    history = []
    previous_seconds = 0.0
    if args.resume:
        last = torch.load(last_path, map_location=device, weights_only=True)
        if last["config"] != config or last["split_sha256"] != split_sha256:
            raise ValueError("Resume requires the same configuration and training/validation split.")
        model.load_state_dict(last["model_state"])
        optimizer.load_state_dict(last["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(last["scheduler_state"])
        best, history = last["best"], last["history"]
        previous_seconds = last["seconds"]
        # Repair a run record if interruption occurred after saving its checkpoint.
        write_run_record(history, best, previous_seconds)

    print(f"{run} | {device} | train={len(train_data)} | val={len(val_data)} "
          f"| epochs={args.epochs} | seed={args.seed}", flush=True)
    started = time.perf_counter()
    for epoch in range(len(history) + 1, args.epochs + 1):
        # Epoch-derived seeds make resumed epoch ordering/augmentation reproducible.
        seed = args.seed + epoch * 10007
        torch.manual_seed(seed)
        ordering.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed + 1)
        lr = optimizer.param_groups[0]["lr"]
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_objective = epoch_pass(
            train_loader, model, device, optimizer, config, rng, args.progress,
        )
        val_loss, val_acc, _ = epoch_pass(val_loader, model, device)
        row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   train_objective=train_objective, val_loss=val_loss, val_acc=val_acc,
                   lr=lr, seconds=time.perf_counter() - epoch_start)
        history.append(row)
        if scheduler is not None:
            scheduler.step()
        if best is None or (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"]):
            best = row.copy()
            save_weights(run / "best.pt", {"model_state": model.state_dict(), "epoch": epoch})
        seconds = previous_seconds + time.perf_counter() - started
        save_weights(last_path, dict(
            model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict() if scheduler is not None else None,
            config=config, split_sha256=split_sha256, best=best, history=history, seconds=seconds,
        ))
        write_run_record(history, best, seconds)
        print(f"epoch {epoch:02}/{args.epochs:02} | train {train_acc:.2%} "
              f"| val {val_acc:.2%} | val CE {val_loss:.4f} | {row['seconds']:.1f}s", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="baseline")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--train-limit", type=int, help="Only for timing and smoke tests")
    p.add_argument("--progress", type=int, default=0, help="Print every N training batches")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run with the same options")
    p.add_argument("--architecture", choices=["cnn", "se_cnn", "resnet18"])
    p.add_argument("--augmentation", choices=["none", "basic", "strong"])
    p.add_argument("--schedule", choices=["constant", "cosine"])
    p.add_argument("--smoothing", type=float)
    p.add_argument("--lr", type=float)
    p.add_argument("--resolution", type=int)
    p.add_argument("--train-scope", choices=["all", "last-stage"])
    return p


if __name__ == "__main__":
    cli = parser()
    arguments = cli.parse_args()
    if min(arguments.epochs, arguments.batch_size, arguments.threads) < 1:
        cli.error("epochs, batch-size and threads must be positive")
    train(arguments)
