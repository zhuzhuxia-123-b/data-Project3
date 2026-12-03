import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import create_model, load_datasets

SEEDS = (101, 202, 303)
GROUPS = ("baseline", "smoothing", "cosine", "cosine_smoothing")


def run_directory(group, seed):
    if group in ("baseline", "cosine"):
        return ROOT / "runs" / f"{group}_s{seed}"
    if seed == 101:
        name = "combined" if group == "cosine_smoothing" else "smoothing"
        return ROOT / "runs" / f"{name}_s101"
    return ROOT / "supplements" / f"{group}_s{seed}"


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    confidences, correct, losses = [], [], []

    for images, labels, _ in loader:
        images = images.to(device=device, memory_format=torch.channels_last)
        labels = labels.to(device)
        logits = model(images)
        confidence, prediction = logits.softmax(dim=1).max(dim=1)

        confidences.append(confidence.cpu().double())
        correct.append(prediction.eq(labels).cpu().double())
        losses.append(F.cross_entropy(logits, labels, reduction="none").cpu().double())

    confidence = torch.cat(confidences)
    hit = torch.cat(correct)
    nll = torch.cat(losses).mean().item()
    n = len(hit)
    assert n == 5000

    # [0, 0.1), [0.1, 0.2), ... 最后一组包含 1.0
    bin_ids = (confidence * 10).floor().long().clamp(max=9)
    bins = []
    ece = 0.0
    for i in range(10):
        mask = bin_ids == i
        count = int(mask.sum())
        acc = hit[mask].mean().item() if count else None
        conf = confidence[mask].mean().item() if count else None
        if count:
            ece += count / n * abs(conf - acc)
        bins.append(dict(lower=i / 10, upper=(i + 1) / 10,
                         count=count, accuracy=acc, mean_confidence=conf))

    return dict(n=n, accuracy=hit.mean().item(), nll=nll, ece=ece,
                mean_confidence=confidence.mean().item(), bins=bins)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda")
    torch.set_num_threads(4)

    split = ROOT / "data/split_seed314159.json"
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    _, validation = load_datasets(ROOT / "data", split, 32, "cifar")
    loader = DataLoader(validation, batch_size=256, shuffle=False, num_workers=0)

    results = []
    for seed in SEEDS:
        for group in GROUPS:
            directory = run_directory(group, seed)
            state = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            config = state["config"]
            expected_schedule = "cosine" if group.startswith("cosine") else "constant"
            expected_smoothing = 0.1 if "smoothing" in group else 0.0

            assert state["complete"] and config["seed"] == seed, directory
            assert state["split_sha256"] == split_hash, directory
            assert config["schedule"] == expected_schedule, directory
            assert abs(config["smoothing"] - expected_smoothing) < 1e-8, directory

            checkpoint = torch.load(directory / "best.pt", map_location="cpu",
                                    weights_only=True)
            assert checkpoint["epoch"] == state["best_epoch"], directory
            model = create_model(config["architecture"])
            model.load_state_dict(checkpoint["model_state"])
            model.to(device=device, memory_format=torch.channels_last)

            row = evaluate(model, loader, device)
            row.update(group=group, seed=seed, epoch=checkpoint["epoch"],
                       run=directory.relative_to(ROOT).as_posix())
            results.append(row)
            print(f"{group:17s} seed={seed}  Acc={row['accuracy']:.2%}  "
                  f"NLL={row['nll']:.4f}  ECE={100 * row['ece']:.2f} pp",
                  flush=True)

    print("\n=== 三种子均值 ===")
    summary = {}
    for group in GROUPS:
        rows = [r for r in results if r["group"] == group]
        summary[group] = {
            key: mean(r[key] for r in rows)
            for key in ("accuracy", "nll", "ece", "mean_confidence")
        }
        s = summary[group]
        print(f"{group:17s} Acc={s['accuracy']:.2%}  NLL={s['nll']:.4f}  "
              f"ECE={100 * s['ece']:.2f} pp  MeanConf={s['mean_confidence']:.2%}")

    output = Path(__file__).with_name("calibration_results.json")
    output.write_text(json.dumps(dict(
        dataset="CIFAR-10 validation", split_sha256=split_hash,
        device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        ece_bins=10, results=results, summary=summary
    ), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
