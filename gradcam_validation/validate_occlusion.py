"""Evaluate matched Grad-CAM occlusions using the original CIFAR-10 validation split."""
import argparse
import hashlib
import io
import json
import sys
#import tarfile
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project.resolve()
    sys.path.insert(0, str(project))
    from core import CLASSES, create_model, load_datasets
    from evaluate import check_occlusion, gradcam

    run = "runs/cosine_s101"
    run_dir = project / run
    weights = (run_dir / "best.pt").read_bytes()
    state = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    locks = json.loads(
        (project / "runs" / "decisions.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(weights).hexdigest()
    assert digest == locks["checkpoints"][run]
    split = project / "data/split_seed314159.json"
    assert hashlib.sha256(split.read_bytes()).hexdigest() == locks["split_sha256"]
    torch.set_num_threads(4)
    model = create_model(state["config"]["architecture"]).eval()
    checkpoint = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == state["best_epoch"]
    model.load_state_dict(checkpoint["model_state"])
    _, validation = load_datasets(project / "data", split, 32, "cifar")
    labels = validation.labels[validation.indices].numpy()
    sample_seed, mask_seed = 20261201, 20261202
    sample_rng = np.random.default_rng(sample_seed)
    mask_rng = np.random.default_rng(mask_seed)
    positions = np.concatenate([sample_rng.choice(np.flatnonzero(labels == c), 20, replace=False)
                                for c in range(len(CLASSES))])
    records = []
    for start in range(0, len(positions), 20):
        batch = validation.__getitems__(positions[start:start + 20].tolist())
        images, truth, indices = zip(*batch)
        with torch.no_grad():
            targets = model(torch.stack(images)).argmax(1).tolist()
        cams, _, predictions = gradcam(model, images, targets, "cpu")
        assert predictions == targets
        examples = [dict(source_index=i, true=CLASSES[y], correct=y == pred)
                    for i, y, pred in zip(indices, truth, targets)]
        rows = check_occlusion(model, images, targets, cams, examples, "cpu")
        for img, pred, row in zip(images, targets, rows):
            side, stride = row["block_side"], row["stride"]
            candidates = [(y, x) for y in range(0, 32 - side + 1, stride)
                          for x in range(0, 32 - side + 1, stride)]
            windows = [candidates[i] for i in mask_rng.choice(len(candidates), 10, replace=False)]
            masked = img.repeat(len(windows), 1, 1, 1)
            for j, (y, x) in enumerate(windows):
                masked[j, :, y:y + side, x:x + side] = 0
            with torch.no_grad():
                drops = row["target_logit"] - model(masked)[:, pred]
            row["random_windows"] = windows
            row["random_drops"] = drops.tolist()
            row["random_mean_drop"] = float(np.mean(drops.tolist()))
            records.append(row)
    assert len({r["source_index"] for r in records}) == 200
    groups = {}
    for name, rows in (("all", records), ("correct", [r for r in records if r["correct"]]),
                       ("incorrect", [r for r in records if not r["correct"]])):
        valid = [r for r in rows if r["cam_has_spatial_contrast"]]
        diff = np.array([r["high"]["logit_drop"] - r["random_mean_drop"] for r in valid])
        groups[name] = dict(sampled=len(rows), valid=len(valid), high_gt_random=int((diff > 0).sum()),
                            high_gt_low=sum(r["high"]["logit_drop"] > r["low"]["logit_drop"] for r in valid),
                            median_high_minus_random=float(np.median(diff)) if valid else None)
    result = dict(run=run, checkpoint_sha256=digest, split_sha256=locks["split_sha256"],
                  sample_seed=sample_seed, mask_seed=mask_seed, torch=str(torch.__version__),
                  groups=groups, records=records)
    output = Path(__file__).with_name("validation_occlusion.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
