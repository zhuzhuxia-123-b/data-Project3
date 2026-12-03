"""Evaluate a trained CIFAR-10 checkpoint and render the report figures."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from core import CLASSES, create_model, denormalize, load_test, target_layer


BLUE = "#206DAD"
ORANGE = "#C05621"
FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#253648",
    "axes.titlecolor": "#14273A",
    "xtick.color": "#253648",
    "ytick.color": "#253648",
    "savefig.facecolor": "white",
}


def load_run(directory, data_dir, device):
    with (directory / "run.json").open(encoding="utf-8") as file:
        run = json.load(file)
    config = run["config"]
    model = create_model(config["architecture"], pretrained=False)
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("epoch", run["best_epoch"]) != run["best_epoch"]:
        raise ValueError(f"Best checkpoint and training record disagree for {directory}.")
    model.load_state_dict(checkpoint["model_state"])
    dataset = load_test(data_dir, config["resolution"], config["normalization"])
    return run, model.to(device=device, memory_format=torch.channels_last).eval(), dataset


@torch.inference_mode()
def predict(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    labels, predictions, confidences, indices = [], [], [], []
    loss_sum = 0.0
    for images, targets, original_indices in loader:
        logits = model(images.to(device=device, memory_format=torch.channels_last))
        loss_sum += F.cross_entropy(logits, targets.to(device), reduction="sum").item()
        confidence, prediction = logits.softmax(dim=1).max(dim=1)
        labels.append(targets.numpy())
        predictions.append(prediction.cpu().numpy())
        confidences.append(confidence.cpu().numpy())
        indices.append(original_indices.numpy())
    return tuple(np.concatenate(parts) for parts in (labels, predictions, confidences, indices)), loss_sum


def summarize(labels, predictions, loss_sum):
    class_count = len(CLASSES)
    confusion = np.bincount(class_count * labels + predictions, minlength=class_count**2)
    confusion = confusion.reshape(class_count, class_count)
    support = confusion.sum(axis=1)
    per_class = confusion.diagonal() / support
    directional = [(int(confusion[i, j]), i, j) for i in range(class_count)
                   for j in range(class_count) if i != j and confusion[i, j] > 0]
    directional.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    return {
        "n": int(support.sum()),
        "accuracy": float(confusion.trace() / support.sum()),
        "loss": float(loss_sum / support.sum()),
        "classes": list(CLASSES),
        "per_class_accuracy": dict(zip(CLASSES, per_class.tolist())),
        "class_support": dict(zip(CLASSES, support.tolist())),
        "confusion": confusion.tolist(),
        "top_confusions": [
            {"true": CLASSES[i], "pred": CLASSES[j], "count": count,
             "row_rate": float(count / support[i])}
            for count, i, j in directional[:10]
        ],
    }


def example_positions(labels, predictions, confidences, directional):
    """Choose one high-confidence error per major pair and two correct controls."""
    mistakes = []
    for pair in directional[:6]:
        i, j = CLASSES.index(pair["true"]), CLASSES.index(pair["pred"])
        matching = np.flatnonzero((labels == i) & (predictions == j))
        mistakes.append(int(matching[np.argmax(confidences[matching])]))

    correct = []
    focus_classes = [labels[pos] for pos in mistakes[:2]]
    focus_classes.extend(range(len(CLASSES)))
    used_classes = set()
    for class_id in focus_classes:
        if class_id in used_classes:
            continue
        used_classes.add(class_id)
        matching = np.flatnonzero((labels == class_id) & (predictions == class_id))
        if len(matching):
            ordered = matching[np.argsort(confidences[matching], kind="stable")]
            correct.append(int(ordered[len(ordered) // 2]))
        if len(correct) == 2:
            break
    return mistakes, correct + mistakes[:2]


def describe_examples(positions, labels, predictions, confidences, indices):
    return [
        {"index": int(indices[pos]), "true": CLASSES[labels[pos]],
         "pred": CLASSES[predictions[pos]], "confidence": float(confidences[pos])}
        for pos in positions
    ]


def save_figure(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def plot_curves(run, path):
    history = run["history"]
    epochs = [record["epoch"] for record in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), layout="constrained")
    for axis, metric, title, ylabel in zip(
        axes, ("loss", "acc"), ("Learning curves: loss", "Learning curves: accuracy"),
        ("Cross-entropy", "Accuracy (%)"),
    ):
        scale = 100 if metric == "acc" else 1
        axis.plot(epochs, [scale * row[f"train_{metric}"] for row in history],
                  label="Train", color=BLUE, marker="o", markersize=3)
        axis.plot(epochs, [scale * row[f"val_{metric}"] for row in history],
                  label="Validation", color=ORANGE, marker="s", markersize=3)
        axis.axvline(run["best_epoch"], color="#576777", linestyle="--", linewidth=1,
                     label="Selected epoch")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.grid(axis="y", color="#DDE5ED", linewidth=0.6)
        axis.legend(loc="best", frameon=False, fontsize=8)
    save_figure(fig, path)


def plot_confusion(metrics, path):
    counts = np.asarray(metrics["confusion"])
    row_rates = counts / counts.sum(axis=1, keepdims=True) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5), layout="constrained")
    for axis, values, title, upper in zip(
        axes, (counts, row_rates), ("Test confusion · counts", "Test confusion · row %"),
        (max(metrics["class_support"].values()), 100),
    ):
        heatmap = axis.imshow(values, cmap="Blues", vmin=0, vmax=upper)
        axis.set(
            title=title, xlabel="Predicted class", ylabel="True class",
            xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
            xticklabels=CLASSES, yticklabels=CLASSES,
        )
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        axis.tick_params(length=0, labelsize=9)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            text = f"{value:.1f}" if values is row_rates else f"{value:,d}"
            axis.text(j, i, text, ha="center", va="center", fontsize=7,
                      color="white" if value > 0.55 * upper else "#14273A")
        fig.colorbar(heatmap, ax=axis, shrink=0.69, pad=0.025)
    save_figure(fig, path)


def image_for_display(image, normalization):
    return denormalize(image.detach().cpu(), normalization).clamp(0, 1).permute(1, 2, 0).numpy()


def examples_from_dataset(dataset, positions, indices):
    samples = []
    for position in positions:
        image, label, index = dataset[position]
        if index != indices[position]:
            raise ValueError("Sample order differs across test dataset instances.")
        samples.append(image)
    return samples


def plot_errors(examples, images, normalization, path):
    if not examples:
        fig, axis = plt.subplots(figsize=(7.0, 1.4))
        axis.axis("off")
        axis.text(0.5, 0.5, "No misclassified samples in the official test set.", ha="center")
    else:
        columns = min(3, len(examples))
        rows = math.ceil(len(examples) / columns)
        fig, grid = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.8 * rows),
                                 squeeze=False, layout="constrained")
        for axis in grid.flat:
            axis.axis("off")
        for axis, example, image in zip(grid.flat, examples, images):
            axis.imshow(image_for_display(image, normalization), interpolation="nearest")
            axis.set_title(f"Test #{example['index']} · {example['confidence']:.1%} confidence\n"
                           f"{example['true']} → {example['pred']}", fontsize=10)
        fig.suptitle("High-confidence errors in the most frequent confusion pairs")
    save_figure(fig, path)


@torch.enable_grad()
def gradcam(model, images, targets, device):
    """Positive gradient-weighted activations for a fixed target per image."""
    activation = []

    def capture(_module, _inputs, output):
        activation.append(output)

    handle = target_layer(model).register_forward_hook(capture)
    try:
        inputs = torch.stack(images).to(device=device, memory_format=torch.channels_last).requires_grad_(True)
        logits = model(inputs)
        targets = torch.as_tensor(targets, device=device, dtype=torch.long)
        score = logits.gather(1, targets[:, None]).sum()
        feature_maps, = activation
        gradients, = torch.autograd.grad(score, feature_maps)
        weights = gradients.mean(dim=(-2, -1), keepdim=True)
        cams = (weights * feature_maps).sum(dim=1, keepdim=True).relu()
        cams = F.interpolate(cams, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        cams = cams - cams.amin(dim=(-2, -1), keepdim=True)
        maxima = cams.amax(dim=(-2, -1), keepdim=True)
        cams = cams / maxima.clamp_min(1e-12)
        confidence, prediction = logits.detach().softmax(dim=1).max(dim=1)
        return cams[:, 0].detach().cpu().numpy(), confidence.cpu().tolist(), prediction.cpu().tolist()
    finally:
        handle.remove()


def occlusion_windows(cam):
    """Find the highest-mean square and the lowest-mean disjoint square."""
    height, width = cam.shape
    side = max(1, min(height, width) // 4)
    stride = max(1, side // 2)
    tops = sorted(set(range(0, height - side + 1, stride)) | {height - side})
    lefts = sorted(set(range(0, width - side + 1, stride)) | {width - side})
    windows = [
        (top, left, float(cam[top:top + side, left:left + side].mean()))
        for top in tops for left in lefts
    ]
    high = max(windows, key=lambda candidate: candidate[2])
    low = min(
        (candidate for candidate in windows
         if abs(candidate[0] - high[0]) >= side or abs(candidate[1] - high[1]) >= side),
        key=lambda candidate: candidate[2],
    )
    return side, stride, high, low


@torch.inference_mode()
def check_occlusion(model, images, targets, cams, examples, device):
    """Compare logits after masking matched areas at fixed class targets."""
    originals = torch.stack(images)
    high_masked = originals.clone()
    low_masked = originals.clone()
    regions = [occlusion_windows(cam) for cam in cams]
    for position, (side, _stride, high, low) in enumerate(regions):
        for batch, (top, left, _mean) in ((high_masked, high), (low_masked, low)):
            # Zero in normalized space corresponds to the preprocessing channel means.
            batch[position, :, top:top + side, left:left + side] = 0
    inputs = torch.cat((originals, high_masked, low_masked)).to(
        device=device, memory_format=torch.channels_last,
    )
    repeated_targets = torch.as_tensor(targets, device=device, dtype=torch.long).repeat(3)
    scores = model(inputs).gather(1, repeated_targets[:, None]).reshape(3, -1).cpu().tolist()

    height, width = originals.shape[-2:]
    records = []
    for i, (side, stride, high, low) in enumerate(regions):
        original_logit = scores[0][i]
        record = dict(
            examples[i], target=CLASSES[targets[i]], input_height=height, input_width=width,
            block_side=side, stride=stride, target_logit=original_logit,
            cam_has_spatial_contrast=bool(np.ptp(cams[i]) > 1e-8),
        )
        for name, window, masked_logit in (("high", high, scores[1][i]), ("low", low, scores[2][i])):
            top, left, mean = window
            record[name] = dict(top=top, left=left, cam_mean=mean, target_logit=masked_logit,
                                logit_drop=original_logit - masked_logit)
        records.append(record)
    return records


def plot_gradcam(examples, models, path):
    # Each model row shares the target in the original-image title above it.
    columns, rows = len(examples), 1 + len(models)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(2.35 * columns, 2 * rows),
                             layout="constrained")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
    main_images = models[-1][1]
    main_norm = models[-1][2]
    for axis, example, image in zip(axes[0], examples, main_images):
        axis.imshow(image_for_display(image, main_norm), interpolation="nearest")
        axis.set_title(f"Test #{example['index']} · true: {example['true']}\n"
                       f"CAM target: {example['pred']}", fontsize=9)
    axes[0][0].set_ylabel("Original")
    for row, (name, images, normalization, cams, confidences, predictions) in enumerate(models, 1):
        for axis, image, cam, confidence, prediction in zip(
            axes[row], images, cams, confidences, predictions,
        ):
            axis.imshow(image_for_display(image, normalization), interpolation="nearest")
            axis.imshow(cam, cmap="magma", vmin=0, vmax=1, alpha=0.68 * cam, interpolation="bilinear")
            suffix = "\nUniform CAM" if np.max(cam) <= 1e-8 else ""
            axis.set_xlabel(f"Pred: {CLASSES[prediction]} ({confidence:.1%}){suffix}", fontsize=8)
        axes[row][0].set_ylabel(name)
    fig.suptitle("Grad-CAM on matched test images")
    save_figure(fig, path)


def evaluate(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    run, model, dataset = load_run(args.run, args.data, device)
    (labels, predictions, confidences, indices), loss_sum = predict(model, dataset, device, args.batch_size)
    if not np.array_equal(np.sort(indices), np.arange(10000)) or not np.all(
        np.bincount(labels, minlength=len(CLASSES)) == 1000
    ):
        raise ValueError("Expected the full official CIFAR-10 test set with 1,000 images per class.")
    metrics = summarize(labels, predictions, loss_sum)
    errors, cam_positions = example_positions(labels, predictions, confidences, metrics["top_confusions"])
    metrics["error_examples"] = describe_examples(errors, labels, predictions, confidences, indices)
    metrics["gradcam_examples"] = describe_examples(cam_positions, labels, predictions, confidences, indices)
    metrics["checkpoint_epoch"] = run["best_epoch"]
    metrics["reference_run"] = args.reference.name if args.reference else None
    metrics["checkpoint_sha256"] = hashlib.sha256((args.run / "best.pt").read_bytes()).hexdigest()
    metrics["reference_sha256"] = (
        hashlib.sha256((args.reference / "best.pt").read_bytes()).hexdigest()
        if args.reference else None
    )

    with plt.rc_context(FIGURE_STYLE):
        output = args.run / "evaluation"
        output.mkdir(exist_ok=True)
        plot_curves(run, output / "curves.png")
        plot_confusion(metrics, output / "confusion.png")
        normalization = run["config"]["normalization"]
        error_images = examples_from_dataset(dataset, errors, indices)
        plot_errors(metrics["error_examples"], error_images, normalization, output / "errors.png")

        targets = predictions[cam_positions]
        cam_images = examples_from_dataset(dataset, cam_positions, indices)
        layers = []
        if args.reference:
            reference, reference_model, reference_data = load_run(args.reference, args.data, device)
            reference_images = examples_from_dataset(reference_data, cam_positions, indices)
            reference_norm = reference["config"]["normalization"]
            layers.append(("Reference", reference_images, reference_norm,
                           *gradcam(reference_model, reference_images, targets, device)))
        selected_cams = gradcam(model, cam_images, targets, device)
        layers.append(("Selected", cam_images, normalization, *selected_cams))
        plot_gradcam(metrics["gradcam_examples"], layers, output / "gradcam.png")
        metrics["occlusion_examples"] = check_occlusion(
            model, cam_images, targets, selected_cams[0], metrics["gradcam_examples"], device,
        )
        metrics["occlusion_protocol"] = {
            "coordinates": "0-based top-left in model-input pixels",
            "fill": "normalized zero (preprocessing channel means)",
            "selection": "highest CAM mean versus lowest CAM mean among disjoint grid squares",
            "limitation": "Local content and brightness changes can affect logits independently of CAM rank.",
        }

    metrics_file = output / "metrics.json"
    temporary = metrics_file.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
        file.write("\n")
    temporary.replace(metrics_file)
    print(f"{args.run.name}: official test accuracy {metrics['accuracy']:.2%} (n={metrics['n']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing run.json and best.pt")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, help="Checkpoint for matched Grad-CAM comparison")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()