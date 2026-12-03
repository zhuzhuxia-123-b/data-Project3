"""Run the controlled comparisons, freeze model selection, and evaluate the official test set."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys


SEEDS = (101, 202, 303)
SCREEN = {
    "baseline": (),
    "attention": ("--architecture", "se_cnn"),
    "augmentation": ("--augmentation", "strong"),
    "cosine": ("--schedule", "cosine"),
    "smoothing": ("--smoothing", "0.1"),
}
ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, record):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def execute(script, arguments):
    print(f"> {script} {' '.join(str(x) for x in arguments)}", flush=True)
    subprocess.run([sys.executable, script, *map(str, arguments)], cwd=ROOT, check=True)


def completed(run):
    state = ROOT / run / "run.json"
    return state.exists() and read(state).get("complete", False)


def run_train(args, name, preset, seed, epochs, options=()):
    run = Path("runs") / f"{name}_s{seed}"
    if not completed(run):
        command = ["--preset", preset, "--run", run, "--seed", seed, "--epochs", epochs,
                   "--batch-size", args.batch_size, "--threads", args.threads, "--device", args.device,
                   "--progress", args.progress, *options]
        if (ROOT / run / "last.pt").exists():
            command.append("--resume")
        execute("train.py", command)
    state = read(ROOT / run / "run.json")
    if (state["train_n"], state["val_n"]) != (45000, 5000) or not state["complete"]:
        raise ValueError(f"{run} is not a completed full-data run.")
    config = state["config"]
    if (config["seed"], config["epochs"], config["batch_size"], config["preset"]) != (
        seed, epochs, args.batch_size, preset
    ):
        raise ValueError(f"Run settings differ from the study settings at {run}.")
    for flag, value in zip(options[::2], options[1::2]):
        saved = config[flag[2:].replace("-", "_")]
        expected = float(value) if isinstance(saved, float) else value
        if saved != expected:
            raise ValueError(f"{run}: saved {flag}={saved} differs from {expected}.")
    return run, state


def row(name, result):
    run, state = result
    return dict(name=name, run=run.as_posix(), val_acc=state["best_val_acc"],
                epoch=state["best_epoch"], parameters=state["parameters"], seconds=state["seconds"])


def validation_rank(result):
    state = result[1]
    return state["best_val_acc"], -state["best_val_loss"]


def report_group(results):
    vals = [state["best_val_acc"] for _, state in results]
    tests = [read(ROOT / run / "evaluation/metrics.json")["accuracy"] for run, _ in results]
    return dict(runs=[run.as_posix() for run, _ in results],
                val_mean=statistics.mean(vals), val_std=statistics.stdev(vals),
                test_mean=statistics.mean(tests), test_std=statistics.stdev(tests),
                val_acc=vals, test_acc=tests)


def final_test(args, result, reference=None):
    run, _ = result
    path = ROOT / run / "evaluation/metrics.json"
    reference = reference if reference != run else None
    expected = {
        "n": 10000,
        "checkpoint_epoch": result[1]["best_epoch"],
        "checkpoint_sha256": checkpoint_hash(run),
        "reference_run": reference.name if reference else None,
        "reference_sha256": checkpoint_hash(reference) if reference else None,
    }
    try:
        metrics = read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        metrics = {}
    if any(metrics.get(key) != value for key, value in expected.items()):
        command = ["--run", run, "--threads", args.threads]
        if args.device != "auto":
            command += ["--device", args.device]
        if reference:
            command += ["--reference", reference]
        execute("evaluate.py", command)
        metrics = read(path)
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Test results are inconsistent with {run}.")
    return metrics["accuracy"]


def checkpoint_hash(run):
    with (ROOT / run / "best.pt").open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if sys.version_info >= (3, 11) else (
            hashlib.sha256(source.read()).hexdigest()
        )


def study(args):
    baseline = "baseline"
    seed = SEEDS[0]
    screen = {name: run_train(args, name, name, seed, args.cnn_epochs) for name in SCREEN}
    baseline_score = screen[baseline][1]["best_val_acc"]
    positive = [
        name for name in SCREEN if name != baseline and screen[name][1]["best_val_acc"] > baseline_score
    ]
    candidates = dict(screen)
    combined_options = tuple(option for name in positive for option in SCREEN[name])
    if len(positive) >= 2:
        candidates["combined"] = run_train(args, "combined", baseline, seed,
                                           args.cnn_epochs, combined_options)
    pick = max(candidates, key=lambda name: validation_rank(candidates[name]))
    baseline_group = [screen[baseline]] + [
        run_train(args, baseline, baseline, s, args.cnn_epochs) for s in SEEDS[1:]
    ]
    chosen = [candidates[pick]]
    if pick == baseline:
        chosen = baseline_group
    else:
        preset, options = (baseline, combined_options) if pick == "combined" else (pick, ())
        chosen.extend(run_train(args, pick, preset, s, args.cnn_epochs, options) for s in SEEDS[1:])

    transfer = {
        name: run_train(args, name, name, seed, args.transfer_epochs,
                        ("--train-scope", args.transfer_scope))
        for name in ("resnet-scratch", "resnet-transfer")
    }
    all_results = [*baseline_group, *chosen, *transfer.values()]
    if len({state["split_sha256"] for _, state in all_results}) != 1:
        raise ValueError("The study requires an identical train/validation split across all arms.")

    # Fix all decisions and evaluation targets by validation before using test labels.
    primary, reference = chosen[0][0], baseline_group[0][0]
    selected = dict(
        preset=pick,
        reason="seed 101 validation accuracy, breaking ties with hard-label cross-entropy",
        combined_components=positive if "combined" in candidates else [],
        primary_run=primary.as_posix(), reference_run=reference.as_posix(),
        representative_seed=seed,
    )
    lock = dict(selected=selected, seeds=list(SEEDS),
                split_sha256=chosen[0][1]["split_sha256"],
                checkpoints={run.as_posix(): checkpoint_hash(run) for run, _ in all_results})
    decision_path = ROOT / "runs/decisions.json"
    if decision_path.exists():
        if read(decision_path) != lock:
            raise ValueError("The saved pre-test decision or checkpoints differ from this study.")
    else:
        write(decision_path, lock)

    # Evaluate the representative custom CNN first, with matched Grad-CAM against the baseline.
    final_test(args, chosen[0], reference)
    test_scores = {
        run: final_test(args, (run, state), reference if run == primary else None)
        for run, state in all_results
    }
    summary = dict(
        ablation=[row(name, result) for name, result in candidates.items()],
        selected=selected,
        groups={"baseline": report_group(baseline_group), "selected": report_group(chosen)},
        transfer=[
            {**row(name, result), "test_acc": test_scores[result[0]]}
            for name, result in transfer.items()
        ],
    )
    write(ROOT / "runs/summary.json", summary)
    print("Finished all measured comparisons and wrote runs/summary.json", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cnn-epochs", type=int, default=24)
    cli.add_argument("--transfer-epochs", type=int, default=10)
    cli.add_argument("--transfer-scope", choices=["all", "last-stage"], default="last-stage")
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--threads", type=int, default=6)
    cli.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--progress", type=int, default=0)
    args = cli.parse_args()
    if min(args.cnn_epochs, args.transfer_epochs, args.batch_size, args.threads) < 1:
        cli.error("budgets, batch size, and threads must be positive")
    study(args)
