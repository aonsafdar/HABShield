"""Prediction-averaging ensemble across multiple HABNet checkpoints.

Loads one model at a time (to stay within GPU memory), collects per-fold
softmax probabilities, then averages them.  Works with the existing
nested-CV outer-fold structure: one final model per fold per backbone.

Usage
-----
    # Default: Panopticon LP + DINOv2-Large LP
    python ensemble_predict.py

    # Custom list of model name patterns (substring match against checkpoint filenames)
    python ensemble_predict.py \
        --models panopticon_LinearProbe10ch \
                 vit_large_patch14_dinov2_lvd142m_LinearProbe10ch

    # Optional output name
    python ensemble_predict.py --ensemble_name PanopticonDINO_avg
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)

# ── project root on sys.path ─────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from configs.habnet_config import create_habnet_config
from scripts import MultiFoldDataSplitter
from src.models.habnet import HABNetTrainer


# ── helpers ──────────────────────────────────────────────────────────────────

def find_checkpoint(model_dir: Path, fold_name: str, pattern_substr: str) -> Path:
    """Return the most-recent .pth file matching fold_name AND pattern_substr."""
    candidates = [
        p for p in model_dir.glob("*.pth")
        if fold_name in p.name and pattern_substr in p.name
        and "outer_train" in p.name
        and "epoch_" not in p.name          # prefer final saved model over periodic ckpts
    ]
    if not candidates:
        # fall back to periodic checkpoints if no final model found
        candidates = [
            p for p in model_dir.glob("*.pth")
            if fold_name in p.name and pattern_substr in p.name
            and "outer_train" in p.name
        ]
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found in {model_dir} for fold='{fold_name}', "
            f"pattern='{pattern_substr}'"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def get_probabilities(config: dict, checkpoint: Path,
                      test_records: pd.DataFrame,
                      fold_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a single HABNet checkpoint, run inference, return (y_prob, y_true)."""
    trainer = HABNetTrainer(config)
    trainer.load_model(str(checkpoint))
    results = trainer.predict(test_records, fold_model_name=f"ensemble_{fold_name}")

    # free GPU memory before loading next model
    del trainer.model
    torch.cuda.empty_cache()

    return results["probabilities"], results["true_labels"]


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    threshold = 0.5
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auprc":             float(average_precision_score(y_true, y_prob)),
        "auroc":             float(roc_auc_score(y_true, y_prob)),
    }


def compute_fold_statistics(fold_metrics: list[dict]) -> dict:
    keys = list(fold_metrics[0].keys())
    stats = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        stats[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return stats


def update_global_csv(csv_path: Path, ensemble_name: str,
                      timestamp: str, fold_stats: dict) -> None:
    row = {"model": ensemble_name, "timestamp": timestamp}
    for metric, s in fold_stats.items():
        row[f"{metric}_mean"] = s["mean"]
        row[f"{metric}_std"]  = s["std"]

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[df["model"] != ensemble_name]   # remove stale row if re-running
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(csv_path, index=False)
    print(f"📝 Updated global comparison file: {csv_path}")


# ── main ─────────────────────────────────────────────────────────────────────

DEFAULT_MODELS = [
    "panopticon_LinearProbe10ch",
    "vit_large_patch14_dinov2_lvd142m_LinearProbe10ch",
]

def main() -> None:
    parser = argparse.ArgumentParser(description="Prediction-averaging ensemble for HABNet")
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help="Substring patterns to identify each model's checkpoints (default: Panopticon LP + DINOv2 LP)",
    )
    parser.add_argument(
        "--ensemble_name", type=str, default=None,
        help="Name for the ensemble in result files (auto-generated if omitted)",
    )
    args = parser.parse_args()

    # auto-name: e.g. Ensemble_panopticon_LP__dinov2_LP
    if args.ensemble_name is None:
        short = [m.replace("vit_large_patch14_", "").replace("LinearProbe10ch", "LP") for m in args.models]
        args.ensemble_name = "HABNet_Ensemble_" + "__".join(short) + "_TemporalCV"

    print(f"\n{'='*70}")
    print(f"Prediction-Averaging Ensemble")
    print(f"  Models   : {args.models}")
    print(f"  Name     : {args.ensemble_name}")
    print(f"{'='*70}\n")

    config = create_habnet_config()
    model_dir = Path(config["paths"]["model_dir"]) / "HABNet"

    # load nested CV splits
    splitter = MultiFoldDataSplitter(config)
    nested_splits = splitter.load_nested_cv_splits(
        fold_info_path=config["paths"]["splits_dir"] + "/nested_cv_info.json"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    fold_metrics_list = []
    fold_details = {}

    for outer_fold_name, outer_fold_data in nested_splits.items():
        print(f"\n{'─'*60}")
        print(f"Outer fold: {outer_fold_name}")
        test_records = outer_fold_data["test"]
        print(f"  Test samples: {len(test_records)}")

        # collect probabilities from each model one-at-a-time
        all_probs: list[np.ndarray] = []
        y_true_ref: np.ndarray | None = None

        for model_pattern in args.models:
            ckpt = find_checkpoint(model_dir, outer_fold_name, model_pattern)
            print(f"\n  [{model_pattern}]")
            print(f"  Checkpoint: {ckpt.name}")

            y_prob, y_true = get_probabilities(config, ckpt, test_records, f"{outer_fold_name}_outer_train")

            if y_true_ref is None:
                y_true_ref = y_true
            else:
                assert np.array_equal(y_true_ref, y_true), (
                    "Label mismatch between models — fold data order must be consistent"
                )

            all_probs.append(y_prob)
            print(f"  Prob range: {y_prob.min():.3f} – {y_prob.max():.3f}")

        # average probabilities
        y_prob_avg = np.mean(np.stack(all_probs, axis=0), axis=0)
        y_pred_avg = (y_prob_avg >= 0.5).astype(int)

        print(f"\n  Ensemble predictions (averaged):")
        print(f"  True positive count : {int(y_true_ref.sum())}/{len(y_true_ref)}")
        print(f"  Predicted positives  : {int(y_pred_avg.sum())}/{len(y_pred_avg)}")
        print(f"  Prob range (avg)    : {y_prob_avg.min():.3f} – {y_prob_avg.max():.3f}")

        metrics = compute_metrics(y_true_ref, y_prob_avg)
        fold_details[outer_fold_name] = metrics
        fold_metrics_list.append(metrics)

        print("\n  Evaluation metrics:")
        for k, v in metrics.items():
            print(f"    {k:>20}: {v:.4f}")

    # aggregate
    fold_stats = compute_fold_statistics(fold_metrics_list)

    print(f"\n{'='*70}")
    print(f"  {args.ensemble_name} multifold statistics:")
    metric_names = ["accuracy", "precision", "recall", "f1",
                    "balanced_accuracy", "auprc", "auroc"]
    for m in metric_names:
        s = fold_stats[m]
        vals = [fold_details[f][m] for f in fold_details]
        print(f"  {m:>20}: {s['mean']:.4f} ± {s['std']:.4f}"
              f"  (Range: {min(vals):.4f} – {max(vals):.4f})")

    # save per-fold JSON
    eval_dir = Path(config["paths"]["eval_dir"]) / "nestedcv_results"
    eval_dir.mkdir(parents=True, exist_ok=True)
    result_path = eval_dir / f"{args.ensemble_name}_multifold_{timestamp}.json"
    result_data = {
        "model": args.ensemble_name,
        "timestamp": timestamp,
        "component_models": args.models,
        "n_folds": len(fold_details),
        "results": {
            "average_metrics": fold_stats,
            "fold_details": fold_details,
        },
    }
    with open(result_path, "w") as f:
        json.dump(result_data, f, indent=2)
    print(f"\n📊 Fold results saved: {result_path}")

    # update global comparison CSV
    global_csv = Path(config["paths"]["eval_dir"]) / "global_multifold_comparison.csv"
    update_global_csv(global_csv, args.ensemble_name, timestamp, fold_stats)

    print(f"\nCompleted at {datetime.now().strftime('%a %d %b %H:%M:%S %Z %Y')}")


if __name__ == "__main__":
    main()
