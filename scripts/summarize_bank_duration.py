"""Matched-query Bank sensitivity summary with and without duration."""

from pathlib import Path
import json
import sys

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mdpcf.sample import encode_raw_features_for_black_box
from mdpcf.csvae.model import BBMLPCLF
from scripts.heldout_lof_eval import split_lofs
from utils_train import preprocess

PILOT = ROOT / "results/bank_no_duration/pilot_10_3000"
ORIGINAL = ROOT / "results/final_main_ablation_3000/runs/bank"
SEEDS = (42, 43, 44)
OUTPUT_DIR = ROOT / "experiment_results" / "revision"


def read_run(root: Path, dataset: str, seed: int):
    matches = [
        path.parent for path in root.rglob("source_manifest.csv")
        if f"seed[{seed}]" in path.parts[-3]
        and "bb[" not in str(path)
        and "standard_vae" not in str(path)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {dataset} run for seed {seed}, found {len(matches)}")
    run = matches[0]
    manifest = pd.read_csv(run / "source_manifest.csv")
    if not manifest["test_index"].is_unique or not manifest["black_box_pred"].eq(0).all():
        raise ValueError(f"Unexpected source cohort in {run}")
    source_by_test_index = dict(zip(manifest.test_index.astype(int), manifest.selected_order.astype(int)))
    originals = pd.read_csv(run / "original_test_samples.csv").set_index("id")
    candidates = pd.read_csv(run / "cfs.csv")
    if dataset == "bank_no_duration" and "duration" in candidates:
        raise ValueError(f"duration occurs in the no-duration result {run}")
    return source_by_test_index, originals, candidates


def main():
    info, _, lof_b = split_lofs("bank_no_duration")
    rows = []
    for seed in SEEDS:
        old_map, old_sources, old_cfs = read_run(ORIGINAL, "bank", seed)
        new_map, new_sources, new_cfs = read_run(PILOT / "bank_no_duration", "bank_no_duration", seed)
        common_test_indices = sorted(set(old_map) & set(new_map))
        if common_test_indices != list(range(10)):
            raise ValueError(f"Unexpected matched queries for seed {seed}: {common_test_indices}")
        pd.testing.assert_frame_equal(
            old_sources.loc[[old_map[index] for index in common_test_indices]].drop(columns="duration").reset_index(drop=True),
            new_sources.loc[[new_map[index] for index in common_test_indices]].reset_index(drop=True),
            check_dtype=False, rtol=1e-6, atol=1e-7,
        )
        for test_index in common_test_indices:
            for condition, source_id, cfs in (
                ("with_duration", old_map[test_index], old_cfs),
                ("without_duration", new_map[test_index], new_cfs),
            ):
                valid = cfs.loc[
                    (cfs.id == source_id) & (cfs.target_prob.astype(float) > 0.5)
                ].copy()
                common_features = valid.drop(columns="duration", errors="ignore")
                lof_values = -lof_b.score_samples(
                    encode_raw_features_for_black_box(common_features, info)
                ) if len(valid) else pd.Series(dtype=float)
                rows.append({
                    "seed": seed,
                    "test_index": test_index,
                    "condition": condition,
                    "valid_count": len(valid),
                    "coverage": int(len(valid) > 0),
                    "valid_yield": len(valid) / 10,
                    "lof_common_features": float(lof_values.mean()) if len(valid) else float("nan"),
                })
    results = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "bank_duration_3000_per_source.csv"
    results.to_csv(output, index=False)
    print(results.groupby("condition")[["valid_count", "coverage", "valid_yield", "lof_common_features"]].agg(["mean", "std"]))
    per_seed = results.groupby(["condition", "seed"], as_index=False).agg(
        coverage=("coverage", "mean"),
        valid_yield=("valid_yield", "mean"),
        mean_valid_outputs=("valid_count", "mean"),
        lof_common_features=("lof_common_features", "mean"),
    )
    per_seed.to_csv(OUTPUT_DIR / "bank_duration_3000_per_seed.csv", index=False)
    summary = per_seed.drop(columns="seed").groupby("condition").agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.to_csv(OUTPUT_DIR / "bank_duration_3000_summary.csv")
    classifier_rows = []
    for dataset in ("bank", "bank_no_duration"):
        data_dir = ROOT / "data" / dataset
        info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
        encoded, _, _, _, labels = preprocess(
            str(data_dir),
            task_type=info["task_type"],
            cat_encoding="one-hot",
            num_encoding="minmax",
        )
        _, x_test = encoded
        _, y_test = labels
        class_map = {info["negative_class"]: 0, info["target_class"]: 1}
        y = np.asarray([class_map[row[0]] for row in y_test])
        run_tag = "final_main_ablation_e2000" if dataset == "bank" else "bank_no_duration"
        model_path = data_dir / f"black_box_mlp_hidden_16_run[{run_tag}]_seed[42].pkl"
        model = BBMLPCLF(x_test.shape[-1])
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            probabilities = torch.softmax(
                model(torch.tensor(x_test, dtype=torch.float32)), dim=1,
            )[:, 1].numpy()
        predictions = probabilities > 0.5
        classifier_rows.append({
            "condition": "with_duration" if dataset == "bank" else "without_duration",
            "test_size": len(y),
            "accuracy": accuracy_score(y, predictions),
            "balanced_accuracy": balanced_accuracy_score(y, predictions),
            "roc_auc": roc_auc_score(y, probabilities),
            "positive_label_prevalence": y.mean(),
            "predicted_positive_rate": predictions.mean(),
        })
    pd.DataFrame(classifier_rows).to_csv(
        OUTPUT_DIR / "bank_duration_classifier_metrics.csv", index=False,
    )

    print(f"Matched source-seed pairs: {len(results) // 2}, saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
