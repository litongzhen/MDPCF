"""Export held-out-LOF selected counterfactual sets and their metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_framework.evaluate import build_evaluation_summary  # noqa: E402
from mdpcf.sample import (  # noqa: E402
    encode_raw_features_for_black_box,
    select_diverse_counterfactual_subset,
)
from scripts.heldout_lof_eval import split_lofs  # noqa: E402


def metrics_for(cfs, originals, info, train, data_dir, lof_b, total_cfs=10):
    encoded = encode_raw_features_for_black_box(cfs, info)
    cfs = cfs.copy()
    cfs["lof_b"] = -lof_b.score_samples(encoded)
    summary = build_evaluation_summary(
        cfs.drop(columns=["lof_b"]),
        originals,
        info,
        total_CFs=total_cfs,
        threshold=0.5,
        train_df=train,
        enforce_constraints=False,
        data_dir=str(data_dir),
    ).iloc[0].to_dict()
    summary["lof_b_mean"] = float(cfs["lof_b"].mean())
    summary["lof_b_best"] = float(cfs.groupby("id")["lof_b"].min().mean())
    return summary


def latent_variant(config):
    if config.get("latent_model") == "standard_vae":
        return "stdvae", "MDPCE-LOF-A"
    if config.get("csvae_backbone") == "mlp":
        return "csvae_mlp", "MLP CSVAE"
    return "csvae_transformer", "CSVAE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    info, lof_a, lof_b = split_lofs(args.dataset)
    data_dir = REPO_ROOT / "data" / args.dataset
    train = pd.read_csv(data_dir / "train.csv")
    rows = []

    for pool_dir in sorted(args.pool_root.rglob("candidate_pool")):
        run_dir = pool_dir.parent
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("dataname") != args.dataset or config.get("method") != "mdpcf":
            continue
        originals = pd.read_csv(run_dir / "original_test_samples.csv")
        originals_by_id = {row["id"]: row for _, row in originals.iterrows()}
        selected = []
        for pool_path in sorted(pool_dir.glob("*.csv"), key=lambda p: int(p.stem)):
            pool = pd.read_csv(pool_path)
            encoded = encode_raw_features_for_black_box(pool, info)
            scores = -lof_a.score_samples(encoded)
            latents = pool[[c for c in pool.columns if c.startswith("z_")]]
            chosen, _, _ = select_diverse_counterfactual_subset(
                pool,
                latents,
                pool["target_prob"].to_numpy(),
                info,
                10,
                selection_metric="plaus_dpp",
                candidate_plausibility_scores=scores,
                original_row=originals_by_id[int(pool["id"].iloc[0])],
                proximity_weight=0.5,
                confidence_weight=0.5,
                plausibility_weight=4.0,
            )
            chosen = chosen.copy()
            chosen["id"] = int(pool["id"].iloc[0])
            selected.append(chosen)
        if not selected:
            continue
        cfs = pd.concat(selected, ignore_index=True)
        seed = int(config.get("seed", -1))
        variant, label = latent_variant(config)
        out_dir = args.output_dir / variant / args.dataset / f"seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfs.to_csv(out_dir / "cfs.csv", index=False)
        summary = metrics_for(cfs, originals, info, train, data_dir, lof_b)
        summary.update(
            {"dataset": args.dataset, "method": label, "seed": seed, "n_cf": len(cfs)}
        )
        rows.append(summary)

    # LOF-free k-NN ablation already selected on the pools
    for knn_path in sorted(args.pool_root.rglob("ablate_knn.csv")):
        run_dir = knn_path.parent
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("dataname") != args.dataset or config.get("method") != "mdpcf":
            continue
        cfs = pd.read_csv(knn_path)
        originals = pd.read_csv(run_dir / "original_test_samples.csv")
        seed = int(config.get("seed", -1))
        variant, label = latent_variant(config)
        summary = metrics_for(cfs, originals, info, train, data_dir, lof_b)
        summary.update(
            {"dataset": args.dataset, "method": f"{label}-kNN", "seed": seed, "n_cf": len(cfs)}
        )
        rows.append(summary)

    # Baselines
    for cfs_path in args.baseline_root.rglob("cfs.csv"):
        config_path = cfs_path.parent / "config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("dataname") != args.dataset:
            continue
        method = config.get("method")
        if method not in {"cchvae", "revise", "wachter", "dice", "dicoflex"}:
            continue
        cfs = pd.read_csv(cfs_path)
        if "target_prob" in cfs.columns:
            cfs = cfs[cfs["target_prob"].astype(float) > 0.5]
        if cfs.empty:
            continue
        originals = pd.read_csv(cfs_path.parent / "original_test_samples.csv")
        summary = metrics_for(cfs, originals, info, train, data_dir, lof_b)
        summary.update(
            {
                "dataset": args.dataset,
                "method": {
                    "cchvae": "CCHVAE",
                    "revise": "ReVISE",
                    "wachter": "Wachter",
                    "dice": "DiCE",
                    "dicoflex": "DiCoFlex",
                }[method],
                "seed": int(config.get("seed", -1)),
                "n_cf": len(cfs),
            }
        )
        rows.append(summary)

    frame = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / f"{args.dataset}_metrics.csv", index=False)
    print(
        frame.groupby("method")[["lof_b_mean", "lof_b_best", "diversity"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
