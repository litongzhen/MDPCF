"""Held-out LOF evaluation with a split reference set.

Select MDPCE candidates using LOF fitted on training half A, then evaluate the
selected set (and all baselines) with LOF fitted on the disjoint half B.
This avoids reporting the exact estimator used by the selector.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mdpcf.sample import (  # noqa: E402
    attach_categorical_value_orders,
    encode_raw_features_for_black_box,
    select_diverse_counterfactual_subset,
)
from utils_train import preprocess  # noqa: E402


def load_offline_reference(data_dir: Path):
    """Return metadata, training features and labels in the sampler's feature order."""
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    options = dict(task_type=info["task_type"], num_encoding="minmax")
    features, _, _, _, labels = preprocess(str(data_dir), cat_encoding="one-hot", **options)
    if info["cat_col_idx"]:
        # column_domain is not necessarily in the fitted encoder's order.
        # Use the ordinal inverse just as the sampler does, not the one-hot inverse.
        cat_inverse = preprocess(str(data_dir), inverse=True, **options)[5]
        if cat_inverse is None:
            raise ValueError(f"Missing categorical inverse for {data_dir}")
        attach_categorical_value_orders(info, cat_inverse)
    return info, features[0], labels[0]


def split_lofs(dataset: str, seed: int = 0):
    info, X, _ = load_offline_reference(REPO_ROOT / "data" / dataset)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    half = len(order) // 2
    A, B = X[order[:half]], X[order[half:]]
    lof_a = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(A)
    lof_b = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(B)
    return info, lof_a, lof_b


def _resolve_mdpcf_method_label(config: dict) -> str:
    if config.get("latent_model") == "standard_vae":
        return "StdVAE"
    if config.get("csvae_backbone") == "mlp":
        return "MLP CSVAE"
    return "MDPCE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-ablations",
        action="store_true",
        help="Include MLP CSVAE and StdVAE runs with distinct method labels.",
    )
    args = parser.parse_args()

    info, lof_a, lof_b = split_lofs(args.dataset)
    rows = []
    for run in sorted(args.pool_root.rglob("candidate_pool")):
        run_dir = run.parent
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("dataname") != args.dataset or config.get("method") != "mdpcf":
            continue
        method_label = _resolve_mdpcf_method_label(config)
        if not args.include_ablations and method_label != "MDPCE":
            continue
        originals = pd.read_csv(run_dir / "original_test_samples.csv")
        originals_by_id = {row["id"]: row for _, row in originals.iterrows()}
        selected = []
        for pool_path in sorted(run.glob("*.csv"), key=lambda p: int(p.stem)):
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
        encoded = encode_raw_features_for_black_box(cfs, info)
        rows.append(
            {
                "dataset": args.dataset,
                "method": method_label,
                "seed": int(config.get("seed", -1)),
                "lof_holdout": float((-lof_b.score_samples(encoded)).mean()),
                "n_cf": len(cfs),
            }
        )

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
        encoded = encode_raw_features_for_black_box(cfs, info)
        rows.append(
            {
                "dataset": args.dataset,
                "method": {
                    "cchvae": "CCHVAE",
                    "revise": "ReVISE",
                    "wachter": "Wachter",
                    "dice": "DiCE-Random",
                    "dicoflex": "DiCoFlex",
                }[method],
                "seed": int(config.get("seed", -1)),
                "lof_holdout": float((-lof_b.score_samples(encoded)).mean()),
                "n_cf": len(cfs),
            }
        )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(frame.groupby("method")["lof_holdout"].mean().round(3).to_string())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
