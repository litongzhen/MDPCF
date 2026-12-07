"""Paired per-source tests for held-out LOF and diversity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mdpcf.sample import (  # noqa: E402
    compute_counterfactual_set_diversity,
    encode_raw_features_for_black_box,
)
from scripts.heldout_lof_eval import split_lofs  # noqa: E402


def per_source(cfs, info, lof_b):
    encoded = encode_raw_features_for_black_box(cfs, info)
    scored = cfs.copy()
    scored["lof_b"] = -lof_b.score_samples(encoded)
    rows = []
    for source_id, group in scored.groupby("id"):
        rows.append(
            {
                "id": int(source_id),
                "lof_b": float(group["lof_b"].mean()),
                "diversity": float(compute_counterfactual_set_diversity(group, info)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    datasets = ["adult", "bank", "default", "gmc", "lending-club"]
    rows = []
    for dataset in datasets:
        info, _, lof_b = split_lofs(dataset)
        main_dir = REPO_ROOT / "results" / "heldout_tables_ablation" / "csvae_transformer" / dataset
        main_frames = [
            per_source(pd.read_csv(path), info, lof_b)
            for path in sorted(main_dir.glob("seed*/cfs.csv"))
        ]
        main = pd.concat(main_frames, ignore_index=True)
        baseline_dir = REPO_ROOT / "results" / "final_baselines_cfs" / "runs"
        for method, key in [("DiCE", "dice"), ("DiCoFlex", "dicoflex")]:
            frames = []
            for path in baseline_dir.rglob("cfs.csv"):
                config_path = path.parent / "config.json"
                if not config_path.is_file():
                    continue
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if config.get("dataname") != dataset or config.get("method") != key:
                    continue
                cfs = pd.read_csv(path)
                if "target_prob" in cfs.columns:
                    cfs = cfs[cfs["target_prob"].astype(float) > 0.5]
                if cfs.empty:
                    continue
                frames.append(per_source(cfs, info, lof_b))
            if not frames:
                continue
            other = pd.concat(frames, ignore_index=True)
            for metric in ["lof_b", "diversity"]:
                a = main[metric].to_numpy()
                b = other[metric].to_numpy()
                n = min(len(a), len(b))
                stat, p = wilcoxon(a[:n], b[:n])
                rows.append(
                    {
                        "dataset": dataset,
                        "comparison": f"MDPCE-LOF-A vs {method}",
                        "metric": metric,
                        "mean_main": float(np.mean(a)),
                        "mean_other": float(np.mean(b)),
                        "p": float(p),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(REPO_ROOT / "results" / "heldout_significance_csva.csv", index=False)
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
