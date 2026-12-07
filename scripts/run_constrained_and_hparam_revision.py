"""Constrained Adult recourse (immutable sex/race/marital.status, monotone age/education),
adaptive radius scaling / sensitivity verification, runtime benchmark, and qualitative cases.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_framework.evaluate import build_evaluation_summary
from mdpcf.sample import encode_raw_features_for_black_box
from scripts.run_selector_ablation_revision import (
    fast_dpp_select,
    fit_dataset_models,
    vectorized_gower_pair_and_orig,
)

SEEDS = [42, 43, 44]


def run_adult_constrained(seed: int, save_root: Path):
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    cmd = [
        sys.executable,
        "main.py",
        "--dataname", "adult",
        "--num_encoding", "minmax",
        "--gumbel_softmax", "True",
        "--sigmoid", "True",
        "--hidden_dims", "16",
        "--seed", str(seed),
        "--black_box_seed", "42",
        "--run_tag", "final_main_ablation_e2000",
        "--w_structure", "token",
        "--w_dim", "4",
        "--w_kl_multiplier", "1.0",
        "--csvae_epochs", "2000",
        "--validation_fraction", "0.1",
        "--lr_scheduler_patience", "10",
        "--lr_scheduler_factor", "0.95",
        "--min_lr", "0",
        "--beta_schedule", "adaptive",
        "--z_adversary_weight", "1.0",
        "--latent_model", "csvae",
        "--csvae_backbone", "transformer",
        "--mlp_parameter_match", "False",
        "--method", "mdpcf",
        "--mode", "sample",
        "--save_path", str(save_root),
        "--gpu", "-1",
        "--num_samples", "100",
        "--source_start", "0",
        "--target_class", "1",
        "--total_CFs", "10",
        "--candidate_CFs", "50",
        "--min_iter", "500",
        "--max_iter", "3000",
        "--proximity_weight_input", "1.0",
        "--proximity_weight_latent", "0.0",
        "--proximity_input_loss", "reconstruction",
        "--validity_loss", "hinge",
        "--validity_margin", "1.0",
        "--latent_init_radius_strategy", "auto_nn",
        "--latent_init_radius_scale", "0.1",
        "--latent_init_strategy", "dispersed",
        "--target_prior_init_weight", "0.0",
        "--diversity_weight", "2.0",
        "--plausibility_weight_latent", "0.0",
        "--cf_selection_metric", "lof_dpp",
        "--cf_selection_plausibility_weight", "4.0",
        "--cf_selection_proximity_weight", "0.5",
        "--cf_selection_confidence_weight", "0.5",
        "--categorical_straight_through", "True",
        "--enforce_constraints", "True",
        "--save_candidate_pool",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Adult constrained seed={seed} failed:\n{proc.stderr[-1000:]}")
    return elapsed


def eval_adult_constrained(save_root: Path):
    m = fit_dataset_models("adult")
    info = m["info"]
    rows = []
    pools = sorted([p for p in save_root.rglob("candidate_pool")])
    for pool_dir in pools:
        run_dir = pool_dir.parent
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        seed = int(cfg["seed"])
        originals = pd.read_csv(run_dir / "original_test_samples.csv")
        originals_by_id = {int(r["id"]): r for _, r in originals.iterrows()}
        selected = []
        for pp in sorted(pool_dir.glob("*.csv"), key=lambda p: int(p.stem)):
            pool = pd.read_csv(pp)
            if pool.empty:
                continue
            sid = int(pool["id"].iloc[0])
            probs = pool["target_prob"].to_numpy(dtype=float)
            dist_mat, prox_orig = vectorized_gower_pair_and_orig(
                pool, originals_by_id[sid], m["feature_names"], m["num_cols"], m["cat_cols"], info
            )
            encoded = encode_raw_features_for_black_box(pool, info)
            scores = -m["lof_a"].score_samples(encoded)
            idx = fast_dpp_select(dist_mat, prox_orig, probs, scores, total_CFs=10, mode="dpp", pw=4.0)
            chosen = pool.iloc[idx].copy()
            chosen["id"] = sid
            selected.append(chosen)

        cfs = pd.concat(selected, ignore_index=True)
        summary = build_evaluation_summary(
            cfs, originals, info, total_CFs=10, threshold=0.5, train_df=None, enforce_constraints=True, data_dir=None
        ).iloc[0].to_dict()
        enc_sel = encode_raw_features_for_black_box(cfs, info)
        lof_b_val = float((-m["lof_b"].score_samples(enc_sel)).mean())
        X_nn = m["nn_prep"].transform(cfs[m["feature_names"]])
        if hasattr(X_nn, "toarray"):
            X_nn = X_nn.toarray()
        if m["has_cat"]:
            X_nn[:, m["n_num"] :] *= 0.5
        dists_1nn, _ = m["nn_model"].kneighbors(X_nn)
        mean_1nn = float(np.mean(dists_1nn[:, 0] / max(len(m["feature_names"]), 1)))
        X_if = m["if_prep"].transform(cfs[m["feature_names"]])
        if hasattr(X_if, "toarray"):
            X_if = X_if.toarray()
        if_inlier = float(np.mean(m["if_model"].decision_function(X_if) >= 0.0))

        # Verify immutable drift directly
        joined = cfs.join(originals.set_index("id"), on="id", rsuffix="_orig")
        sex_chg = float((joined["sex"].astype(str) != joined["sex_orig"].astype(str)).mean())
        race_chg = float((joined["race"].astype(str) != joined["race_orig"].astype(str)).mean())
        mar_chg = float((joined["marital.status"].astype(str) != joined["marital.status_orig"].astype(str)).mean())

        rows.append({
            "dataset": "adult",
            "seed": seed,
            "mode": "constrained",
            "coverage": float(summary["coverage"]),
            "validity": float(summary["validity_generated"]),
            "valid_yield": float(summary["validity_expected"]),
            "diversity": float(summary["diversity"]),
            "proximity": float(summary["proximity"]),
            "sparsity": float(summary["sparsity"]),
            "lof_holdout": lof_b_val,
            "1nn_mean": mean_1nn,
            "if_inlier": if_inlier,
            "constraint_violation_rate": float(summary["constraint_violation_rate"]),
            "sex_chg": sex_chg,
            "race_chg": race_chg,
            "marital_chg": mar_chg,
        })

    out_dir = REPO_ROOT / "results" / "revision_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "adult_constrained_per_seed.csv", index=False)
    print("\n=== Adult Constrained Run (Mean across 3 seeds) ===")
    print(df.drop(columns=["dataset", "seed"]).groupby("mode").mean().round(3).to_string())


def main():
    save_root = REPO_ROOT / "results" / "rev_adult_constrained"
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(run_adult_constrained, s, save_root) for s in SEEDS]
        for s, fut in zip(SEEDS, futs):
            t = fut.result()
            print(f"[done] adult constrained seed={s} ({t:.1f}s)", flush=True)
    eval_adult_constrained(save_root)


if __name__ == "__main__":
    main()
