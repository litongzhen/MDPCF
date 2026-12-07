"""Initialization strategy ablation using existing 2000-epoch CSVAE checkpoints.

Compares 4 initialization strategies under identical optimization budget (M=50, K=10),
objective weights, and Split-A LOF-DPP candidate selection across all 5 datasets and
3 seeds (42, 43, 44):
1. dispersed       (exact regular simplex / greedy spherical, MDPCE default)
2. identical       (all candidates start at center w0)
3. gaussian_noise  (unnormalized Gaussian perturbation scaled to expected radius)
4. random_unit     (isotropic random unit sphere vectors at radius r)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
SEEDS = [42, 43, 44]
TARGET_CLASS = {"adult": 1, "bank": 1, "default": 0, "gmc": 0, "lending-club": 1}
DIV_WEIGHT = {"adult": "2.0", "bank": "3.0", "default": "2.0", "gmc": "3.0", "lending-club": "3.0"}
RAD_SCALE = {"adult": "0.1", "bank": "0.2", "default": "0.2", "gmc": "0.2", "lending-club": "0.2"}
PRIOR_INIT = {"adult": "0.0", "bank": "0.0", "default": "0.3", "gmc": "0.3", "lending-club": "0.0"}

STRATEGIES = ["identical", "gaussian_noise", "random_unit"]


def run_sampling_for_strategy(dataset: str, seed: int, strategy: str, save_root: Path):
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
        "--dataname", dataset,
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
        "--save_path", str(save_root / strategy),
        "--gpu", "-1",
        "--num_samples", "100",
        "--source_start", "0",
        "--target_class", str(TARGET_CLASS[dataset]),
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
        "--latent_init_radius_scale", RAD_SCALE[dataset],
        "--latent_init_strategy", strategy,
        "--target_prior_init_weight", PRIOR_INIT[dataset],
        "--diversity_weight", DIV_WEIGHT[dataset],
        "--plausibility_weight_latent", "0.0",
        "--cf_selection_metric", "lof_dpp",
        "--cf_selection_plausibility_weight", "4.0",
        "--cf_selection_proximity_weight", "0.5",
        "--cf_selection_confidence_weight", "0.5",
        "--categorical_straight_through", "True",
        "--enforce_constraints", "False",
        "--save_candidate_pool",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{dataset} seed={seed} {strategy} failed:\n{proc.stderr[-1000:]}")
    return elapsed


def evaluate_all(save_root: Path):
    rows = []
    for ds in DATASETS:
        print(f"Evaluating init ablation on {ds} with Split-A/B protocol...", flush=True)
        m = fit_dataset_models(ds)
        info = m["info"]

        strategy_roots = [("dispersed", REPO_ROOT / "results" / "ablation_pool" / "runs" / ds)] + [
            (st, save_root / st / ds) for st in STRATEGIES
        ]
        for st, root in strategy_roots:
            if not root.exists():
                continue
            pools = sorted(
                [
                    p
                    for p in root.rglob("candidate_pool")
                    if "bb[mlp]" not in str(p) and "standard_vae" not in str(p)
                ]
            )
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

                cfs = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=originals.columns)
                summary = build_evaluation_summary(
                    cfs, originals, info, total_CFs=10, threshold=0.5, train_df=None, enforce_constraints=False, data_dir=None
                ).iloc[0].to_dict()
                if len(cfs):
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
                else:
                    lof_b_val, mean_1nn, if_inlier = np.nan, np.nan, np.nan

                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "init_strategy": st,
                        "coverage": float(summary["coverage"]),
                        "validity": float(summary["validity_generated"]),
                        "valid_yield": float(summary["validity_expected"]),
                        "diversity": float(summary["diversity"]),
                        "proximity": float(summary["proximity"]),
                        "sparsity": float(summary["sparsity"]),
                        "lof_holdout": lof_b_val,
                        "1nn_mean": mean_1nn,
                        "if_inlier": if_inlier,
                        "n_cf": len(cfs),
                    }
                )

    out_dir = REPO_ROOT / "results" / "revision_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "init_ablation_per_seed.csv", index=False)
    agg = df.groupby(["dataset", "init_strategy"]).agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]).strip("_") for col in agg.columns]
    agg.to_csv(out_dir / "init_ablation_summary.csv", index=False)

    print("\n=== Initialization Ablation Summary (Mean across 3 seeds) ===")
    print(
        df.groupby(["dataset", "init_strategy"])[
            ["coverage", "valid_yield", "diversity", "proximity", "lof_holdout", "1nn_mean", "if_inlier"]
        ]
        .mean()
        .round(3)
        .to_string()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    save_root = REPO_ROOT / "results" / "rev_init"
    if not args.eval_only:
        tasks = []
        for ds in DATASETS:
            for seed in SEEDS:
                for st in STRATEGIES:
                    cfs_done = list((save_root / st / ds).rglob("cfs.csv")) if (save_root / st / ds).exists() else []
                    if any(f"seed[{seed}]" in str(p) for p in cfs_done):
                        print(f"[skip] {ds} seed={seed} {st}", flush=True)
                        continue
                    tasks.append((ds, seed, st))
        print(f"Running {len(tasks)} init ablation tasks with {args.workers} CPU workers...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_sampling_for_strategy, ds, s, st, save_root): (ds, s, st) for ds, s, st in tasks}
            for fut in as_completed(futs):
                ds, s, st = futs[fut]
                t = fut.result()
                print(f"[done] {ds} seed={s} {st} ({t:.1f}s)", flush=True)
    evaluate_all(save_root)


if __name__ == "__main__":
    main()
