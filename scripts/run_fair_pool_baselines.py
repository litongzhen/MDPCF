"""Fair-pool comparison: give DiCE-Random and DiCoFlex the same M=50 candidate pool
and the exact same Split-A LOF-DPP selector (K=10) used by MDPCE.

Generates M=50 candidates per source instance for DiCE-Random and DiCoFlex across
all 5 datasets and 3 seeds (42, 43, 44), applies Split-A LOF-DPP selection (K=10),
and evaluates on Split-B held-out LOF, Gower 1-NN, Isolation Forest inlier rate,
coverage, validity, diversity, proximity, and sparsity.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_framework.evaluate import (
    _feature_names,
    _num_cat_cols,
    build_evaluation_summary,
)
from mdpcf.sample import encode_raw_features_for_black_box
from scripts.run_selector_ablation_revision import (
    fast_dpp_select,
    fit_dataset_models,
    vectorized_gower_pair_and_orig,
)

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
SEEDS = [42, 43, 44]
TARGET_CLASS = {"adult": 1, "bank": 1, "default": 0, "gmc": 0, "lending-club": 1}


def ensure_dicoflex_50(dataset: str, seed: int, save_root: Path):
    target_dir = save_root / "dicoflex_50" / f"seed[{seed}]"
    cfs_matches = list((target_dir / dataset).rglob("cfs.csv")) if (target_dir / dataset).exists() else []
    if cfs_matches:
        return cfs_matches[0].parent

    # Copy pre-trained dicoflex_model if available so we don't even retrain MAF!
    src_base = REPO_ROOT / "results" / "final_baselines_train_fitted_v1" / "runs" / f"seed[{seed}]" / dataset / "DiCoFlex"
    src_models = list(src_base.rglob("dicoflex_model"))
    out_folder = (
        target_dir
        / dataset
        / "DiCoFlex"
        / "epochs[10]_p[2.0]_temp[0.8]_nn[32]_train[2000]"
        / "100_samples_CFs_50"
    )
    if src_models:
        import shutil
        dst_model = out_folder / "dicoflex_model"
        dst_model.parent.mkdir(parents=True, exist_ok=True)
        if not dst_model.exists():
            shutil.copytree(src_models[0], dst_model)

    cmd = [
        sys.executable,
        "main.py",
        "--dataname", dataset,
        "--method", "dicoflex",
        "--mode", "sample",
        "--num_encoding", "minmax",
        "--gumbel_softmax", "True",
        "--sigmoid", "True",
        "--hidden_dims", "16",
        "--seed", str(seed),
        "--black_box_seed", "42",
        "--run_tag", "final_main_ablation_e2000",
        "--save_path", str(target_dir),
        "--num_samples", "100",
        "--source_start", "0",
        "--target_class", str(TARGET_CLASS[dataset]),
        "--total_CFs", "50",
        "--dicoflex_epochs", "10",
        "--dicoflex_n_nearest", "32",
        "--dicoflex_train_samples", "2000",
        "--dicoflex_p_value", "2.0",
        "--dicoflex_temperature", "0.8",
        "--dicoflex_prob_threshold", "0.55",
        "--gpu", "0",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"DiCoFlex-50 {dataset} seed={seed} failed:\n{proc.stderr[-1000:]}")
    print(f"[done] DiCoFlex-50 {dataset} seed={seed} ({time.time() - t0:.1f}s)", flush=True)
    return out_folder


def ensure_dice_50(dataset: str, seed: int, save_root: Path):
    target_dir = save_root / "dice_50" / f"seed[{seed}]"
    cfs_matches = list((target_dir / dataset).rglob("cfs.csv")) if (target_dir / dataset).exists() else []
    if cfs_matches:
        return cfs_matches[0].parent

    cmd = [
        sys.executable,
        "main.py",
        "--dataname", dataset,
        "--method", "dice",
        "--mode", "sample",
        "--dice_method", "random",
        "--num_encoding", "minmax",
        "--gumbel_softmax", "True",
        "--sigmoid", "True",
        "--hidden_dims", "16",
        "--seed", str(seed),
        "--black_box_seed", "42",
        "--run_tag", "final_main_ablation_e2000",
        "--save_path", str(target_dir),
        "--num_samples", "100",
        "--source_start", "0",
        "--target_class", str(TARGET_CLASS[dataset]),
        "--total_CFs", "50",
        "--gpu", "-1",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"DiCE-50 {dataset} seed={seed} failed:\n{proc.stderr[-1000:]}")
    print(f"[done] DiCE-50 {dataset} seed={seed} ({time.time() - t0:.1f}s)", flush=True)
    return list((target_dir / dataset).rglob("cfs.csv"))[0].parent


def select_and_evaluate(run_dir: Path, method_label: str, dataset: str, seed: int, m_models: dict):
    info = m_models["info"]
    cfs_raw = pd.read_csv(run_dir / "cfs.csv")
    originals = pd.read_csv(run_dir / "original_test_samples.csv")
    originals_by_id = {int(r["id"]): r for _, r in originals.iterrows()}
    valid_cfs = cfs_raw[cfs_raw["target_prob"].astype(float) > 0.5].copy()

    selected_frames = []
    for sid, orig_row in originals_by_id.items():
        pool = valid_cfs[valid_cfs["id"] == sid].reset_index(drop=True)
        if pool.empty:
            continue
        if len(pool) <= 10:
            selected_frames.append(pool)
            continue
        probs = pool["target_prob"].to_numpy(dtype=float)
        dist_mat, prox_orig = vectorized_gower_pair_and_orig(
            pool, orig_row, m_models["feature_names"], m_models["num_cols"], m_models["cat_cols"], info
        )
        encoded = encode_raw_features_for_black_box(pool, info)
        scores = -m_models["lof_a"].score_samples(encoded)
        idx = fast_dpp_select(dist_mat, prox_orig, probs, scores, total_CFs=10, mode="dpp", pw=4.0)
        selected_frames.append(pool.iloc[idx].copy())

    sel_cfs = pd.concat(selected_frames, ignore_index=True) if selected_frames else valid_cfs.iloc[:0]
    summary = build_evaluation_summary(
        sel_cfs, originals, info, total_CFs=10, threshold=0.5, train_df=None, enforce_constraints=False, data_dir=None
    ).iloc[0].to_dict()

    enc_sel = encode_raw_features_for_black_box(sel_cfs, info)
    lof_b_val = float((-m_models["lof_b"].score_samples(enc_sel)).mean()) if len(sel_cfs) else np.nan

    X_nn = m_models["nn_prep"].transform(sel_cfs[m_models["feature_names"]])
    if hasattr(X_nn, "toarray"):
        X_nn = X_nn.toarray()
    if m_models["has_cat"]:
        X_nn[:, m_models["n_num"] :] *= 0.5
    dists_1nn, _ = m_models["nn_model"].kneighbors(X_nn)
    mean_1nn = float(np.mean(dists_1nn[:, 0] / max(len(m_models["feature_names"]), 1)))

    X_if = m_models["if_prep"].transform(sel_cfs[m_models["feature_names"]])
    if hasattr(X_if, "toarray"):
        X_if = X_if.toarray()
    if_inlier = float(np.mean(m_models["if_model"].decision_function(X_if) >= 0.0))

    return {
        "dataset": dataset,
        "method": method_label,
        "seed": seed,
        "coverage": float(summary["coverage"]),
        "validity": float(summary["validity_generated"]),
        "valid_yield": float(summary["validity_expected"]),
        "diversity": float(summary["diversity"]),
        "proximity": float(summary["proximity"]),
        "sparsity": float(summary["sparsity"]),
        "lof_holdout": lof_b_val,
        "1nn_mean": mean_1nn,
        "if_inlier": if_inlier,
        "n_cf": len(sel_cfs),
    }


def main():
    from concurrent.futures import ThreadPoolExecutor

    save_root = REPO_ROOT / "results" / "rev_fair_pool"
    tasks = [(ds, seed) for ds in DATASETS for seed in SEEDS]
    print(f"Generating M=50 pools for DiCoFlex & DiCE across {len(tasks)} runs...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs_dfx = {(ds, s): pool.submit(ensure_dicoflex_50, ds, s, save_root) for ds, s in tasks}
        futs_dice = {(ds, s): pool.submit(ensure_dice_50, ds, s, save_root) for ds, s in tasks}
        dfx_dirs = {k: f.result() for k, f in futs_dfx.items()}
        dice_dirs = {k: f.result() for k, f in futs_dice.items()}

    rows = []
    for ds in DATASETS:
        m_models = fit_dataset_models(ds)
        for seed in SEEDS:
            rows.append(select_and_evaluate(dfx_dirs[(ds, seed)], "DiCoFlex+LOF-DPP", ds, seed, m_models))
            rows.append(select_and_evaluate(dice_dirs[(ds, seed)], "DiCE-Random+LOF-DPP", ds, seed, m_models))

    out_dir = REPO_ROOT / "results" / "revision_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fair_pool_baselines_per_seed.csv", index=False)
    print("\n=== Fair-Pool Baselines (+LOF-A DPP Selector, M=50 -> K=10) ===")
    print(
        df.groupby(["dataset", "method"])[
            ["coverage", "valid_yield", "diversity", "proximity", "lof_holdout", "1nn_mean", "if_inlier"]
        ]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
