"""Fast vectorized selector ablation across all 5 datasets and 3 seeds on saved CSVAE candidate pools.

Re-selects K=10 counterfactuals from the M=50 valid candidate pools saved under
``results/ablation_pool/runs`` using selectors fitted strictly on training Split A
(for density-based selectors) or Split-A-independent criteria, then evaluates all
selected sets on disjoint Split B LOF, Gower 1-NN, and Isolation Forest inlier rate.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_framework.evaluate import (
    _feature_names,
    _make_one_hot_encoder,
    _num_cat_cols,
    build_evaluation_summary,
)
from mdpcf.sample import (
    _dpp_log_det_score,
    _normalize_selection_penalty,
    encode_raw_features_for_black_box,
    fit_encoded_knn_selector,
    score_raw_candidates_with_knn,
)
from utils_train import preprocess

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
TARGET_CLASS = {"adult": 1, "bank": 1, "default": 0, "gmc": 0, "lending-club": 1}


def vectorized_gower_pair_and_orig(pool: pd.DataFrame, orig_row: pd.Series, feature_names, num_cols, cat_cols, info):
    n = len(pool)
    dist_mat = np.zeros((n, n), dtype=float)
    prox_orig = np.zeros(n, dtype=float)
    n_feat = max(len(feature_names), 1)
    for feat in feature_names:
        if feat in num_cols:
            vals = pool[feat].to_numpy(dtype=float)
            oval = float(orig_row[feat])
            nmin = float(info.get("num_min", {}).get(feat, 0.0))
            nmax = float(info.get("num_max", {}).get(feat, 1.0))
            denom = max(nmax - nmin, 1e-12)
            dist_mat += np.abs(vals[:, None] - vals[None, :]) / denom
            prox_orig += np.abs(vals - oval) / denom
        elif feat in cat_cols:
            vals = pool[feat].astype(str).to_numpy()
            oval = str(orig_row[feat])
            dist_mat += (vals[:, None] != vals[None, :]).astype(float)
            prox_orig += (vals != oval).astype(float)
    return dist_mat / n_feat, prox_orig / n_feat


def fast_dpp_select(dist_mat, prox_orig, probs, plaus_scores, total_CFs=10, mode="dpp", pw=4.0, w_prox=0.5, w_conf=0.5):
    n = len(probs)
    if n <= total_CFs:
        return np.arange(n, dtype=int)
    if mode == "random":
        rng = np.random.default_rng(0)
        return np.sort(rng.choice(n, size=total_CFs, replace=False))
    if mode == "top_k":
        return np.argsort(-probs, kind="stable")[:total_CFs]

    norm_probs = np.clip(probs, 0.0, 1.0)
    norm_prox = _normalize_selection_penalty(prox_orig)
    log_q = w_conf * norm_probs - w_prox * norm_prox
    if plaus_scores is not None and pw > 0:
        log_q = log_q - pw * _normalize_selection_penalty(plaus_scores)

    selected = [int(np.argmax(log_q))]
    remaining = set(range(n)) - set(selected)
    while len(selected) < total_CFs and remaining:
        best_idx = max(
            remaining,
            key=lambda idx: _dpp_log_det_score(dist_mat, selected + [idx], quality_scores=log_q),
        )
        selected.append(int(best_idx))
        remaining.remove(best_idx)
    return np.asarray(selected, dtype=int)


def fit_dataset_models(dataset: str, seed: int = 0):
    data_dir = REPO_ROOT / "data" / dataset
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    X_enc = preprocess(
        str(data_dir),
        task_type=info["task_type"],
        cat_encoding="one-hot",
        num_encoding="minmax",
    )[0][0]
    _, _, _, _, _, _, y = preprocess(
        str(data_dir),
        task_type=info["task_type"],
        inverse=True,
        num_encoding="minmax",
    )
    train_labels = np.asarray(y[0] if isinstance(y, tuple) else y)
    if train_labels.ndim > 1:
        train_labels = train_labels.argmax(axis=1)
    train_labels = train_labels.reshape(-1)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X_enc))
    half = len(order) // 2
    idx_a, idx_b = order[:half], order[half:]
    X_a, y_a = X_enc[idx_a], train_labels[idx_a]
    X_b = X_enc[idx_b]

    lof_a = LocalOutlierFactor(n_neighbors=min(20, len(X_a) - 1), novelty=True).fit(X_a)
    lof_b = LocalOutlierFactor(n_neighbors=min(20, len(X_b) - 1), novelty=True).fit(X_b)
    gmm_a = GaussianMixture(
        n_components=min(10, max(1, len(X_a) // 100)),
        covariance_type="diag",
        random_state=0,
    ).fit(X_a)
    if_a = IsolationForest(n_estimators=200, contamination="auto", random_state=0, n_jobs=-1).fit(X_a)
    knn_a = fit_encoded_knn_selector(X_a, y_a, TARGET_CLASS[dataset], k=5)

    train_df = pd.read_csv(data_dir / "train.csv")
    feature_names = _feature_names(info)
    num_cols, cat_cols = _num_cat_cols(info)
    clean_train = train_df[feature_names]

    t_nn = []
    if num_cols:
        t_nn.append(("num", MinMaxScaler(), num_cols))
    if cat_cols:
        t_nn.append(("cat", _make_one_hot_encoder(), cat_cols))
    nn_prep = ColumnTransformer(transformers=t_nn, sparse_threshold=0)
    X_nn = nn_prep.fit_transform(clean_train)
    if hasattr(X_nn, "toarray"):
        X_nn = X_nn.toarray()
    n_num = len(num_cols)
    if cat_cols:
        X_nn[:, n_num:] *= 0.5
    nn_model = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(X_nn)

    if_prep = ColumnTransformer(transformers=t_nn, sparse_threshold=0)
    X_if = if_prep.fit_transform(clean_train)
    if hasattr(X_if, "toarray"):
        X_if = X_if.toarray()
    if_model = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1).fit(X_if)

    return {
        "info": info,
        "feature_names": feature_names,
        "num_cols": set(num_cols),
        "cat_cols": set(cat_cols),
        "n_num": n_num,
        "has_cat": bool(cat_cols),
        "lof_a": lof_a,
        "lof_b": lof_b,
        "gmm_a": gmm_a,
        "if_a": if_a,
        "knn_a": knn_a,
        "nn_prep": nn_prep,
        "nn_model": nn_model,
        "if_prep": if_prep,
        "if_model": if_model,
    }


def main():
    selectors = ["lof_dpp", "gmm_dpp", "if_dpp", "knn_dpp", "dpp_only", "top_k", "random"]
    pool_root = REPO_ROOT / "results" / "ablation_pool" / "runs"
    rows = []

    for ds in DATASETS:
        t0 = time.time()
        m = fit_dataset_models(ds)
        info = m["info"]
        runs = sorted(
            [
                p.parent
                for p in (pool_root / ds).rglob("candidate_pool")
                if "bb[mlp]" not in str(p) and "standard_vae" not in str(p)
            ]
        )
        for run_dir in runs:
            cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            seed = int(cfg["seed"])
            originals = pd.read_csv(run_dir / "original_test_samples.csv")
            originals_by_id = {int(r["id"]): r for _, r in originals.iterrows()}
            pool_dir = run_dir / "candidate_pool"

            # Preload and score all pools once per run!
            precomputed = []
            for pp in sorted(pool_dir.glob("*.csv"), key=lambda p: int(p.stem)):
                pool = pd.read_csv(pp)
                if pool.empty:
                    continue
                sid = int(pool["id"].iloc[0])
                orig_row = originals_by_id[sid]
                probs = pool["target_prob"].to_numpy(dtype=float)
                dist_mat, prox_orig = vectorized_gower_pair_and_orig(
                    pool, orig_row, m["feature_names"], m["num_cols"], m["cat_cols"], info
                )
                encoded = encode_raw_features_for_black_box(pool, info)
                scores_map = {
                    "lof_dpp": -m["lof_a"].score_samples(encoded),
                    "gmm_dpp": -m["gmm_a"].score_samples(encoded),
                    "if_dpp": -m["if_a"].score_samples(encoded),
                    "knn_dpp": score_raw_candidates_with_knn(pool, info, m["knn_a"]),
                    "dpp_only": None,
                    "top_k": None,
                    "random": None,
                }
                precomputed.append((sid, pool, probs, dist_mat, prox_orig, scores_map))

            for sel in selectors:
                chosen_list = []
                for sid, pool, probs, dist_mat, prox_orig, scores_map in precomputed:
                    if sel in {"top_k", "random"}:
                        idx = fast_dpp_select(dist_mat, prox_orig, probs, None, 10, mode=sel, pw=0.0)
                    elif sel == "dpp_only":
                        idx = fast_dpp_select(dist_mat, prox_orig, probs, None, 10, mode="dpp", pw=0.0)
                    else:
                        idx = fast_dpp_select(dist_mat, prox_orig, probs, scores_map[sel], 10, mode="dpp", pw=4.0)
                    c = pool.iloc[idx].copy()
                    c["id"] = sid
                    chosen_list.append(c)

                cfs = pd.concat(chosen_list, ignore_index=True)
                summary = build_evaluation_summary(
                    cfs, originals, info, total_CFs=10, threshold=0.5, train_df=None, enforce_constraints=False, data_dir=None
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

                rows.append(
                    {
                        "dataset": ds,
                        "seed": seed,
                        "selector": sel,
                        "coverage": float(summary["coverage"]),
                        "validity": float(summary["validity_generated"]),
                        "diversity": float(summary["diversity"]),
                        "proximity": float(summary["proximity"]),
                        "sparsity": float(summary["sparsity"]),
                        "lof_holdout": lof_b_val,
                        "1nn_mean": mean_1nn,
                        "if_inlier": if_inlier,
                        "n_cf": len(cfs),
                    }
                )
        print(f"Finished {ds} in {time.time() - t0:.1f}s", flush=True)

    out_dir = REPO_ROOT / "results" / "revision_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "selector_ablation_per_seed.csv", index=False)
    agg = df.groupby(["dataset", "selector"]).agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]).strip("_") for col in agg.columns]
    agg.to_csv(out_dir / "selector_ablation_summary.csv", index=False)

    print("\n=== Selector Ablation Summary (Mean across 3 seeds) ===")
    print(df.groupby(["dataset", "selector"])[["coverage", "diversity", "proximity", "lof_holdout", "1nn_mean", "if_inlier"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
