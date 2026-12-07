"""Quantify CSVAE subspace disentanglement (z vs w) and background attribute preservation.

Evaluates:
1. Linear (LogisticRegression) and nonlinear (MLPClassifier) label probes predicting
   classifier predictions (and true labels) from:
   - CSVAE invariant source-context code z
   - CSVAE class-conditional recourse code w
   - Standard VAE single-branch latent code z (reference)
2. Feature-change concentration / background-attribute drift comparing unconstrained
   CSVAE (fixed z_0) vs StdVAE (unconstrained z) on Adult background attributes
   (sex, race, marital.status, native.country) and across all datasets.
3. Exports 2D UMAP/t-SNE latent coordinates for Adult seed 42 visualization.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mdpcf.csvae.model import BBMLPCLF
from utils_train import preprocess

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
SEEDS = [42, 43, 44]


def get_bb_preds_and_true(dataset: str):
    data_dir = REPO_ROOT / "data" / dataset
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    X_ohe, _, _, _, _ = preprocess(
        str(data_dir),
        task_type=info["task_type"],
        cat_encoding="one-hot",
        num_encoding="minmax",
    )
    ckpts = [
        p
        for p in sorted(data_dir.glob("black_box_mlp_*.pkl"))
        if "seed[42]" in p.name and "final_main_ablation_e2000" in p.name
    ]
    ckpt = ckpts[0]
    clf = BBMLPCLF(X_ohe[0].shape[1])
    clf.load_state_dict(torch.load(ckpt, map_location="cpu"))
    clf.eval()
    target_idx = int(info.get("target_class_idx", 1))
    with torch.no_grad():
        tr_pred = (torch.softmax(clf(torch.tensor(X_ohe[0], dtype=torch.float32)), dim=1)[:, target_idx] >= 0.5).numpy().astype(int)
        te_pred = (torch.softmax(clf(torch.tensor(X_ohe[1], dtype=torch.float32)), dim=1)[:, target_idx] >= 0.5).numpy().astype(int)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    tval = str(info["target_class"]).strip()
    tr_true = (train_df[info["target_col"]].astype(str).str.strip() == tval).astype(int).to_numpy()
    te_true = (test_df[info["target_col"]].astype(str).str.strip() == tval).astype(int).to_numpy()
    return info, tr_pred, te_pred, tr_true, te_true


def fit_probe(X_tr, y_tr, X_te, y_te):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr.reshape(len(X_tr), -1))
    X_te_s = scaler.transform(X_te.reshape(len(X_te), -1))

    lin = LogisticRegression(max_iter=1000, random_state=42)
    lin.fit(X_tr_s, y_tr)
    lin_probs = lin.predict_proba(X_te_s)[:, 1]
    lin_preds = (lin_probs >= 0.5).astype(int)

    mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, early_stopping=True, random_state=42)
    mlp.fit(X_tr_s, y_tr)
    mlp_probs = mlp.predict_proba(X_te_s)[:, 1]
    mlp_preds = (mlp_probs >= 0.5).astype(int)

    return {
        "lin_acc": float(accuracy_score(y_te, lin_preds)),
        "lin_bal_acc": float(balanced_accuracy_score(y_te, lin_preds)),
        "lin_auc": float(roc_auc_score(y_te, lin_probs)),
        "mlp_acc": float(accuracy_score(y_te, mlp_preds)),
        "mlp_bal_acc": float(balanced_accuracy_score(y_te, mlp_preds)),
        "mlp_auc": float(roc_auc_score(y_te, mlp_probs)),
    }


def evaluate_probes():
    rows = []
    for ds in DATASETS:
        print(f"Running disentanglement probes for {ds}...", flush=True)
        info, tr_pred, te_pred, tr_true, te_true = get_bb_preds_and_true(ds)
        ckpt_base = REPO_ROOT / "mdpcf" / "csvae" / "ckpt" / ds
        for seed in SEEDS:
            csvae_dir = ckpt_base / f"num[minmax]_loss[L2]_csvae_tokdec_gs[t1.0]_cont[sigmoid]_run[final_main_ablation_e2000]_seed[{seed}]"
            std_dir = ckpt_base / f"num[minmax]_loss[L2]_standard_vae_tokdec_gs[t1.0]_cont[sigmoid]_run[final_main_ablation_e2000]_seed[{seed}]"

            tr_z = np.load(csvae_dir / "train_z.npy")
            te_z = np.load(csvae_dir / "test_z.npy")
            tr_w = np.load(csvae_dir / "train_w.npy")
            te_w = np.load(csvae_dir / "test_w.npy")
            tr_std = np.load(std_dir / "train_z.npy")
            te_std = np.load(std_dir / "test_z.npy")

            # Subsample train to at most 15000 for fast consistent probe fitting
            if len(tr_z) > 15000:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(tr_z), size=15000, replace=False)
                tr_z_s, tr_w_s, tr_std_s, y_tr_s = tr_z[idx], tr_w[idx], tr_std[idx], tr_pred[idx]
            else:
                tr_z_s, tr_w_s, tr_std_s, y_tr_s = tr_z, tr_w, tr_std, tr_pred

            for space, Xtr, Xte in [
                ("CSVAE_z", tr_z_s, te_z),
                ("CSVAE_w", tr_w_s, te_w),
                ("StdVAE_z", tr_std_s, te_std),
            ]:
                metrics = fit_probe(Xtr, y_tr_s, Xte, te_pred)
                rows.append({"dataset": ds, "seed": seed, "space": space, "majority_acc": float(max(te_pred.mean(), 1 - te_pred.mean())), **metrics})

            # Save 2D t-SNE coordinates for Adult seed 42
            if ds == "adult" and seed == 42:
                rng = np.random.default_rng(42)
                vis_idx = rng.choice(len(te_z), size=min(1500, len(te_z)), replace=False)
                z_2d = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(te_z[vis_idx].reshape(len(vis_idx), -1))
                w_2d = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(te_w[vis_idx].reshape(len(vis_idx), -1))
                vis_df = pd.DataFrame({
                    "z_x": z_2d[:, 0], "z_y": z_2d[:, 1],
                    "w_x": w_2d[:, 0], "w_y": w_2d[:, 1],
                    "pred_label": te_pred[vis_idx], "true_label": te_true[vis_idx],
                })
                out_vis = REPO_ROOT / "results" / "revision_experiments" / "adult_seed42_latent_tsne.csv"
                out_vis.parent.mkdir(parents=True, exist_ok=True)
                vis_df.to_csv(out_vis, index=False)

    out_dir = REPO_ROOT / "results" / "revision_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "disentanglement_probe_per_seed.csv", index=False)
    print("\n=== Disentanglement Probe Summary (Mean across 3 seeds) ===")
    print(df.groupby(["dataset", "space"])[["lin_auc", "lin_bal_acc", "mlp_auc", "mlp_bal_acc", "lin_acc", "majority_acc"]].mean().round(3).to_string())


def evaluate_background_preservation():
    """Compare raw background-attribute change rates between CSVAE (fixed z_0) and StdVAE (full z)."""
    rows = []
    # Check Adult immutable/demographic features (unconstrained run)
    adult_bg = ["sex", "race", "marital.status", "native.country"]
    adult_info = json.loads((REPO_ROOT / "data" / "adult" / "info.json").read_text(encoding="utf-8"))
    for seed in SEEDS:
        orig_path = next(
            p
            for p in (REPO_ROOT / "results" / "ablation_pool" / "runs" / "adult").rglob("original_test_samples.csv")
            if f"seed[{seed}]" in str(p) and "bb[mlp]" not in str(p) and "standard_vae" not in str(p)
        )
        originals = pd.read_csv(orig_path).set_index("id")
        for label, cf_path in [
            ("CSVAE", REPO_ROOT / "results" / "heldout_tables_ablation" / "csvae_transformer" / "adult" / f"seed{seed}" / "cfs.csv"),
            ("StdVAE", REPO_ROOT / "results" / "heldout_tables" / "stdvae" / "adult" / f"seed{seed}" / "cfs.csv"),
        ]:
            cfs = pd.read_csv(cf_path)
            joined = cfs.join(originals, on="id", rsuffix="_orig")
            bg_changes = {}
            for col in adult_bg:
                changed = (joined[col].astype(str) != joined[f"{col}_orig"].astype(str)).mean()
                bg_changes[f"chg_{col}"] = float(changed)
            # Also numerical age change
            age_diff = np.abs(joined["age"].astype(float) - joined["age_orig"].astype(float)).mean()
            bg_changes["age_abs_diff"] = float(age_diff)
            bg_changes["mean_bg_cat_change"] = float(np.mean([bg_changes[f"chg_{c}"] for c in adult_bg]))
            rows.append({"dataset": "adult", "seed": seed, "model": label, **bg_changes})

    df = pd.DataFrame(rows)
    out_dir = REPO_ROOT / "results" / "revision_experiments"
    df.to_csv(out_dir / "background_preservation_adult.csv", index=False)
    print("\n=== Adult Background Attribute Drift (Unconstrained) ===")
    print(df.groupby("model")[["chg_sex", "chg_race", "chg_marital.status", "chg_native.country", "mean_bg_cat_change", "age_abs_diff"]].mean().round(3).to_string())


if __name__ == "__main__":
    evaluate_probes()
    evaluate_background_preservation()
