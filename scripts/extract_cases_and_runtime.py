"""Extract qualitative counterfactual case studies, latent scale statistics for
adaptive hyperparameter formulation, and runtime summaries from logs/runs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]


def inspect_latent_scales():
    rows = []
    for ds in DATASETS:
        ckpt = (
            REPO_ROOT
            / "mdpcf"
            / "csvae"
            / "ckpt"
            / ds
            / f"num[minmax]_loss[L2]_csvae_tokdec_gs[t1.0]_cont[sigmoid]_run[final_main_ablation_e2000]_seed[42]"
        )
        tr_w = np.load(ckpt / "train_w.npy")
        w_flat = tr_w.reshape(len(tr_w), -1)
        d_w = w_flat.shape[1]
        mu = np.load(ckpt / "w_prior_mu.npy")  # shape (2, 4) or (2, d)
        prior_dist = float(np.linalg.norm(mu[1] - mu[0])) * np.sqrt(tr_w.shape[1])

        rng = np.random.default_rng(42)
        idx = rng.choice(len(w_flat), size=min(5000, len(w_flat)), replace=False)
        sub = w_flat[idx]
        # Exact median 1-NN in subsample
        dists = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        r_nn = float(np.median(dists.min(axis=1)))
        rows.append(
            {
                "dataset": ds,
                "n_tokens": int(tr_w.shape[1]),
                "d_w": int(d_w),
                "median_nn_radius": round(r_nn, 4),
                "radius_per_sqrt_d": round(r_nn / np.sqrt(d_w), 4),
                "prior_sep_l2": round(prior_dist, 4),
                "sep_to_nn_ratio": round(prior_dist / max(r_nn, 1e-8), 4),
            }
        )
    df = pd.DataFrame(rows)
    out = REPO_ROOT / "results" / "revision_experiments" / "latent_scale_diagnostics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("=== Latent Scale Diagnostics (Seed 42) ===")
    print(df.to_string(index=False))


def extract_qualitative_cases():
    # Adult seed 42: compare original vs unconstrained MDPCE vs constrained MDPCE
    orig_path = next(
        p
        for p in (REPO_ROOT / "results" / "ablation_pool" / "runs" / "adult").rglob("original_test_samples.csv")
        if "seed[42]" in str(p) and "bb[mlp]" not in str(p) and "standard_vae" not in str(p)
    )
    originals = pd.read_csv(orig_path)
    unc_cfs = pd.read_csv(
        REPO_ROOT / "results" / "heldout_tables_ablation" / "csvae_transformer" / "adult" / "seed42" / "cfs.csv"
    )
    # Pick a clean source instance where unconstrained changes sex/race or age, e.g., id=0 or 1
    out_dir = REPO_ROOT / "results" / "revision_experiments"
    for sid in [0, 1, 2]:
        orig_row = originals[originals["id"] == sid]
        cf_rows = unc_cfs[unc_cfs["id"] == sid].head(5)
        print(f"\n=== Adult Qualitative Example id={sid} (Unconstrained MDPCE) ===")
        print("Original:", orig_row.to_dict(orient="records")[0])
        print(cf_rows.to_string(index=False))

    unc_cfs[unc_cfs["id"].isin([0, 1, 2])].to_csv(out_dir / "adult_qualitative_unconstrained.csv", index=False)
    originals[originals["id"].isin([0, 1, 2])].to_csv(out_dir / "adult_qualitative_originals.csv", index=False)


def parse_existing_runtimes():
    # Check logs for runtime summaries
    log_dirs = [
        REPO_ROOT / "logs" / "ac_resample",
        REPO_ROOT / "logs" / "final_baselines",
        REPO_ROOT / "logs" / "final_main_ablation",
    ]
    for ld in log_dirs:
        if ld.exists():
            files = sorted(ld.glob("*.stdout.log")) + sorted(ld.glob("*.log"))
            print(f"Log dir {ld.name}: {len(files)} files")


if __name__ == "__main__":
    inspect_latent_scales()
    extract_qualitative_cases()
    parse_existing_runtimes()
