"""Synchronize experiment_results/ CSVs with the unified Split-A/B ablation_pool source of truth.

Fixes the historical StdVAE vs MDPCE label mismatch in experiment_results/heldout_lof_per_seed.csv,
aligns independent_plausibility_per_seed.csv, per_seed.csv, mean_std.csv, and Table 5-8 CSVs,
and copies verified revision summary CSVs into experiment_results/revision/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiment_results"
REV_IN = REPO_ROOT / "results" / "revision_experiments"
REV_OUT = EXP_DIR / "revision"

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
DS_DISP = {
    "adult": "Adult",
    "bank": "Bank",
    "default": "Default",
    "gmc": "GMC",
    "lending-club": "Lending Club",
}
MAIN_METHOD_MAP = {
    "CSVAE": "MDPCE",
    "DiCE": "DiCE-Random",
    "DiCoFlex": "DiCoFlex",
    "CCHVAE": "CCHVAE",
    "ReVISE": "ReVISE",
    "Wachter": "Wachter",
}
SINGLE_METHODS = {"CCHVAE", "ReVISE", "Wachter"}


def fmt_mean_std(vals: pd.Series) -> str:
    arr = vals.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return "--"
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return f"{mean:.3f} ± {std:.3f}"


def load_unified_per_seed() -> pd.DataFrame:
    frames = []
    for ds in DATASETS:
        df_abl = pd.read_csv(REPO_ROOT / "results" / "heldout_tables_ablation" / f"{ds}_metrics.csv")
        df_std = pd.read_csv(REPO_ROOT / "results" / "heldout_tables" / f"{ds}_metrics.csv")
        std_rows = df_std[df_std["method"] == "MDPCE-LOF-A"].copy()
        std_rows["method"] = "StdVAE"
        sub = pd.concat([df_abl, std_rows], ignore_index=True)
        sub["dataset"] = ds
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def main():
    df = load_unified_per_seed()

    # 1) heldout_lof_per_seed.csv (main 6 methods + ablation variants clearly labeled)
    keep_methods = {
        "CSVAE": "MDPCE",
        "DiCE": "DiCE-Random",
        "DiCoFlex": "DiCoFlex",
        "CCHVAE": "CCHVAE",
        "ReVISE": "ReVISE",
        "Wachter": "Wachter",
    }
    lof_main = df[df["method"].isin(keep_methods)].copy()
    lof_main["method"] = lof_main["method"].map(keep_methods)
    lof_main = lof_main[["dataset", "method", "seed", "lof_b_mean", "n_cf"]].rename(
        columns={"lof_b_mean": "lof_holdout"}
    )
    lof_main.to_csv(EXP_DIR / "heldout_lof_per_seed.csv", index=False)

    # 2) independent_plausibility_per_seed.csv (with sparsity included cleanly)
    ip_main = df[df["method"].isin(keep_methods)].copy()
    ip_main["method"] = ip_main["method"].map(keep_methods)
    ip_main = ip_main[
        ["dataset", "method", "seed", "manifold_dist_1nn", "isolation_forest_inlier_rate", "sparsity"]
    ].rename(
        columns={
            "manifold_dist_1nn": "1nn",
            "isolation_forest_inlier_rate": "inlier",
        }
    )
    ip_main.to_csv(EXP_DIR / "independent_plausibility_per_seed.csv", index=False)

    # 3) unified all_methods.csv, per_seed.csv, mean_std.csv, metric_counts.csv, and main_ablations/*
    rep_map = {**keep_methods, "StdVAE": "StdVAE", "MLP CSVAE": "MLP CSVAE"}
    internal_map = {
        "CSVAE": "csvae_transformer",
        "MLP CSVAE": "csvae_mlp",
        "StdVAE": "standard_vae",
        "DiCE": "dice",
        "DiCoFlex": "dicoflex",
        "CCHVAE": "cchvae",
        "ReVISE": "revise",
        "Wachter": "wachter",
    }
    all_runs = df[df["method"].isin(rep_map)].copy()
    all_runs["method_label"] = all_runs["method"].map(rep_map)
    all_runs["internal_method"] = all_runs["method"].map(internal_map)
    all_runs["black_box_seed"] = 42
    all_runs["lof_log_scale"] = all_runs["lof_b_mean"]
    cols_keep = [
        "dataset", "method_label", "seed", "coverage", "validity_generated", "validity_expected",
        "mean_target_prob", "diversity", "proximity", "sparsity", "lof_b_mean",
        "manifold_dist_1nn", "isolation_forest_inlier_rate", "n_cf",
    ]
    all_runs[cols_keep].rename(columns={"method_label": "method", "lof_b_mean": "lof_holdout"}).to_csv(
        EXP_DIR / "all_methods.csv", index=False
    )

    per_seed_cols = [
        "dataset", "internal_method", "seed", "black_box_seed", "coverage",
        "validity_generated", "validity_expected", "mean_target_prob",
        "diversity", "proximity", "lof_log_scale",
    ]
    per_seed_df = all_runs[per_seed_cols].rename(columns={"internal_method": "method"})
    per_seed_df.to_csv(EXP_DIR / "per_seed.csv", index=False)

    stat_cols = ["coverage", "validity_generated", "validity_expected", "mean_target_prob", "diversity", "proximity", "lof_log_scale"]
    ms_rows, mc_rows = [], []
    for (ds_key, m_key), g in per_seed_df.groupby(["dataset", "method"], sort=False):
        ms_row = {"dataset": ds_key, "method": m_key}
        mc_row = {"dataset": ds_key, "method": m_key}
        for c in stat_cols:
            vals = g[c].dropna().to_numpy(dtype=float)
            mc_row[f"{c}_count"] = int(len(vals))
            ms_row[f"{c}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            ms_row[f"{c}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
        ms_rows.append(ms_row)
        mc_rows.append(mc_row)
    pd.DataFrame(ms_rows).to_csv(EXP_DIR / "mean_std.csv", index=False)
    pd.DataFrame(mc_rows).to_csv(EXP_DIR / "metric_counts.csv", index=False)

    # Also update experiment_results/main_ablations/* from unified Split-A/B source
    abl_dir = EXP_DIR / "main_ablations"
    abl_dir.mkdir(parents=True, exist_ok=True)
    abl_variants = {"csvae_transformer", "csvae_mlp", "standard_vae"}
    abl_ps = per_seed_df[per_seed_df["method"].isin(abl_variants)].rename(columns={"method": "variant"}).copy()
    abl_ps.to_csv(abl_dir / "per_seed.csv", index=False)
    abl_ms = pd.DataFrame([r for r in ms_rows if r["method"] in abl_variants]).rename(columns={"method": "variant"})
    abl_ms.insert(2, "n_seeds", 3)
    abl_ms.to_csv(abl_dir / "mean_std.csv", index=False)

    # 4) Rebuild Table 5, 6 (with Mean +/- SD and Sparsity), 7, 8 CSVs directly from unified data
    t5_rows, t6_rows, t7_rows, t8_rows = [], [], [], []
    method_order = ["MDPCE", "DiCE-Random", "DiCoFlex", "CCHVAE", "ReVISE", "Wachter"]
    for ds in DATASETS:
        sub = all_runs[all_runs["dataset"] == ds]
        disp = DS_DISP[ds]
        t7_entry = {"Dataset": disp}
        for m in method_order:
            msub = sub[sub["method_label"] == m]
            t5_rows.append({
                "Dataset": disp,
                "Method": m,
                "Coverage ↑": fmt_mean_std(msub["coverage"]),
                "Validity ↑": fmt_mean_std(msub["validity_generated"]),
                "Diversity ↑": "--" if m in SINGLE_METHODS else fmt_mean_std(msub["diversity"]),
                "Proximity ↓": fmt_mean_std(msub["proximity"]),
                "LOF (held-out) ↓": fmt_mean_std(msub["lof_b_mean"]),
            })
            t6_rows.append({
                "Dataset": disp,
                "Method": m,
                "1-NN mean ↓": fmt_mean_std(msub["manifold_dist_1nn"]),
                "IF inlier ↑": fmt_mean_std(msub["isolation_forest_inlier_rate"]),
                "Sparsity ↓": fmt_mean_std(msub["sparsity"]),
            })
            t7_entry[m] = fmt_mean_std(msub["validity_expected"]).replace(" ± ", "±")
        t7_rows.append(t7_entry)

        for abl_m, abl_disp in [("MDPCE", "CSVAE (MDPCE)"), ("StdVAE", "StdVAE"), ("MLP CSVAE", "MLP CSVAE")]:
            asub = sub[sub["method_label"] == abl_m]
            t8_rows.append({
                "Dataset": disp,
                "Representation": abl_disp,
                "Coverage ↑": fmt_mean_std(asub["coverage"]),
                "Diversity ↑": fmt_mean_std(asub["diversity"]),
                "Proximity ↓": fmt_mean_std(asub["proximity"]),
                "LOF held-out ↓": fmt_mean_std(asub["lof_b_mean"]),
            })

    pd.DataFrame(t5_rows).to_csv(EXP_DIR / "table5_main_benchmark.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(t6_rows).to_csv(EXP_DIR / "table6_independent_plausibility.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(t7_rows)[["Dataset", "CCHVAE", "DiCE-Random", "DiCoFlex", "MDPCE", "ReVISE", "Wachter"]].to_csv(
        EXP_DIR / "table7_valid_cf_yield.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(t8_rows).to_csv(EXP_DIR / "table8_backbone_ablations.csv", index=False, encoding="utf-8-sig")

    # 5) Copy revision CSVs if present
    REV_OUT.mkdir(parents=True, exist_ok=True)
    if REV_IN.exists():
        for csv_path in REV_IN.glob("*.csv"):
            if csv_path.name == "heldout_significance_csva.csv":
                # The legacy export paired rows by position instead of source ID and seed.
                continue
            shutil.copy2(csv_path, REV_OUT / csv_path.name)

    # 6) Update experiment_results/results.md cleanly
    def df_to_md(frame: pd.DataFrame) -> str:
        hdr = "| " + " | ".join(frame.columns.astype(str)) + " |"
        sep = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
        body = ["| " + " | ".join(str(x) for x in row) + " |" for row in frame.to_numpy()]
        return "\n".join([hdr, sep] + body)

    md_sections = [
        "# MDPCE Official & Revision Experiment Results (Unified Split-A/B Protocol)",
        "",
        "All tables below are generated directly from the unified `results/heldout_tables_ablation/` (CSVAE, MLP CSVAE, and aligned baselines), `results/heldout_tables/` (StdVAE), and `results/revision_experiments/` artifacts using identical 100-source cohorts, fixed black-box seed 42, and seeds 42/43/44.",
        "",
        "## Table 5: Main Benchmark Comparison",
        "",
        df_to_md(pd.DataFrame(t5_rows)),
        "",
        "## Table 6: Independent Plausibility & Feature Sparsity (Mean ± SD)",
        "",
        df_to_md(pd.DataFrame(t6_rows)),
        "",
        "## Table 7: Valid-CF Yield (K=10)",
        "",
        df_to_md(pd.DataFrame(t7_rows)[["Dataset", "CCHVAE", "DiCE-Random", "DiCoFlex", "MDPCE", "ReVISE", "Wachter"]]),
        "",
        "## Table 8: Backbone & Representation Ablation",
        "",
        df_to_md(pd.DataFrame(t8_rows)),
        "",
        "## Additional Revision Experiments (`experiment_results/revision/`)",
        "",
        "- `fair_pool_baselines_per_seed.csv`: Equal-pool (M=50) DiCoFlex & DiCE-Random + Split-A LOF-DPP comparison.",
        "- `common_yield_selector_*.csv` and `common_yield_dpp_only_*.csv`: Common-source, common-output-count comparisons using shared LOF-DPP and shared DPP-only. The files ending in `_paired_ci.csv` report source-level bootstrap intervals for paired differences.",
        "- `selector_ablation_summary.csv` & `selector_ablation_per_seed.csv`: Non-LOF selectors (GMM-DPP, IF-DPP, kNN-DPP, DPP-only, Top-K, Random).",
        "- `disentanglement_probe_per_seed.csv` & `background_preservation_adult.csv`: Linear/MLP probes (z vs w) and Adult demographic drift.",
        "- `adult_constrained_per_seed.csv`: Actionability-constrained Adult MDPCE (`enforce_constraints=True`, 0.000 immutable violations).",
        "- `latent_scale_diagnostics.csv` & `gamma_alpha_sensitivity_probe.csv`: Adaptive scaling diagnostics and sensitivity sweep.",
        "- `bank_duration_3000_*.csv` and `bank_duration_classifier_metrics.csv`: Matched ten-query Bank sensitivity pilot and classifier metrics with and without call duration.",
        "- `runtime_from_logs.csv` & `baseline_queue_runtimes.csv`: Wall-clock execution times per 100 test queries.",
    ]
    if (REV_OUT / "init_ablation_summary.csv").is_file():
        md_sections.append("- `init_ablation_summary.csv` & `init_ablation_per_seed.csv`: Initialization strategy ablation (`dispersed`, `identical`, `gaussian_noise`, `random_unit`).")

    (EXP_DIR / "results.md").write_text("\n".join(md_sections) + "\n", encoding="utf-8")

    print("[OK] Synchronized experiment_results CSVs and results.md from unified Split-A/B source of truth.")
    print(pd.DataFrame(t6_rows).to_string(index=False))


if __name__ == "__main__":
    main()
