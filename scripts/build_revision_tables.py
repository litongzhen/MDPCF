"""Build paper-ready tables for the revised MDPCE experiments.

Reads per-run ``evaluation_summary.csv`` files produced by the frozen
``final_main_ablation_e2000`` protocol, aggregates them over seeds 42/43/44,
and emits long-form CSVs plus LaTeX row fragments for the main comparison
table, the valid-CF-yield table, and the representation-learning ablation.

Only runs that match the formal protocol are used:
    run_tag == final_main_ablation_e2000
    black_box_seed == 42
    num_samples == 100 and source_start == 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MAIN_ROOT = Path("results/final_main_ablation_3000/runs")
BASELINE_ROOT = Path("results/final_baselines_multiseed_3000/runs")
DICOFLEX_ROOT = Path("results/final_baselines_train_fitted_v1/runs")
OLD_RESULTS = Path("experiment_results/mean_std.csv")

# DiCE and the CARLA baselines are stored under the multiseed root, whereas the
# paper's DiCoFlex runs were produced by the separately fitted baseline queue.
BASELINE_ROOT_METHODS = {"cchvae", "dice", "revise", "wachter"}
DICOFLEX_ROOT_METHODS = {"dicoflex"}

DATASETS = ["adult", "bank", "default", "gmc", "lending-club"]
DATASET_LABELS = {
    "adult": "Adult",
    "bank": "Bank",
    "default": "Default",
    "gmc": "GMC",
    "lending-club": "Lending Club",
}

MAIN_METHODS = {
    "csvae_transformer": "MDPCE",
    "csvae_mlp": "MLP CSVAE",
    "standard_vae": "Standard VAE",
}
BASELINE_METHODS = {
    "cchvae": "CCHVAE",
    "dice": "DiCE-Random",
    "dicoflex": "DiCoFlex",
    "revise": "ReVISE",
    "wachter": "Wachter",
}
MAIN_ORDER = ["MDPCE", "DiCE-Random", "DiCoFlex", "CCHVAE", "ReVISE", "Wachter"]
ABLATION_ORDER = ["MDPCE", "MLP CSVAE", "Standard VAE"]


def method_label(key: str, proposed: str) -> str:
    if key == proposed:
        return "MDPCE"
    if key == "csvae_mlp":
        return "MLP CSVAE"
    if key == "csvae_transformer":
        return "CSVAE"
    if key == "standard_vae":
        return "Standard VAE"
    return MAIN_METHODS.get(key, key)


def ablation_order(proposed: str) -> list[str]:
    if proposed == "standard_vae":
        return ["MDPCE", "CSVAE", "MLP CSVAE"]
    return ["MDPCE", "MLP CSVAE", "Standard VAE"]

METRICS = [
    "coverage",
    "validity_generated",
    "validity_expected",
    "mean_target_prob",
    "diversity",
    "proximity",
    "lof_log_scale",
    "manifold_dist_1nn",
    "manifold_dist_5nn",
    "isolation_forest_score",
    "isolation_forest_inlier_rate",
]
HIGHER_IS_BETTER = {
    "coverage",
    "validity_generated",
    "validity_expected",
    "mean_target_prob",
    "diversity",
    "isolation_forest_score",
    "isolation_forest_inlier_rate",
}


def load_runs(root: Path, allowed_methods: set[str] | None = None, proposed: str = "csvae_transformer") -> pd.DataFrame:
    rows = []
    if not root.is_dir():
        return pd.DataFrame()
    for summary_path in sorted(root.rglob("evaluation_summary.csv")):
        config_path = summary_path.with_name("config.json")
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            summary = pd.read_csv(summary_path)
        except (OSError, ValueError):
            continue
        if allowed_methods is not None and config.get("method") not in allowed_methods:
            continue
        if len(summary) != 1:
            continue
        if config.get("run_tag") != "final_main_ablation_e2000":
            continue
        if int(config.get("black_box_seed", -1)) != 42:
            continue
        if int(config.get("num_samples", -1)) != 100 or int(config.get("source_start", -1)) != 0:
            continue

        row = {
            "dataset": config.get("dataname"),
            "seed": int(config.get("seed", -1)),
            "method_key": config.get("method"),
            "result_dir": str(summary_path.parent),
        }
        if config.get("method") in BASELINE_METHODS:
            row["method"] = BASELINE_METHODS[config["method"]]
            row["table"] = "main"
            also_main = False
        elif config.get("method") == "mdpcf":
            if config.get("latent_model") == "standard_vae":
                key = "standard_vae"
            elif config.get("csvae_backbone") == "mlp":
                key = "csvae_mlp"
            else:
                key = "csvae_transformer"
            row["method"] = method_label(key, proposed)
            row["table"] = "ablation"
            also_main = key == proposed
        else:
            continue
        for metric in METRICS:
            row[metric] = float(summary.iloc[0][metric]) if metric in summary.columns else float("nan")
        rows.append(row)
        if also_main:
            # The main comparison table also needs the proposed method.
            rows.append({**row, "table": "main"})
    return pd.DataFrame(rows)


def aggregate(per_seed: pd.DataFrame, table: str, proposed: str = "csvae_transformer") -> pd.DataFrame:
    frame = per_seed[per_seed["table"] == table]
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby(["dataset", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        **{metric: (metric, "mean") for metric in METRICS},
        **{f"{metric}_std": (metric, "std") for metric in METRICS},
    )
    order = MAIN_ORDER if table == "main" else ablation_order(proposed)
    grouped["method"] = pd.Categorical(grouped["method"], categories=order, ordered=True)
    grouped["dataset"] = pd.Categorical(grouped["dataset"], categories=DATASETS, ordered=True)
    return grouped.sort_values(["dataset", "method"]).reset_index(drop=True)


def fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "--"
    return f"{value:.{digits}f}"


def bold_best(aggregate_frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Return a copy where the best value per dataset/metric is flagged."""
    frame = aggregate_frame.copy()
    for metric in METRICS:
        if metric not in frame.columns:
            continue
        best = {}
        for dataset, group in frame.groupby("dataset", observed=True):
            values = group[metric].dropna()
            if values.empty:
                continue
            best[dataset] = values.max() if metric in HIGHER_IS_BETTER else values.min()
        frame[f"{metric}_best"] = [
            (not pd.isna(row[metric]))
            and (dataset in best)
            and abs(row[metric] - best[dataset]) < 5e-4
            for dataset, row in zip(frame["dataset"], frame.to_dict("records"))
        ]
    return frame


def cell(row: dict, metric: str) -> str:
    mean = row.get(metric, float("nan"))
    std = row.get(f"{metric}_std", float("nan"))
    if pd.isna(mean):
        return "--"
    text = f"{fmt(mean)} $\\pm$ {fmt(std)}"
    if row.get(f"{metric}_best"):
        text = f"$\\mathbf{{{fmt(mean)}}} \\pm {fmt(std)}$"
    return text


def latex_main_table(frame: pd.DataFrame, metrics: list[str]) -> str:
    lines = []
    current = None
    for row in frame.to_dict("records"):
        dataset = row["dataset"]
        if dataset != current:
            if current is not None:
                lines.append("\\midrule")
            current = dataset
            label = DATASET_LABELS.get(dataset, dataset)
        else:
            label = ""
        cells = " & ".join(cell(row, metric) for metric in metrics)
        lines.append(f"{label} & {row['method']} & {cells} \\\\")
    return "\n".join(lines)


def compare_with_old(new: pd.DataFrame, old_path: Path) -> pd.DataFrame:
    if not old_path.is_file() or new.empty:
        return pd.DataFrame()
    old = pd.read_csv(old_path)
    old = old.rename(columns={"method": "method_key"})
    mapping = {
        "csvae_transformer": "MDPCE",
        "csvae_mlp": "MLP CSVAE",
        "standard_vae": "Standard VAE",
        "dice": "DiCE-Random",
        "dicoflex": "DiCoFlex",
        "cchvae": "CCHVAE",
        "revise": "ReVISE",
        "wachter": "Wachter",
    }
    old["method"] = old["method_key"].map(mapping)
    old = old.dropna(subset=["method"])
    merged = new.merge(
        old[["dataset", "method", "coverage_mean", "diversity_mean", "proximity_mean", "lof_log_scale_mean"]],
        on=["dataset", "method"],
        how="inner",
    )
    merged["diversity_delta"] = merged["diversity"] - merged["diversity_mean"]
    merged["lof_delta"] = merged["lof_log_scale"] - merged["lof_log_scale_mean"]
    merged["proximity_delta"] = merged["proximity"] - merged["proximity_mean"]
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-root", type=Path, default=MAIN_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--dicoflex-root", type=Path, default=DICOFLEX_ROOT)
    parser.add_argument("--old-results", type=Path, default=OLD_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=Path("results/revision_tables"))
    parser.add_argument(
        "--proposed",
        choices=["csvae_transformer", "standard_vae"],
        default="standard_vae",
        help="Latent backbone reported as the proposed MDPCE variant.",
    )
    args = parser.parse_args()

    frames = [
        load_runs(args.main_root, proposed=args.proposed),
        load_runs(args.baseline_root, allowed_methods=BASELINE_ROOT_METHODS),
        load_runs(args.dicoflex_root, allowed_methods=DICOFLEX_ROOT_METHODS),
    ]
    per_seed = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    if per_seed.empty:
        raise SystemExit("No matching evaluation summaries found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.sort_values(["table", "dataset", "method", "seed"]).to_csv(
        args.output_dir / "per_seed.csv", index=False
    )

    main_agg = aggregate(per_seed, "main", args.proposed)
    ablation_agg = aggregate(per_seed, "ablation", args.proposed)
    if not main_agg.empty:
        main_agg.to_csv(args.output_dir / "main_quality_mean_std.csv", index=False)
    if not ablation_agg.empty:
        ablation_agg.to_csv(args.output_dir / "ablation_mean_std.csv", index=False)

    main_metrics = ["coverage", "validity_generated", "diversity", "proximity", "lof_log_scale"]
    if not main_agg.empty:
        main_best = bold_best(main_agg, "main")
        (args.output_dir / "main_quality_rows.tex").write_text(
            latex_main_table(main_best, main_metrics) + "\n", encoding="utf-8"
        )

    if not ablation_agg.empty:
        ablation_best = bold_best(ablation_agg, "ablation")
        ablation_metrics = [
            "coverage",
            "validity_generated",
            "mean_target_prob",
            "diversity",
            "proximity",
            "lof_log_scale",
        ]
        (args.output_dir / "ablation_rows.tex").write_text(
            latex_main_table(ablation_best, ablation_metrics) + "\n", encoding="utf-8"
        )

    comparison = compare_with_old(main_agg, args.old_results)
    if not comparison.empty:
        comparison.to_csv(args.output_dir / "comparison_vs_old.csv", index=False)

    print(f"Per-seed rows: {len(per_seed)}")
    print(f"Main rows: {len(main_agg)}  Ablation rows: {len(ablation_agg)}")
    if not comparison.empty:
        for method in MAIN_ORDER:
            subset = comparison[comparison["method"] == method]
            if subset.empty:
                continue
            print(
                f"{method:12s} diversity {subset['diversity_delta'].mean():+.3f}  "
                f"LOF {subset['lof_delta'].mean():+.3f}  "
                f"proximity {subset['proximity_delta'].mean():+.3f}"
            )
    print(f"Wrote tables to {args.output_dir}")


if __name__ == "__main__":
    main()
