"""Compare methods at a common source cohort, output count, and selector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_selector_ablation_revision import (
    DATASETS,
    fast_dpp_select,
    fit_dataset_models,
    vectorized_gower_pair_and_orig,
)
from mdpcf.sample import compute_counterfactual_set_diversity, encode_raw_features_for_black_box


SEEDS = (42, 43, 44)
OUTPUT_COUNT = 10
METHOD_ROOTS = {
    "MDPCE": ROOT / "results" / "ablation_pool" / "runs",
    "DiCoFlex": ROOT / "results" / "rev_fair_pool" / "dicoflex_50",
    "DiCE-Random": ROOT / "results" / "rev_fair_pool" / "dice_50",
}
OUTPUT_DIR = ROOT / "experiment_results" / "revision"


def method_run(dataset: str, seed: int, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = METHOD_ROOTS[method] / dataset
    if method == "MDPCE":
        pools = [
            path
            for path in base.rglob("candidate_pool")
            if f"seed[{seed}]" in str(path)
            and "bb[mlp]" not in str(path)
            and "standard_vae" not in str(path)
        ]
        if len(pools) != 1:
            raise FileNotFoundError(f"Expected one MDPCE candidate pool for {dataset}, seed {seed}, found {len(pools)}")
        pool_dir = pools[0]
        candidate_files = sorted(pool_dir.glob("*.csv"), key=lambda path: int(path.stem))
        candidates = pd.concat((pd.read_csv(path) for path in candidate_files), ignore_index=True)
        originals = pd.read_csv(pool_dir.parent / "original_test_samples.csv")
    else:
        seed_root = METHOD_ROOTS[method] / f"seed[{seed}]" / dataset
        matches = list(seed_root.rglob("cfs.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one {method} pool for {dataset}, seed {seed}, found {len(matches)}")
        run_dir = matches[0].parent
        candidates = pd.read_csv(matches[0])
        originals = pd.read_csv(run_dir / "original_test_samples.csv")

    candidates = candidates.loc[candidates["target_prob"].astype(float) > 0.5].copy()
    originals["id"] = originals["id"].astype(int)
    candidates["id"] = candidates["id"].astype(int)
    return candidates, originals


def select_common_sets(
    dataset: str,
    seed: int,
    models: dict[str, object],
    reference_sources: pd.DataFrame | None,
    lof_weight: float,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    method_candidates = {}
    original_frames = {}
    for method in METHOD_ROOTS:
        method_candidates[method], original_frames[method] = method_run(dataset, seed, method)

    originals_by_method = {
        method: frame.set_index("id", verify_integrity=True).sort_index()
        for method, frame in original_frames.items()
    }
    feature_names = models["feature_names"]
    sources = originals_by_method["MDPCE"][feature_names]
    if len(sources) != 100:
        raise ValueError(f"Expected 100 original queries for {dataset}, seed {seed}")
    for method, originals in originals_by_method.items():
        pd.testing.assert_frame_equal(
            sources, originals[feature_names], check_dtype=False, rtol=1e-6, atol=1e-7,
            obj=f"{dataset} seed {seed} source queries for {method}",
        )
    if reference_sources is not None:
        pd.testing.assert_frame_equal(
            reference_sources, sources, check_dtype=False, rtol=1e-6, atol=1e-7,
            obj=f"{dataset} seed {seed} source queries across seeds",
        )
    valid_counts = {
        method: frame.groupby("id").size().to_dict()
        for method, frame in method_candidates.items()
    }
    common_ids = sorted(
        source_id for source_id in sources.index
        if all(valid_counts[method].get(source_id, 0) >= OUTPUT_COUNT for method in METHOD_ROOTS)
    )
    if not common_ids:
        raise ValueError(f"No common sources with ten valid candidates for {dataset}, seed {seed}")

    rows = []
    for method, candidates in method_candidates.items():
        rows_method = []
        selected_sources = []
        pools_by_id = candidates.groupby("id")
        for source_id in common_ids:
            factual = originals_by_method[method].loc[source_id]
            pool = pools_by_id.get_group(source_id)
            distances, proximity = vectorized_gower_pair_and_orig(
                pool,
                factual,
                models["feature_names"],
                models["num_cols"],
                models["cat_cols"],
                models["info"],
            )
            encoded = encode_raw_features_for_black_box(pool, models["info"])
            lof_a_scores = -models["lof_a"].score_samples(encoded) if lof_weight else None
            selected = fast_dpp_select(
                distances,
                proximity,
                pool["target_prob"].to_numpy(dtype=float),
                lof_a_scores,
                total_CFs=OUTPUT_COUNT,
                mode="dpp",
                pw=lof_weight,
            )
            result = pool.iloc[selected]
            selected_sources.append(result)
            rows_method.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "source_id": source_id,
                    "method": method,
                    "valid_candidate_count": len(pool),
                    "selected_count": len(result),
                    "diversity": compute_counterfactual_set_diversity(result, models["info"]),
                    "proximity": float(proximity[selected].mean()),
                    "lof_holdout": float((-models["lof_b"].score_samples(
                        encoded[selected]
                    )).mean()),
                }
            )
        selected_all = pd.concat(selected_sources, ignore_index=True)
        transformed_nn = models["nn_prep"].transform(selected_all[models["feature_names"]])
        if hasattr(transformed_nn, "toarray"):
            transformed_nn = transformed_nn.toarray()
        if models["has_cat"]:
            transformed_nn[:, models["n_num"]:] *= 0.5
        nearest_distances, _ = models["nn_model"].kneighbors(transformed_nn)
        inlier_features = models["if_prep"].transform(selected_all[models["feature_names"]])
        if hasattr(inlier_features, "toarray"):
            inlier_features = inlier_features.toarray()
        inlier = models["if_model"].decision_function(inlier_features) >= 0.0
        per_source_nn = nearest_distances[:, 0] / max(len(models["feature_names"]), 1)
        selected_source_ids = selected_all["id"].to_numpy()
        for row in rows_method:
            source_mask = selected_source_ids == row["source_id"]
            row["one_nn"] = float(per_source_nn[source_mask].mean())
            row["if_inlier"] = float(inlier[source_mask].mean())
            row["common_source_count"] = len(common_ids)
            row["source_cohort_coverage"] = len(common_ids) / len(sources)
        rows.extend(rows_method)
    return rows, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", choices=("lof-dpp", "dpp-only"), default="lof-dpp")
    args = parser.parse_args()
    lof_weight = 4.0 if args.selector == "lof-dpp" else 0.0
    output_stem = "common_yield_selector" if lof_weight else "common_yield_dpp_only"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for dataset in DATASETS:
        models = fit_dataset_models(dataset)
        reference_sources = None
        for seed in SEEDS:
            print(f"Evaluating {dataset}, seed {seed}", flush=True)
            rows, reference_sources = select_common_sets(
                dataset, seed, models, reference_sources, lof_weight,
            )
            all_rows.extend(rows)

    per_source = pd.DataFrame(all_rows)
    per_source_path = OUTPUT_DIR / f"{output_stem}_per_source.csv"
    per_source.to_csv(per_source_path, index=False)

    metrics = [
        "common_source_count",
        "source_cohort_coverage",
        "diversity",
        "proximity",
        "lof_holdout",
        "one_nn",
        "if_inlier",
    ]
    by_seed = (
        per_source.groupby(["dataset", "method", "seed"], as_index=False)[metrics]
        .mean()
    )
    by_seed["selected_count"] = OUTPUT_COUNT
    by_seed_path = OUTPUT_DIR / f"{output_stem}_per_seed.csv"
    by_seed.to_csv(by_seed_path, index=False)

    summary_rows = []
    for (dataset, method), group in by_seed.groupby(["dataset", "method"]):
        row = {"dataset": dataset, "method": method}
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_seed_sd"] = group[metric].std(ddof=1)
        row["selected_count_per_source"] = OUTPUT_COUNT
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / f"{output_stem}_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(float_format=lambda value: f"{value:.3f}"))
    print(f"Saved {per_source_path}")
    print(f"Saved {by_seed_path}")
    print(f"Saved {summary_path}")

    paired_rows = []
    rng = np.random.default_rng(20261208)
    paired_metrics = ["diversity", "proximity", "lof_holdout", "one_nn", "if_inlier"]
    for dataset in DATASETS:
        source_means = per_source.loc[per_source["dataset"] == dataset].pivot_table(
            index="source_id",
            columns="method",
            values=paired_metrics,
            aggfunc="mean",
        )
        for method in ("DiCoFlex", "DiCE-Random"):
            for metric in paired_metrics:
                paired = source_means[metric][["MDPCE", method]].dropna()
                deltas = (paired["MDPCE"] - paired[method]).to_numpy()
                if len(deltas) == 0:
                    continue
                samples = rng.integers(0, len(deltas), size=(10000, len(deltas)))
                bootstrap_means = deltas[samples].mean(axis=1)
                paired_rows.append({
                    "dataset": dataset,
                    "method": method,
                    "metric": metric,
                    "paired_source_count": len(deltas),
                    "mean_difference_mdpce_minus_comparator": float(deltas.mean()),
                    "cluster_bootstrap_ci95_low": float(np.quantile(bootstrap_means, 0.025)),
                    "cluster_bootstrap_ci95_high": float(np.quantile(bootstrap_means, 0.975)),
                })
    paired_path = OUTPUT_DIR / f"{output_stem}_paired_ci.csv"
    pd.DataFrame(paired_rows).to_csv(paired_path, index=False)
    print(f"Saved {paired_path}")


if __name__ == "__main__":
    main()
