import numpy as np
import pandas as pd

from mdpcf.sample import _selection_mixed_distance, select_diverse_counterfactual_subset
from scripts.run_selector_ablation_revision import fast_dpp_select, vectorized_gower_pair_and_orig


def test_vectorized_gower_matches_reference_with_float_encoded_int_categoricals():
    info = {
        "idx_name_mapping": {"0": "num_feat", "1": "cat_int", "2": "cat_str"},
        "num_col_idx": [0],
        "cat_col_idx": [1, 2],
        "num_min": {"num_feat": 0.0},
        "num_max": {"num_feat": 100.0},
    }
    pool = pd.DataFrame(
        {
            "num_feat": [10.0, 25.0, 40.0, 60.0, 85.0, 15.0],
            "cat_int": np.array([2, 0, 2, 1, 2, 0], dtype=np.int64),
            "cat_str": ["a", "b", "a", "b", "c", "a"],
            "target_prob": [0.7, 0.85, 0.9, 0.6, 0.75, 0.88],
        }
    )
    latents = pd.DataFrame({"z_0": np.linspace(-1.0, 1.0, len(pool))})
    # pandas iterrows on numeric/mixed series commonly turns integer categoricals into float64
    orig_row = pd.Series({"num_feat": 20.0, "cat_int": np.float64(2.0), "cat_str": "a"})

    feature_names = ["num_feat", "cat_int", "cat_str"]
    dist_mat, prox_orig = vectorized_gower_pair_and_orig(
        pool, orig_row, feature_names, {"num_feat"}, {"cat_int", "cat_str"}, info
    )

    ref_prox = np.array(
        [
            _selection_mixed_distance(
                pool.iloc[i], orig_row, feature_names, {"num_feat"}, {"cat_int", "cat_str"}, info
            )
            for i in range(len(pool))
        ]
    )
    np.testing.assert_allclose(prox_orig, ref_prox, atol=1e-12)

    plaus = np.array([1.2, 1.5, 1.1, 2.0, 1.3, 1.4])
    idx = fast_dpp_select(dist_mat, prox_orig, pool["target_prob"].to_numpy(), plaus, total_CFs=3, mode="dpp", pw=4.0)
    ref_cfs, _, _ = select_diverse_counterfactual_subset(
        pool,
        latents,
        pool["target_prob"].to_numpy(),
        info,
        total_CFs=3,
        selection_metric="plaus_dpp",
        candidate_plausibility_scores=plaus,
        original_row=orig_row,
        proximity_weight=0.5,
        confidence_weight=0.5,
        plausibility_weight=4.0,
    )
    np.testing.assert_allclose(pool.iloc[idx]["num_feat"].to_numpy(), ref_cfs["num_feat"].to_numpy())
