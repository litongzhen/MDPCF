import sys, os, json
from pathlib import Path
import pandas as pd
import numpy as np

repo_dir = Path(__file__).resolve().parents[1]
os.chdir(str(repo_dir))
sys.path.insert(0, str(repo_dir))

from evaluation_framework.evaluate import compute_manifold_distance_metrics, compute_isolation_forest_metrics
from mdpcf.sample import encode_raw_features_for_black_box, select_diverse_counterfactual_subset
from scripts.heldout_lof_eval import split_lofs

datasets = ['adult', 'bank', 'default', 'gmc', 'lending-club']
seeds = [42, 43, 44]

results = []

for dataset in datasets:
    data_dir = repo_dir / 'data' / dataset
    info = json.loads((data_dir / 'info.json').read_text(encoding='utf-8'))
    train_df = pd.read_csv(data_dir / 'train.csv')
    _, lof_a, _ = split_lofs(dataset)

    for seed in seeds:
        # 1. MDPCE (unified ablation_pool with Split-A LOF-DPP selection)
        mdpce_dir = repo_dir / 'results' / 'ablation_pool' / 'runs' / dataset / 'MDPCF'
        mdpce_pools = [
            p for p in mdpce_dir.rglob('candidate_pool')
            if f'seed[{seed}]' in str(p) and 'bb[mlp]' not in str(p) and 'standard_vae' not in str(p)
        ]
        if mdpce_pools:
            run_dir = mdpce_pools[0].parent
            originals = pd.read_csv(run_dir / 'original_test_samples.csv')
            originals_by_id = {int(r['id']): r for _, r in originals.iterrows()}
            sel_frames = []
            for pp in sorted(mdpce_pools[0].glob('*.csv'), key=lambda p: int(p.stem)):
                pool = pd.read_csv(pp)
                if pool.empty:
                    continue
                scores = -lof_a.score_samples(encode_raw_features_for_black_box(pool, info))
                latents = pool[[c for c in pool.columns if c.startswith('z_')]]
                chosen, _, _ = select_diverse_counterfactual_subset(
                    pool, latents, pool['target_prob'].to_numpy(), info, 10,
                    selection_metric='plaus_dpp', candidate_plausibility_scores=scores,
                    original_row=originals_by_id[int(pool['id'].iloc[0])],
                    proximity_weight=0.5, confidence_weight=0.5, plausibility_weight=4.0,
                )
                sel_frames.append(chosen)
            valid_cfs = pd.concat(sel_frames, ignore_index=True)
            m_metrics = compute_manifold_distance_metrics(valid_cfs, train_df, info)
            if_metrics = compute_isolation_forest_metrics(valid_cfs, train_df, info)
            results.append({
                'dataset': dataset, 'method': 'MDPCE', 'seed': seed,
                '1nn': m_metrics['manifold_dist_1nn'], 'inlier': if_metrics['if_inlier_rate']
            })

        # 2. DiCoFlex
        dicoflex_dir = repo_dir / 'results' / 'final_baselines_train_fitted_v1' / 'runs' / f'seed[{seed}]' / dataset / 'DiCoFlex'
        dicoflex_cfs = list(dicoflex_dir.rglob('cfs.csv'))
        if dicoflex_cfs:
            cfs = pd.read_csv(dicoflex_cfs[0])
            valid_cfs = cfs[cfs['target_prob'] >= 0.5] if 'target_prob' in cfs.columns else cfs
            m_metrics = compute_manifold_distance_metrics(valid_cfs, train_df, info)
            if_metrics = compute_isolation_forest_metrics(valid_cfs, train_df, info)
            results.append({
                'dataset': dataset, 'method': 'DiCoFlex', 'seed': seed,
                '1nn': m_metrics['manifold_dist_1nn'], 'inlier': if_metrics['if_inlier_rate']
            })

        # 3. CCHVAE, Wachter, DiCE, Revise
        baseline_root = repo_dir / 'results' / 'final_baselines_multiseed_3000' / 'runs' / f'seed[{seed}]' / dataset
        for b_name, b_label in [('CCHVAE', 'CCHVAE'), ('Wachter', 'Wachter'), ('DiCE', 'DiCE-Random'), ('Revise', 'ReVISE')]:
            b_dir = baseline_root / b_name
            b_cfs = list(b_dir.rglob('cfs.csv'))
            if b_cfs:
                cfs = pd.read_csv(b_cfs[0])
                valid_cfs = cfs[cfs['target_prob'] >= 0.5] if 'target_prob' in cfs.columns else cfs
                m_metrics = compute_manifold_distance_metrics(valid_cfs, train_df, info)
                if_metrics = compute_isolation_forest_metrics(valid_cfs, train_df, info)
                results.append({
                    'dataset': dataset, 'method': b_label, 'seed': seed,
                    '1nn': m_metrics['manifold_dist_1nn'], 'inlier': if_metrics['if_inlier_rate']
                })

df = pd.DataFrame(results)
df.to_csv(repo_dir / 'results' / 'independent_plausibility_all6.csv', index=False)
agg = df.groupby(['dataset', 'method'])[['1nn', 'inlier']].mean().reset_index()
print(agg.to_string())
