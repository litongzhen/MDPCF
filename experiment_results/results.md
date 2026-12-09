# MDPCE Official & Revision Experiment Results (Unified Split-A/B Protocol)

All tables below are generated directly from the unified `results/heldout_tables_ablation/` (CSVAE, MLP CSVAE, and aligned baselines), `results/heldout_tables/` (StdVAE), and `results/revision_experiments/` artifacts using identical 100-source cohorts, fixed black-box seed 42, and seeds 42/43/44.

## Table 5: Main Benchmark Comparison

| Dataset | Method | Coverage ↑ | Validity ↑ | Diversity ↑ | Proximity ↓ | LOF (held-out) ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Adult | MDPCE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.394 ± 0.026 | 0.434 ± 0.045 | 1.581 ± 0.110 |
| Adult | DiCE-Random | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.103 ± 0.003 | 0.095 ± 0.002 | 1.879 ± 0.025 |
| Adult | DiCoFlex | 0.800 ± 0.104 | 1.000 ± 0.000 | 0.163 ± 0.004 | 0.221 ± 0.002 | 1.703 ± 0.038 |
| Adult | CCHVAE | 0.737 ± 0.047 | 1.000 ± 0.000 | -- | 0.195 ± 0.004 | 2.016 ± 0.225 |
| Adult | ReVISE | 0.817 ± 0.091 | 1.000 ± 0.000 | -- | 0.192 ± 0.016 | 2.009 ± 0.259 |
| Adult | Wachter | 1.000 ± 0.000 | 1.000 ± 0.000 | -- | 0.063 ± 0.000 | 1.786 ± 0.000 |
| Bank | MDPCE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.303 ± 0.087 | 0.334 ± 0.071 | 1.408 ± 0.038 |
| Bank | DiCE-Random | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.065 ± 0.001 | 0.071 ± 0.001 | 1.516 ± 0.008 |
| Bank | DiCoFlex | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.215 ± 0.006 | 0.280 ± 0.002 | 1.862 ± 0.077 |
| Bank | CCHVAE | 0.837 ± 0.042 | 1.000 ± 0.000 | -- | 0.180 ± 0.006 | 1.821 ± 0.168 |
| Bank | ReVISE | 0.307 ± 0.072 | 1.000 ± 0.000 | -- | 0.170 ± 0.030 | 1.459 ± 0.233 |
| Bank | Wachter | 1.000 ± 0.000 | 1.000 ± 0.000 | -- | 0.139 ± 0.000 | 1.466 ± 0.000 |
| Default | MDPCE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.243 ± 0.031 | 0.300 ± 0.047 | 2.098 ± 0.451 |
| Default | DiCE-Random | 0.837 ± 0.031 | 1.000 ± 0.000 | 0.093 ± 0.004 | 0.049 ± 0.002 | 6.110 ± 0.055 |
| Default | DiCoFlex | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.164 ± 0.005 | 0.234 ± 0.003 | 12.605 ± 0.339 |
| Default | CCHVAE | 0.983 ± 0.012 | 1.000 ± 0.000 | -- | 0.114 ± 0.019 | 8.345 ± 1.907 |
| Default | ReVISE | 0.857 ± 0.068 | 1.000 ± 0.000 | -- | 0.124 ± 0.007 | 8.120 ± 0.543 |
| Default | Wachter | 1.000 ± 0.000 | 1.000 ± 0.000 | -- | 0.051 ± 0.000 | 8.018 ± 0.000 |
| GMC | MDPCE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.180 ± 0.085 | 0.336 ± 0.057 | 3.486 ± 1.743 |
| GMC | DiCE-Random | 0.980 ± 0.017 | 1.000 ± 0.000 | 0.163 ± 0.001 | 0.101 ± 0.003 | 14.236 ± 0.524 |
| GMC | DiCoFlex | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.161 ± 0.018 | 0.264 ± 0.006 | 10.584 ± 2.402 |
| GMC | CCHVAE | 0.993 ± 0.006 | 1.000 ± 0.000 | -- | 0.101 ± 0.011 | 24.959 ± 7.223 |
| GMC | ReVISE | 0.940 ± 0.030 | 1.000 ± 0.000 | -- | 0.126 ± 0.011 | 21.399 ± 5.861 |
| GMC | Wachter | 0.990 ± 0.000 | 1.000 ± 0.000 | -- | 0.040 ± 0.000 | 15.434 ± 0.000 |
| Lending Club | MDPCE | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.284 ± 0.067 | 0.320 ± 0.040 | 1.509 ± 0.109 |
| Lending Club | DiCE-Random | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.165 ± 0.002 | 0.124 ± 0.001 | 2.606 ± 0.048 |
| Lending Club | DiCoFlex | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.205 ± 0.006 | 0.234 ± 0.001 | 2.584 ± 0.048 |
| Lending Club | CCHVAE | 0.970 ± 0.035 | 1.000 ± 0.000 | -- | 0.099 ± 0.005 | 1.785 ± 0.139 |
| Lending Club | ReVISE | 0.900 ± 0.026 | 1.000 ± 0.000 | -- | 0.062 ± 0.005 | 1.922 ± 0.098 |
| Lending Club | Wachter | 1.000 ± 0.000 | 1.000 ± 0.000 | -- | 0.026 ± 0.000 | 1.451 ± 0.000 |

## Table 6: Independent Plausibility & Feature Sparsity (Mean ± SD)

| Dataset | Method | 1-NN mean ↓ | IF inlier ↑ | Sparsity ↓ |
| --- | --- | --- | --- | --- |
| Adult | MDPCE | 0.144 ± 0.010 | 0.893 ± 0.011 | 0.724 ± 0.040 |
| Adult | DiCE-Random | 0.091 ± 0.001 | 0.974 ± 0.002 | 0.135 ± 0.001 |
| Adult | DiCoFlex | 0.047 ± 0.006 | 0.999 ± 0.001 | 0.445 ± 0.007 |
| Adult | CCHVAE | 0.027 ± 0.005 | 1.000 ± 0.000 | 0.492 ± 0.004 |
| Adult | ReVISE | 0.072 ± 0.006 | 0.985 ± 0.013 | 0.465 ± 0.015 |
| Adult | Wachter | 0.060 ± 0.000 | 0.960 ± 0.000 | 0.333 ± 0.000 |
| Bank | MDPCE | 0.113 ± 0.029 | 0.517 ± 0.280 | 0.725 ± 0.047 |
| Bank | DiCE-Random | 0.071 ± 0.000 | 0.742 ± 0.008 | 0.098 ± 0.001 |
| Bank | DiCoFlex | 0.052 ± 0.001 | 0.976 ± 0.006 | 0.652 ± 0.003 |
| Bank | CCHVAE | 0.045 ± 0.003 | 0.925 ± 0.011 | 0.584 ± 0.006 |
| Bank | ReVISE | 0.059 ± 0.010 | 0.840 ± 0.139 | 0.557 ± 0.031 |
| Bank | Wachter | 0.134 ± 0.000 | 0.450 ± 0.000 | 0.438 ± 0.000 |
| Default | MDPCE | 0.114 ± 0.017 | 0.492 ± 0.185 | 0.878 ± 0.031 |
| Default | DiCE-Random | 0.064 ± 0.002 | 0.453 ± 0.025 | 0.071 ± 0.002 |
| Default | DiCoFlex | 0.034 ± 0.001 | 0.993 ± 0.001 | 0.784 ± 0.002 |
| Default | CCHVAE | 0.032 ± 0.002 | 0.888 ± 0.042 | 0.706 ± 0.018 |
| Default | ReVISE | 0.050 ± 0.003 | 0.720 ± 0.023 | 0.723 ± 0.007 |
| Default | Wachter | 0.060 ± 0.000 | 0.080 ± 0.000 | 0.609 ± 0.000 |
| GMC | MDPCE | 0.101 ± 0.128 | 0.301 ± 0.521 | 0.957 ± 0.007 |
| GMC | DiCE-Random | 0.098 ± 0.006 | 0.022 ± 0.004 | 0.159 ± 0.001 |
| GMC | DiCoFlex | 0.007 ± 0.002 | 0.450 ± 0.062 | 0.892 ± 0.008 |
| GMC | CCHVAE | 0.009 ± 0.001 | 0.198 ± 0.063 | 0.776 ± 0.011 |
| GMC | ReVISE | 0.014 ± 0.010 | 0.344 ± 0.060 | 0.794 ± 0.017 |
| GMC | Wachter | 0.051 ± 0.000 | 0.000 ± 0.000 | 0.651 ± 0.000 |
| Lending Club | MDPCE | 0.061 ± 0.024 | 0.746 ± 0.256 | 0.879 ± 0.027 |
| Lending Club | DiCE-Random | 0.109 ± 0.001 | 0.255 ± 0.004 | 0.156 ± 0.001 |
| Lending Club | DiCoFlex | 0.031 ± 0.001 | 0.901 ± 0.005 | 0.795 ± 0.002 |
| Lending Club | CCHVAE | 0.023 ± 0.003 | 0.810 ± 0.023 | 0.719 ± 0.001 |
| Lending Club | ReVISE | 0.033 ± 0.001 | 0.749 ± 0.063 | 0.704 ± 0.007 |
| Lending Club | Wachter | 0.025 ± 0.000 | 0.210 ± 0.000 | 0.600 ± 0.000 |

## Table 7: Valid-CF Yield (K=10)

| Dataset | CCHVAE | DiCE-Random | DiCoFlex | MDPCE | ReVISE | Wachter |
| --- | --- | --- | --- | --- | --- | --- |
| Adult | 0.074±0.005 | 1.000±0.000 | 0.355±0.067 | 1.000±0.001 | 0.082±0.009 | 0.100±0.000 |
| Bank | 0.084±0.004 | 1.000±0.000 | 0.604±0.044 | 0.998±0.004 | 0.031±0.007 | 0.100±0.000 |
| Default | 0.098±0.001 | 0.252±0.015 | 0.849±0.020 | 1.000±0.000 | 0.086±0.007 | 0.100±0.000 |
| GMC | 0.099±0.001 | 0.485±0.015 | 0.911±0.044 | 1.000±0.000 | 0.094±0.003 | 0.099±0.000 |
| Lending Club | 0.097±0.003 | 1.000±0.000 | 0.865±0.009 | 1.000±0.000 | 0.090±0.003 | 0.100±0.000 |

## Table 8: Backbone & Representation Ablation

| Dataset | Representation | Coverage ↑ | Diversity ↑ | Proximity ↓ | LOF held-out ↓ |
| --- | --- | --- | --- | --- | --- |
| Adult | CSVAE (MDPCE) | 1.000 ± 0.000 | 0.394 ± 0.026 | 0.434 ± 0.045 | 1.581 ± 0.110 |
| Adult | StdVAE | 0.997 ± 0.006 | 0.358 ± 0.018 | 0.399 ± 0.013 | 1.535 ± 0.100 |
| Adult | MLP CSVAE | 1.000 ± 0.000 | 0.224 ± 0.046 | 0.368 ± 0.016 | 1.770 ± 0.054 |
| Bank | CSVAE (MDPCE) | 1.000 ± 0.000 | 0.303 ± 0.087 | 0.334 ± 0.071 | 1.408 ± 0.038 |
| Bank | StdVAE | 1.000 ± 0.000 | 0.289 ± 0.033 | 0.294 ± 0.016 | 1.409 ± 0.016 |
| Bank | MLP CSVAE | 1.000 ± 0.000 | 0.224 ± 0.022 | 0.348 ± 0.008 | 1.517 ± 0.103 |
| Default | CSVAE (MDPCE) | 1.000 ± 0.000 | 0.243 ± 0.031 | 0.300 ± 0.047 | 2.098 ± 0.451 |
| Default | StdVAE | 1.000 ± 0.000 | 0.244 ± 0.022 | 0.282 ± 0.014 | 1.850 ± 0.140 |
| Default | MLP CSVAE | 1.000 ± 0.000 | 0.260 ± 0.008 | 0.302 ± 0.005 | 3.519 ± 0.250 |
| GMC | CSVAE (MDPCE) | 1.000 ± 0.000 | 0.180 ± 0.085 | 0.336 ± 0.057 | 3.486 ± 1.743 |
| GMC | StdVAE | 0.940 ± 0.026 | 0.205 ± 0.023 | 0.288 ± 0.002 | 4.828 ± 2.383 |
| GMC | MLP CSVAE | 1.000 ± 0.000 | 0.116 ± 0.089 | 0.297 ± 0.004 | 5.607 ± 3.367 |
| Lending Club | CSVAE (MDPCE) | 1.000 ± 0.000 | 0.284 ± 0.067 | 0.320 ± 0.040 | 1.509 ± 0.109 |
| Lending Club | StdVAE | 1.000 ± 0.000 | 0.311 ± 0.025 | 0.310 ± 0.011 | 1.614 ± 0.125 |
| Lending Club | MLP CSVAE | 1.000 ± 0.000 | 0.190 ± 0.014 | 0.251 ± 0.010 | 1.521 ± 0.105 |

## Additional Revision Experiments (`experiment_results/revision/`)

- `common_yield_selector_*.csv` and `common_yield_dpp_only_*.csv`: Common-source, common-output-count comparisons using shared LOF-DPP and shared DPP-only. The files ending in `_paired_ci.csv` report source-level bootstrap intervals for paired differences.
- `fair_pool_baselines_per_seed.csv`: Equal-pool (M=50) DiCoFlex & DiCE-Random + Split-A LOF-DPP comparison.
- `selector_ablation_summary.csv` & `selector_ablation_per_seed.csv`: Non-LOF selectors (GMM-DPP, IF-DPP, kNN-DPP, DPP-only, Top-K, Random).
- `disentanglement_probe_per_seed.csv` & `background_preservation_adult.csv`: Linear/MLP probes (z vs w) and Adult demographic drift.
- `adult_constrained_per_seed.csv`: Actionability-constrained Adult MDPCE (`enforce_constraints=True`, 0.000 immutable violations).
- `latent_scale_diagnostics.csv` & `gamma_alpha_sensitivity_probe.csv`: Adaptive scaling diagnostics and sensitivity sweep.
- `bank_duration_3000_*.csv` and `bank_duration_classifier_metrics.csv`: Matched ten-query Bank sensitivity pilot and classifier metrics with and without call duration.
- `runtime_from_logs.csv` & `baseline_queue_runtimes.csv`: Wall-clock execution times per 100 test queries.
- `init_ablation_summary.csv` & `init_ablation_per_seed.csv`: Initialization strategy ablation (`dispersed`, `identical`, `gaussian_noise`, `random_unit`).
