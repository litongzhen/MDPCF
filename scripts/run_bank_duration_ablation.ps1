param(
    [string]$Python = "python",
    [int]$Gpu = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

& $Python "scripts/prepare_bank_no_duration.py"
if ($LASTEXITCODE -ne 0) { throw "Preparing Bank without duration failed." }

$SharedArgs = @(
    "--dataname", "bank_no_duration", "--gpu", "$Gpu",
    "--num_encoding", "minmax", "--gumbel_softmax", "True",
    "--sigmoid", "True", "--hidden_dims", "16",
    "--black_box_seed", "42", "--run_tag", "bank_no_duration",
    "--w_structure", "token", "--w_dim", "4", "--w_kl_multiplier", "1.0",
    "--csvae_epochs", "2000", "--validation_fraction", "0.1",
    "--lr_scheduler_patience", "10", "--lr_scheduler_factor", "0.95",
    "--min_lr", "0", "--beta_schedule", "adaptive", "--z_adversary_weight", "1.0"
)

& $Python "main.py" @SharedArgs "--method" "black_box" "--mode" "train" "--seed" "42" "--black_box_epochs" "30"
if ($LASTEXITCODE -ne 0) { throw "Training the no-duration Bank classifier failed." }
& $Python "main.py" @SharedArgs "--method" "black_box" "--mode" "test" "--seed" "42"
if ($LASTEXITCODE -ne 0) { throw "Evaluating the no-duration Bank classifier failed." }

foreach ($Seed in @(42, 43, 44)) {
    & $Python "main.py" @SharedArgs "--method" "csvae" "--mode" "train" "--seed" "$Seed" "--reuse_checkpoint" "True"
    if ($LASTEXITCODE -ne 0) { throw "Training Bank CSVAE seed $Seed failed." }
    $SampleArgs = $SharedArgs + @(
        "--method", "mdpcf", "--mode", "sample", "--seed", "$Seed",
        "--save_path", "results/bank_no_duration/pilot_10_3000",
        "--num_samples", "10", "--source_start", "0", "--target_class", "1",
        "--total_CFs", "10", "--candidate_CFs", "50", "--min_iter", "500", "--max_iter", "3000",
        "--proximity_weight_input", "1.0", "--proximity_weight_latent", "0.0",
        "--proximity_input_loss", "reconstruction", "--validity_loss", "hinge", "--validity_margin", "1.0",
        "--latent_model", "csvae", "--csvae_backbone", "transformer", "--mlp_parameter_match", "False",
        "--latent_init_radius_strategy", "auto_nn", "--latent_init_radius_scale", "0.2",
        "--target_prior_init_weight", "0.0", "--diversity_weight", "3.0",
        "--latent_init_strategy", "dispersed", "--cf_selection_metric", "lof_dpp",
        "--cf_selection_plausibility_weight", "4.0", "--cf_selection_proximity_weight", "0.5",
        "--cf_selection_confidence_weight", "0.5", "--enforce_constraints", "False",
        "--save_candidate_pool"
    )
    & $Python "main.py" @SampleArgs
    if ($LASTEXITCODE -ne 0) { throw "Sampling Bank without duration, seed $Seed failed." }
}

& $Python "scripts/summarize_bank_duration.py"
if ($LASTEXITCODE -ne 0) { throw "Summarizing the matched Bank duration pilot failed." }
