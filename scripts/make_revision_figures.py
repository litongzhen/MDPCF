"""Generate upgraded and new publication-quality figures for Entropy Major Revision.

Produces:
1. figures/mdpce_pipeline.pdf      (Upgraded Fig 1: dashed frozen modules, solid trainable paths, gradient flow & loss nodes)
2. figures/csvae_ablation.pdf      (Upgraded Fig 3: training vs recourse phase gradient flow & loss nodes)
3. figures/latent_disentanglement_tsne.pdf  (New Fig 4: Adult z vs w t-SNE + 5-dataset probe AUC comparison)
4. figures/diversity_proximity_tradeoff.pdf (New Fig 5: Multi-dataset Diversity vs Proximity & Held-out LOF Pareto chart)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = REPO_ROOT / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
    }
)

# Refined MDPI Classic (Macaron) Palette
C_GRAY_BG = "#F5F5F5"
C_GRAY_EDGE = "#666666"
C_BLUE_BG = "#DAE8FC"
C_BLUE_EDGE = "#4A74B4"
C_ORANGE_BG = "#FFE6CC"
C_ORANGE_EDGE = "#D79B00"
C_GREEN_BG = "#D5E8D4"
C_GREEN_EDGE = "#5B9A47"
C_PURPLE_BG = "#E1D5E7"
C_PURPLE_EDGE = "#82599A"
C_ROSE_BG = "#F8CECC"
C_ROSE_EDGE = "#B85450"
C_LOSS_BG = "#FFF2CC"
C_LOSS_EDGE = "#C79200"

C_FWD = "#2D3436"
C_GRAD = "#C0392B"


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    text,
    facecolor,
    edgecolor,
    fontsize=8.3,
    linestyle="-",
    linewidth=1.3,
    textcolor="#1F2328",
    fontweight="normal",
):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=linewidth,
        linestyle=linestyle,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        linespacing=1.22,
        color=textcolor,
        zorder=3,
    )


def draw_arrow(
    ax,
    start,
    end,
    color=C_FWD,
    linestyle="-",
    linewidth=1.2,
    mutation_scale=10.5,
    rad=0.0,
):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
            zorder=4,
        )
    )


# =============================================================================
# FIGURE 1: MDPCE Architecture & Gradient Flow (R1 Other Comment #1)
# =============================================================================
def draw_figure1_pipeline():
    fig, ax = plt.subplots(figsize=(11.2, 4.7), dpi=300)
    ax.set_xlim(0, 14.2)
    ax.set_ylim(-0.3, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")

    # Stage containers
    stage1_bg = FancyBboxPatch(
        (2.45, 0.35), 7.65, 4.75,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FAFBFC", edgecolor="#ADB5BD", linestyle=":", linewidth=1.0, zorder=1,
    )
    ax.add_patch(stage1_bg)
    ax.text(6.27, 4.95, "Stage 1: Latent Recourse Exploration ($M=50$ Candidates)",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color="#343A40")

    stage2_bg = FancyBboxPatch(
        (10.45, 0.35), 3.55, 4.75,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#FFF9FA", edgecolor="#D8A7A7", linestyle=":", linewidth=1.0, zorder=1,
    )
    ax.add_patch(stage2_bg)
    ax.text(12.22, 4.95, "Stage 2: Subset Selection",
            ha="center", va="top", fontsize=8.8, fontweight="bold", color="#7F1D1D")

    # Left: Input & Frozen Encoder
    draw_box(ax, 1.15, 3.85, 2.0, 0.95, "Factual Query $x$\nPreprocessed $T(x)$",
             C_GRAY_BG, C_GRAY_EDGE, fontsize=8.0)
    draw_box(ax, 1.15, 2.35, 2.0, 1.05, "Frozen CSVAE\nEncoder $E_\\phi$\n(No Gradient)",
             C_GRAY_BG, C_GRAY_EDGE, fontsize=7.8, linestyle="--", linewidth=1.3)

    # Top: Frozen Source Context z0
    draw_box(ax, 3.75, 4.15, 2.36, 0.85, "Fixed Context $z_0$\n$z_0 = \\mu_z(T(x))$\n[Stop-Gradient]",
             C_ORANGE_BG, C_ORANGE_EDGE, fontsize=7.6, linestyle="--", linewidth=1.3)

    # Bottom-Left: Trainable Initialized & Updated Recourse Codes w_i
    draw_box(ax, 3.75, 2.35, 2.36, 1.15, "Dispersed Recourse\nCodes $\\{w_i\\}_{i=1}^M$\n$w_i^{(0)} = \\tilde{w}_0 + r u_i$\n(Trainable Tensor)",
             C_BLUE_BG, C_BLUE_EDGE, fontsize=7.5, linestyle="-", linewidth=1.7)

    # Frozen Decoder D_theta
    draw_box(ax, 6.48, 3.15, 1.98, 1.15, "Frozen Decoder\n$D_\\theta(z_0, w_i)$\n(Gumbel-Softmax\nStraight-Through)",
             C_PURPLE_BG, C_PURPLE_EDGE, fontsize=7.5, linestyle="--", linewidth=1.3)

    # Tensor Node c_tilde
    draw_box(ax, 8.75, 3.95, 2.0, 0.85, "Decoded Tensor\n$\\tilde{c}_i = D_\\theta(z_0, w_i)$",
             C_GREEN_BG, C_GREEN_EDGE, fontsize=7.8, linestyle="-", linewidth=1.3)

    # Frozen Classifier B
    draw_box(ax, 8.75, 2.35, 2.0, 0.95, "Frozen Classifier\n$B(\\tilde{c}_i) \\in \\mathbb{R}^2$\n(Grad Enabled)",
             C_GRAY_BG, C_GRAY_EDGE, fontsize=7.6, linestyle="--", linewidth=1.3)

    # Loss Attachment Nodes (Yellow)
    draw_box(ax, 3.75, 0.85, 2.36, 0.72, "$\\lambda_d\\mathcal{L}_{\\mathrm{div}}(\\{w_i\\})$\nLatent Dispersion",
             C_LOSS_BG, C_LOSS_EDGE, fontsize=7.3)
    draw_box(ax, 6.48, 0.85, 2.15, 0.72, "$\\lambda_x\\mathcal{L}_{\\mathrm{input}}(\\tilde{c}_i, T(x))$\nInput Proximity",
             C_LOSS_BG, C_LOSS_EDGE, fontsize=7.3)
    draw_box(ax, 8.85, 0.85, 2.05, 0.72, "$\\mathcal{L}_{\\mathrm{valid}}(B(\\tilde{c}_i), y_t)$\nLogit Node Loss",
             C_LOSS_BG, C_LOSS_EDGE, fontsize=7.3)

    # Stage 2 Nodes
    draw_box(ax, 12.22, 3.95, 2.95, 0.92, "Inverse Scale & Argmax\nValidity Filter $f(c_i)=y_t$\nValid Pool $\\mathcal{V}$ ($\\leq M$)",
             C_GREEN_BG, C_GREEN_EDGE, fontsize=7.6)
    draw_box(ax, 12.22, 2.35, 2.95, 1.15, "Quality-Diversity DPP\n$L_{ij} = q_i \\frac{1}{1+d_{\\mathrm{mix}}} q_j$\nPenalty: $\\mathrm{LOF}_A$ (Split A)",
             C_ROSE_BG, C_ROSE_EDGE, fontsize=7.5)
    draw_box(ax, 12.22, 0.88, 2.95, 0.75, "Final Recourse Set $S$\n$|S| \\leq K=10$",
             C_ROSE_BG, C_ROSE_EDGE, fontsize=7.6, fontweight="bold")

    # Forward arrows (solid black)
    draw_arrow(ax, (1.15, 3.35), (1.15, 2.90))  # x -> Enc
    draw_arrow(ax, (2.18, 2.65), (2.55, 4.10))  # Enc -> z0
    draw_arrow(ax, (2.18, 2.35), (2.55, 2.35))  # Enc -> w_i
    draw_arrow(ax, (4.95, 4.05), (5.47, 3.45), linestyle="--", color="#888888")  # z0 -> Dec (frozen, no grad)
    draw_arrow(ax, (4.95, 2.50), (5.47, 2.95))  # w_i -> Dec
    draw_arrow(ax, (7.49, 3.40), (7.73, 3.85))  # Dec -> c_tilde
    draw_arrow(ax, (8.75, 3.50), (8.75, 2.85))  # c_tilde -> B
    draw_arrow(ax, (9.78, 3.95), (10.72, 3.95))  # c_tilde -> Stage 2 Filter
    draw_arrow(ax, (12.22, 3.46), (12.22, 2.95))  # Filter -> DPP
    draw_arrow(ax, (12.22, 1.75), (12.22, 1.28))  # DPP -> Final S

    # Tensor node -> Loss taps (solid gray/dark)
    draw_arrow(ax, (3.75, 1.75), (3.75, 1.23))  # w_i -> L_div
    draw_arrow(ax, (7.82, 3.50), (6.78, 1.23), rad=0.0)  # c_tilde -> L_input
    draw_arrow(ax, (8.85, 1.85), (8.85, 1.23))  # B(c_tilde) -> L_valid

    # Backward Gradient Flow (dashed red arrows to {w_i} ONLY)
    draw_arrow(ax, (8.55, 1.23), (8.55, 1.85), color=C_GRAD, linestyle="--", linewidth=1.25)  # L_valid -> B
    draw_arrow(ax, (9.02, 2.85), (9.02, 3.50), color=C_GRAD, linestyle="--", linewidth=1.25)  # B -> c_tilde
    draw_arrow(ax, (7.01, 1.23), (8.03, 3.50), color=C_GRAD, linestyle="--", linewidth=1.25)  # L_input -> c_tilde
    draw_arrow(ax, (7.73, 4.03), (7.49, 3.58), color=C_GRAD, linestyle="--", linewidth=1.25)  # c_tilde -> Dec
    draw_arrow(ax, (5.47, 2.68), (4.95, 2.22), color=C_GRAD, linestyle="--", linewidth=1.45)  # Dec -> w_i
    draw_arrow(ax, (3.45, 1.23), (3.45, 1.75), color=C_GRAD, linestyle="--", linewidth=1.45)  # L_div -> w_i

    # Stop-grad cross mark on z0 path
    ax.text(5.15, 3.98, "$\\times$ No Grad", fontsize=6.8, color="#C0392B", fontweight="bold")

    # Legend at bottom
    legend_elems = [
        FancyBboxPatch((0, 0), 1, 1, facecolor="white", edgecolor="#333333", linestyle="-", linewidth=1.4, label="Trainable / Active Tensor"),
        FancyBboxPatch((0, 0), 1, 1, facecolor="#F0F0F0", edgecolor="#666666", linestyle="--", linewidth=1.3, label="Frozen Module ($\\phi, \\theta, B$ fixed)"),
        Line2D([0], [0], color=C_FWD, lw=1.3, linestyle="-", marker=">", markersize=4.5, label="Forward Pass"),
        Line2D([0], [0], color=C_GRAD, lw=1.4, linestyle="--", marker=">", markersize=4.5, label="Backward Gradient Flow ($\\nabla_{w_i}\\mathcal{L}$)"),
    ]
    ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.6)

    fig.savefig(FIG_DIR / "mdpce_pipeline.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(TMP_DIR / "mdpce_pipeline_rev.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("[OK] Saved upgraded Figure 1: mdpce_pipeline.pdf")


# =============================================================================
# FIGURE 3: CSVAE Training vs Generation Gradient Flow (R1 Other Comment #1)
# =============================================================================
def draw_figure3_csvae():
    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(-0.2, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_box(ax, 0.95, 2.75, 1.55, 1.0, "Source $x$\nTokens $T(x)$", C_GRAY_BG, C_GRAY_EDGE, fontsize=8.0)
    draw_box(ax, 3.45, 2.75, 2.38, 1.2, "Transformer Encoder\n$E_\\phi$ (Trainable in\nStage 0; Frozen Later)",
             C_GRAY_BG, C_GRAY_EDGE, fontsize=7.5, linestyle="--", linewidth=1.3)

    # z branch (top)
    draw_box(ax, 6.95, 4.15, 2.85, 1.05, "$z$: Source-Context Code\n$q_\\phi(z\\mid x)$; $p(z)=\\mathcal{N}(0,I)$\n[Fixed $z_0$ at Generation]",
             C_ORANGE_BG, C_ORANGE_EDGE, fontsize=7.6, linestyle="--", linewidth=1.3)
    draw_box(ax, 6.95, 5.25, 2.85, 0.58, "Adversary $C_\\psi(z)$ via GRL\n$\\mathcal{L}_{\\mathrm{adv}}$ (Training Only)",
             C_LOSS_BG, C_LOSS_EDGE, fontsize=7.3)

    # w branch (bottom)
    draw_box(ax, 6.95, 1.35, 2.85, 1.15, "$w$: Class-Conditional Code\n$q_\\phi(w\\mid x,y)$; $p(w\\mid y)$\n[Optimized $\\{w_i\\}$ in Search]",
             C_BLUE_BG, C_BLUE_EDGE, fontsize=7.6, linestyle="-", linewidth=1.7)

    # Decoder & Outputs
    draw_box(ax, 10.65, 2.75, 2.35, 1.25, "Transformer Decoder\n$D_\\theta(z,w)$\n(Frozen at Generation)",
             C_PURPLE_BG, C_PURPLE_EDGE, fontsize=7.7, linestyle="--", linewidth=1.3)
    draw_box(ax, 13.40, 3.45, 1.85, 0.85, "Output $\\hat{x}$ / $\\tilde{c}_i$\n$\\mathcal{L}_{\\mathrm{rec}}, \\mathcal{L}_{\\mathrm{input}}$",
             C_GREEN_BG, C_GREEN_EDGE, fontsize=7.6)
    draw_box(ax, 13.40, 1.85, 1.85, 0.85, "Classifier $B(\\tilde{c}_i)$\n$\\mathcal{L}_{\\mathrm{valid}}$ (Search)",
             C_GRAY_BG, C_GRAY_EDGE, fontsize=7.6, linestyle="--", linewidth=1.3)

    # KL loss callouts
    ax.text(6.95, 3.35, "$\\beta\\bar{K}_z$ (VAE Training)", ha="center", va="center", fontsize=7.1, color="#8A5A00")
    ax.text(6.95, 0.52, "$\\beta\\lambda_w\\bar{K}_w$ (Training)  |  $\\mathcal{L}_{\\mathrm{div}}$ (Search)",
            ha="center", va="center", fontsize=7.2, color="#1D4ED8", fontweight="bold")

    # Forward arrows
    draw_arrow(ax, (1.75, 2.75), (2.23, 2.75))
    draw_arrow(ax, (4.67, 3.05), (5.50, 4.15))
    draw_arrow(ax, (4.67, 2.45), (5.50, 1.35))
    draw_arrow(ax, (6.95, 4.70), (6.95, 4.95))
    draw_arrow(ax, (6.95, 4.95), (6.95, 4.70), color=C_GRAD, linestyle="--", linewidth=1.2)
    ax.text(7.16, 4.79, "GRL", fontsize=6.4, color=C_GRAD, fontweight="bold")
    draw_arrow(ax, (8.40, 4.15), (9.45, 3.10), linestyle="--", color="#888888")
    draw_arrow(ax, (8.40, 1.35), (9.45, 2.40))
    ax.text(6.82, 2.28, "label $y$", ha="right", va="center", fontsize=7.0, color="#1D4ED8")
    draw_arrow(ax, (11.85, 3.05), (12.45, 3.45))
    draw_arrow(ax, (12.45, 2.95), (12.45, 2.30))

    # Backward search gradient flow (red dashed back to w only)
    draw_arrow(ax, (12.45, 1.65), (11.75, 2.15), color=C_GRAD, linestyle="--", linewidth=1.3)
    draw_arrow(ax, (9.45, 2.15), (8.40, 1.15), color=C_GRAD, linestyle="--", linewidth=1.45)
    ax.text(8.90, 3.92, "$\\times$ No Grad", fontsize=6.8, color=C_GRAD, fontweight="bold")

    legend_elems = [
        Line2D([0], [0], color=C_FWD, lw=1.3, linestyle="-", marker=">", markersize=4.5, label="Forward Encoding / Decoding"),
        Line2D([0], [0], color=C_GRAD, lw=1.4, linestyle="--", marker=">", markersize=4.5, label="Gradient Flow (search / GRL)"),
        FancyBboxPatch((0, 0), 1, 1, facecolor="white", edgecolor="#666666", linestyle="--", linewidth=1.2, label="Frozen at Generation"),
        FancyBboxPatch((0, 0), 1, 1, facecolor=C_BLUE_BG, edgecolor=C_BLUE_EDGE, linestyle="-", linewidth=1.5, label="Optimized Recourse Subspace"),
    ]
    ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=7.4)

    fig.savefig(FIG_DIR / "csvae_ablation.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(TMP_DIR / "csvae_ablation_rev.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("[OK] Saved upgraded Figure 3: csvae_ablation.pdf")


# =============================================================================
# FIGURE 4: Disentanglement Probe & t-SNE (R1 #4 & R2 #4)
# =============================================================================
def draw_figure4_disentanglement():
    tsne_path = REPO_ROOT / "results" / "revision_experiments" / "adult_seed42_latent_tsne.csv"
    probe_path = REPO_ROOT / "results" / "revision_experiments" / "disentanglement_probe_per_seed.csv"
    if not tsne_path.is_file() or not probe_path.is_file():
        print("[SKIP] Missing probe/tsne CSVs for Figure 4")
        return

    tsne_df = pd.read_csv(tsne_path)
    probe_df = pd.read_csv(probe_path)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})

    colors = {0: "#5C7CFA", 1: "#F06595"}
    labels = {0: r"Pred. $\leq$50K", 1: r"Pred. $>$50K"}

    # Panel (a): z-space t-SNE
    ax = axes[0]
    for cls in [0, 1]:
        sub = tsne_df[tsne_df["pred_label"] == cls]
        ax.scatter(sub["z_x"], sub["z_y"], s=9, alpha=0.55, color=colors[cls], label=labels[cls], edgecolors="none")
    ax.set_title("(a) Context Subspace $z$ (Adult)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("t-SNE Dim 1", fontsize=8.5)
    ax.set_ylabel("t-SNE Dim 2", fontsize=8.5)
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel (b): w-space t-SNE
    ax = axes[1]
    for cls in [0, 1]:
        sub = tsne_df[tsne_df["pred_label"] == cls]
        ax.scatter(sub["w_x"], sub["w_y"], s=9, alpha=0.55, color=colors[cls], label=labels[cls], edgecolors="none")
    ax.set_title("(b) Recourse Subspace $w$ (Adult)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("t-SNE Dim 1", fontsize=8.5)
    ax.set_ylabel("t-SNE Dim 2", fontsize=8.5)
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel (c): Cross-dataset Linear Probe AUC
    ax = axes[2]
    ds_order = ["adult", "bank", "default", "gmc", "lending-club"]
    ds_names = ["Adult", "Bank", "Default", "GMC", "Lending"]
    by_dataset_and_space = probe_df.groupby(["dataset", "space"])["lin_auc"]
    means = by_dataset_and_space.mean().unstack().loc[ds_order]
    deviations = by_dataset_and_space.std().unstack().loc[ds_order]
    x = np.arange(len(ds_order))
    width = 0.25
    series = [
        ("CSVAE_w", "CSVAE $w$", "#4A74B4", -width),
        ("CSVAE_z", "CSVAE $z$", "#D79B00", 0),
        ("StdVAE_z", "StdVAE $z$", "#82B366", width),
    ]
    for space, label, color, offset in series:
        ax.bar(x + offset, means[space], width, yerr=deviations[space],
               capsize=2, label=label, color=color)
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="Chance (0.5)")
    ax.set_ylim(0, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, fontsize=8.5)
    ax.set_ylabel("Linear Probe ROC-AUC", fontsize=8.5)
    ax.set_title("(c) Classifier Label Probes", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=7.2, loc="lower right", ncol=2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "latent_disentanglement_tsne.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(TMP_DIR / "latent_disentanglement_tsne.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved Figure 4: latent_disentanglement_tsne.pdf")


# =============================================================================
# FIGURE 5: Diversity vs Proximity Trade-off (R2 Suggestions)
# =============================================================================
def draw_figure5_tradeoff():
    main_csv = REPO_ROOT / "experiment_results" / "table5_main_benchmark.csv"
    sel_csv = REPO_ROOT / "results" / "revision_experiments" / "selector_ablation_summary.csv"
    if not main_csv.is_file():
        print("[SKIP] Missing table5_main_benchmark.csv for Figure 5")
        return

    df_m = pd.read_csv(main_csv)
    # Parse "0.394 ± 0.026" -> float
    def parse_mean(val):
        s = str(val).strip()
        if s == "--" or s == "nan":
            return np.nan
        return float(s.split("±")[0].strip())

    df_m["div"] = df_m["Diversity ↑"].map(parse_mean)
    df_m["prox"] = df_m["Proximity ↓"].map(parse_mean)
    df_m["lof"] = df_m["LOF (held-out) ↓"].map(parse_mean)

    df_sel = pd.read_csv(sel_csv) if sel_csv.is_file() else pd.DataFrame()

    datasets = ["Adult", "Bank", "Default", "GMC", "Lending Club"]
    ds_keys = ["adult", "bank", "default", "gmc", "lending-club"]
    fig, grid = plt.subplots(2, 3, figsize=(9.2, 5.1), dpi=300, sharex=True, sharey=True)
    axes = grid.ravel()
    axes[-1].axis("off")

    method_styles = {
        "MDPCE": ("o", "#C0392B", 75, "MDPCE (LOF-DPP)"),
        "DiCoFlex": ("s", "#2980B9", 60, "DiCoFlex"),
        "DiCE-Random": ("^", "#27AE60", 65, "DiCE-Random"),
    }

    for idx, (ax, ds_disp, ds_key) in enumerate(zip(axes, datasets, ds_keys)):
        sub = df_m[df_m["Dataset"] == ds_disp]
        for method, (marker, color, sz, label) in method_styles.items():
            row = sub[sub["Method"] == method]
            if row.empty or np.isnan(row["div"].iloc[0]):
                continue
            p_val, d_val, l_val = row["prox"].iloc[0], row["div"].iloc[0], row["lof"].iloc[0]
            ax.scatter([p_val], [d_val], marker=marker, color=color, s=sz, edgecolors="white", linewidth=0.8,
                       label=label if idx == 0 else None, zorder=5)
            dx = 8 if (ds_disp == "Bank" and method == "DiCE-Random") else 0
            ax.annotate(f"{l_val:.2f}", (p_val, d_val), textcoords="offset points", xytext=(dx, 6),
                        ha="center", fontsize=6.8, color=color, fontweight="bold")

        # Plot selector ablations (GMM-DPP, kNN-DPP) as hollow markers
        if not df_sel.empty:
            for sel, marker, scol, lbl in [("gmm_dpp", "D", "#D79B00", "MDPCE (GMM-DPP)"), ("knn_dpp", "v", "#82599A", "MDPCE (kNN-DPP)")]:
                srow = df_sel[(df_sel["dataset"] == ds_key) & (df_sel["selector"] == sel)]
                if not srow.empty:
                    p_val, d_val, l_val = srow["proximity_mean"].iloc[0], srow["diversity_mean"].iloc[0], srow["lof_holdout_mean"].iloc[0]
                    ax.scatter([p_val], [d_val], marker=marker, facecolors="none", edgecolors=scol, s=45, linewidth=1.3,
                               label=lbl if idx == 0 else None, zorder=4)

        # Single-output baselines along y=0 reference line
        for method, color, m_sym in [("Wachter", "#7F8C8D", "X"), ("CCHVAE", "#8E44AD", "P"), ("ReVISE", "#16A085", "*")]:
            row = sub[sub["Method"] == method]
            if not row.empty:
                p_val, l_val = row["prox"].iloc[0], row["lof"].iloc[0]
                ax.scatter([p_val], [0.0], marker=m_sym, color=color, s=48,
                           label=f"{method} (Single)" if idx == 0 else None, zorder=3)

        ax.set_title(ds_disp, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Input distance", fontsize=8.5)
        if idx % 3 == 0:
            ax.set_ylabel("Set diversity", fontsize=8.5)
        ax.set_xlim(0, 0.52)
        ax.set_ylim(-0.04, 0.48)
        ax.axhline(0, color="#b6b6b6", lw=0.6, zorder=1)
        ax.grid(alpha=0.25, linestyle="--")
        ax.tick_params(labelsize=7.5)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", ncol=1, fontsize=8.5, frameon=False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "diversity_proximity_tradeoff.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(TMP_DIR / "diversity_proximity_tradeoff.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved Figure 5: diversity_proximity_tradeoff.pdf")


if __name__ == "__main__":
    draw_figure1_pipeline()
    draw_figure3_csvae()
    draw_figure4_disentanglement()
    draw_figure5_tradeoff()
