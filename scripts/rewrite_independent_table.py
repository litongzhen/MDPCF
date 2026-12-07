from pathlib import Path

import pandas as pd

files = list(Path("results/heldout_tables_ablation").glob("*_metrics.csv"))
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
methods = [
    ("CSVAE", "MDPCE"),
    ("DiCE", "DiCE-Random"),
    ("DiCoFlex", "DiCoFlex"),
    ("CCHVAE", "CCHVAE"),
    ("ReVISE", "ReVISE"),
    ("Wachter", "Wachter"),
]
datasets = [
    ("adult", "Adult"),
    ("bank", "Bank"),
    ("default", "Default"),
    ("gmc", "GMC"),
    ("lending-club", "Lending Club"),
]

body = []
for ds_index, (dataset, label) in enumerate(datasets):
    if ds_index:
        body.append("\\midrule")
    subset = d[(d["dataset"] == dataset) & d["method"].isin([m for m, _ in methods])]
    best_nn = subset.groupby("method")["manifold_dist_1nn"].mean().min()
    best_if = subset.groupby("method")["isolation_forest_inlier_rate"].mean().max()
    for method_index, (method, display) in enumerate(methods):
        row = d[(d["dataset"] == dataset) & (d["method"] == method)]
        if row.empty:
            continue
        nn = row["manifold_dist_1nn"].mean()
        inlier = row["isolation_forest_inlier_rate"].mean()
        nn_text = f"{nn:.3f}"
        inlier_text = f"{inlier:.3f}"
        if nn <= best_nn + 1e-9:
            nn_text = "\\textbf{" + nn_text + "}"
        if inlier >= best_if - 1e-9:
            inlier_text = "\\textbf{" + inlier_text + "}"
        prefix = label if method_index == 0 else ""
        body.append(f"{prefix} & {display} & {nn_text} & {inlier_text} \\\\")

text = Path("template.tex").read_text(encoding="utf-8")
start = text.index("\\begin{table}[htbp]\n\\caption{Independent plausibility checks.")
end = text.index("\\end{table}", start) + len("\\end{table}")
block = (
    "\\begin{table}[htbp]\n"
    "\\caption{Independent plausibility checks. Mean Gower 1-NN distance and Isolation Forest inlier rate are computed over all valid returned counterfactuals and are not used in candidate selection. All evaluated methods are shown. Lower 1-NN and higher inlier rate are better.\\label{tab:independent-plausibility}}\n"
    "\\scriptsize\n"
    "\\setlength{\\tabcolsep}{3pt}\n"
    "\\begin{tabularx}{\\textwidth}{llCC}\n"
    "\\toprule\n"
    "\\textbf{Dataset} & \\textbf{Method} & \\textbf{1-NN mean $\\downarrow$} & \\textbf{IF inlier $\\uparrow$}\\\\\n"
    "\\midrule\n"
    + "\n".join(body)
    + "\n\\bottomrule\n\\end{tabularx}\n\\end{table}"
)
Path("template.tex").write_text(text[:start] + block + text[end:], encoding="utf-8")
print("rewrote full independent table")
