from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import pandas as pd

from run_experiments import run_all_experiments

path = Path("results.csv")
if not path.exists():
    run_all_experiments()

df = pd.read_csv(path)

ds_means = df.groupby(["dataset","strategy"], as_index=False).agg(
    accuracy=("accuracy", "mean"),
    balanced_accuracy=("balanced_accuracy", "mean"),
    train_time=("train_time", "mean"),
    predict_time=("predict_time", "mean"),
    n_classifiers=("n_classifiers", "mean"),
)

piv_acc = ds_means.pivot(index="dataset", columns="strategy", values="accuracy")
piv_bal_acc = ds_means.pivot(index="dataset", columns="strategy", values="balanced_accuracy")
piv_tr = ds_means.pivot(index="dataset", columns="strategy", values="train_time")
piv_pr = ds_means.pivot(index="dataset", columns="strategy", values="predict_time")
piv_tot = piv_tr + piv_pr

def holm_bonferroni(p_vals):
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adjusted = np.zeros(m)
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(prev_adj, p * (m - rank)))
        adjusted[orig_idx] = adj
        prev_adj = adj
    return adjusted

def analyze_group(piv, strategies, metric_name):
    print(f"================ {metric_name} =============")
    stat, p_friedman = stats.friedmanchisquare(*[piv[s].values for s in strategies])
    ranks = piv[strategies].rank(axis=1, ascending=False)
    mean_ranks = ranks.mean().sort_values()
    print(f"Friedman chi2 = {stat:.4f}, p={p_friedman:.6e}")
    print("Mean Ranks (Lower is better):")
    for s, r in mean_ranks.items():
        print(f"{s:12s}: {r:.3f}")

    pairs = []
    for i in range(len(strategies)):
        for j in range(i+1, len(strategies)):
            s1, s2 = strategies[i], strategies[j]
            diff = piv[s1].values - piv[s2].values
            w = int(np.sum(diff > 1e-9))
            l = int(np.sum(diff < -1e-9))
            d = len(diff) - w - l
            res = stats.wilcoxon(piv[s1].values, piv[s2].values, alternative="two-sided", zero_method="wilcox")
            pairs.append({
                "pair": f"{s1} vs {s2}",
                "mean_diff": float(np.mean(diff)),
                "median_diff": float(np.median(diff)),
                "W/D/L":f"{w}/{d}/{l}",
                "wilcoxon_stat":float(res.statistic),
                "p_raw":float(res.pvalue),
            })
    pairs_df = pd.DataFrame(data=pairs)
    pairs_df["p_holm"]=holm_bonferroni(pairs_df["p_raw"].tolist())
    pairs_df["sig_0.05"]=pairs_df["p_holm"] < 0.05
    print("Pairwise Wilcoxon Signed-Rank Tests (Holm-Bonferroni adjusted):")
    print(pairs_df.to_string(index=False, float_format=lambda x:  f"{x:.6f}"))
    return pairs_df, mean_ranks

def plot_scatter_grid(piv_acc: pd.DataFrame, out_path: str = "fig_pairwise_scatter.pdf"):
    fig, axes = plt.subplots(2,2,figsize=(10,8.8))
    comparisons = [
        (axes[0, 0], "A_full", "A_tuned", "RQ1: Tuned DTW vs. Full-Window DTW"),
        (axes[0, 1], "A_tuned", "A_top_m", "RQ1: Top-3 Windows vs. Tuned DTW"),
        (axes[1, 0], "B_best", "B_weighted", "RQ2: Weighted Pool vs. Best Single Distance"),
        (axes[1, 1], "B_greedy", "B_weighted", "RQ2: Weighted Pool vs. Greedy Selection"),
    ]
    for ax, x_col, y_col, title in comparisons:
        x, y = piv_acc[x_col].values, piv_acc[y_col].values
        lo = min(x.min(), y.min()) - 0.02
        hi = 1.005
        ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1)
        wins = y > x + 1e-6
        losses = y < x - 1e-6
        draws = ~(wins | losses)
        ax.scatter(x[wins], y[wins], c="#1f77b4",s=40, label=f"{y_col} wins ({wins.sum()})")
        ax.scatter(x[losses], y[losses], c="#d62728", s=40, label=f"{x_col} wins ({losses.sum()})")
        if draws.any():
            ax.scatter(x[draws],y[draws], c="#7f7f7f", s=40, label=f"Draw ({draws.sum()})")
        for idx in np.argsort(np.abs(y - x))[-3:]:
            if abs(y[idx] - x[idx]) > 0.025:
                ax.annotate(piv_acc.index[idx], (x[idx], y[idx]), fontsize=7.5, xytext=(4,3), textcoords="offset points")
        ax.set_xlim(lo,hi)
        ax.set_ylim(lo,hi)
        ax.set_xlabel(f"{x_col} Mean Accuracy")
        ax.set_ylabel(f"{y_col} Mean Accuracy")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

part_a = ["A_full","A_tuned","A_grid","A_top_m","A_bagged"]
part_b = ["B_best","B_full","B_weighted","B_greedy"]

pa_acc_df, pa_ranks = analyze_group(piv_acc, part_a, "PART A - accuracy")
pb_acc_df, pb_ranks = analyze_group(piv_acc, part_b, "PART B - accuracy")

pa_bal_df, _ = analyze_group(piv_bal_acc, part_a, "PART B - balanced accuracy")
pb_bal_df, _ = analyze_group(piv_bal_acc, part_b, "PART B - balanced accuracy")

if __name__ == "__main__":
    plot_scatter_grid(piv_acc)