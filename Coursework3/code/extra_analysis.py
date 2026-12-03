"""Additional analysis, computational cost summaries, and figures for COMP3222 CW3.

Complements Graphs.py and latexTableMaker.py without modifying existing files.
Reads code/results.csv and writes CSV summaries and individual PDF figures to
code/analysis_outputs/.
"""

from collections import Counter
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
for p in (str(ROOT_DIR), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from scipy import stats

from coursework3_setup import DATASETS, DISTANCES, load_resample

PART_A = ["A_full", "A_tuned", "A_grid", "A_top_m", "A_bagged"]
PART_B = ["B_best", "B_full", "B_weighted", "B_greedy"]
ALL_STRATEGIES = PART_A + PART_B

DISPLAY_NAMES = {
    "ArrowHead": "ArrowHead",
    "ECGFiveDays": "ECG Five Days",
    "FaceFour": "Face Four",
    "GunPoint": "Gun Point",
    "ItalyPowerDemand": "Italy Power Demand",
    "MoteStrain": "Mote Strain",
    "SmoothSubspace": "Smooth Subspace",
    "SonyAIBORobotSurface1": "Sony AIBO Robot Surface 1",
    "SonyAIBORobotSurface2": "Sony AIBO Robot Surface 2",
    "SyntheticControl": "Synthetic Control",
    "ToeSegmentation1": "Toe Segmentation 1",
    "TwoLeadECG": "Two Lead ECG",
}


def holm_bonferroni(p_vals: list[float]) -> np.ndarray:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adjusted = np.zeros(m, dtype=np.float64)
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, max(prev_adj, p * (m - rank)))
        adjusted[orig_idx] = adj
        prev_adj = adj
    return adjusted


def run_stats_group(piv: pd.DataFrame, strategies: list[str], label: str) -> pd.DataFrame:
    print(f"\n================ {label} ================")
    stat, p_friedman = stats.friedmanchisquare(*[piv[s].values for s in strategies])
    ranks = piv[strategies].rank(axis=1, ascending=False)
    mean_ranks = ranks.mean().sort_values()
    print(f"Friedman chi2 = {stat:.4f}, p = {p_friedman:.6e}")
    print("Mean Ranks (lower is better):")
    for s, r in mean_ranks.items():
        print(f"  {s:12s}: {r:.3f}")

    pairs = []
    for i in range(len(strategies)):
        for j in range(i + 1, len(strategies)):
            s1, s2 = strategies[i], strategies[j]
            diff = piv[s1].values - piv[s2].values
            w = int(np.sum(diff > 1e-9))
            l = int(np.sum(diff < -1e-9))
            d = len(diff) - w - l
            if np.allclose(diff, 0.0):
                w_stat, p_raw = 0.0, 1.0
            else:
                res = stats.wilcoxon(
                    piv[s1].values, piv[s2].values, alternative="two-sided", zero_method="wilcox"
                )
                w_stat, p_raw = float(res.statistic), float(res.pvalue)
            pairs.append(
                {
                    "pair": f"{s1} vs {s2}",
                    "mean_diff": float(np.mean(diff)),
                    "median_diff": float(np.median(diff)),
                    "W/D/L": f"{w}/{d}/{l}",
                    "wilcoxon_stat": w_stat,
                    "p_raw": p_raw,
                }
            )
    pairs_df = pd.DataFrame(pairs)
    pairs_df["p_holm"] = holm_bonferroni(pairs_df["p_raw"].tolist())
    pairs_df["sig_0.05"] = pairs_df["p_holm"] < 0.05
    print(pairs_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    return pairs_df


def summarize_strategies(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["total_time"] = df["train_time"] + df["predict_time"]

    # Average over resamples per dataset first
    ds_means = df.groupby(["dataset", "strategy"], as_index=False).agg(
        accuracy=("accuracy", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        train_time=("train_time", "mean"),
        predict_time=("predict_time", "mean"),
        total_time=("total_time", "mean"),
        n_classifiers=("n_classifiers", "mean"),
    )

    # Also compute steady-state (resamples 1-9) timings to isolate Numba JIT warmup on resample 0
    warm_means = (
        df[df["resample"] > 0]
        .groupby(["dataset", "strategy"], as_index=False)
        .agg(
            warm_train_time=("train_time", "mean"),
            warm_predict_time=("predict_time", "mean"),
            warm_total_time=("total_time", "mean"),
        )
    )
    ds_full = ds_means.merge(warm_means, on=["dataset", "strategy"])

    summary_rows = []
    for s in ALL_STRATEGIES:
        sub = ds_full[ds_full["strategy"] == s]
        summary_rows.append(
            {
                "strategy": s,
                "acc_mean": sub["accuracy"].mean(),
                "acc_std": sub["accuracy"].std(),
                "bal_acc_mean": sub["balanced_accuracy"].mean(),
                "bal_acc_std": sub["balanced_accuracy"].std(),
                "train_time_mean": sub["train_time"].mean(),
                "train_time_median": sub["train_time"].median(),
                "warm_train_time_mean": sub["warm_train_time"].mean(),
                "predict_time_mean": sub["predict_time"].mean(),
                "predict_time_median": sub["predict_time"].median(),
                "warm_predict_time_mean": sub["warm_predict_time"].mean(),
                "total_time_mean": sub["total_time"].mean(),
                "warm_total_time_mean": sub["warm_total_time"].mean(),
                "n_classifiers_mean": sub["n_classifiers"].mean(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "strategy_summary.csv", index=False)

    print("\n=== Strategy Summary Across 20 Datasets (Resample Means) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Resample 0 vs 1-9 JIT audit
    warmup_audit = (
        df.assign(split_group=np.where(df["resample"] == 0, "resample_0_cold", "resamples_1_9_warm"))
        .groupby(["strategy", "split_group"], as_index=False)[["train_time", "predict_time", "total_time"]]
        .mean()
    )
    warmup_audit.to_csv(out_dir / "timing_warmup_audit.csv", index=False)

    return ds_means, summary_df


def plot_single_scatter(
    piv_acc: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    x, y = piv_acc[x_col].values, piv_acc[y_col].values
    lo = min(x.min(), y.min()) - 0.02
    hi = 1.005
    ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1)

    wins = y > x + 1e-6
    losses = y < x - 1e-6
    draws = ~(wins | losses)

    ax.scatter(x[wins], y[wins], c="#1f77b4", s=40, label=f"{y_col} wins ({wins.sum()})")
    ax.scatter(x[losses], y[losses], c="#d62728", s=40, label=f"{x_col} wins ({losses.sum()})")
    if draws.any():
        ax.scatter(x[draws], y[draws], c="#7f7f7f", s=40, label=f"Draw ({draws.sum()})")

    for idx in np.argsort(np.abs(y - x))[-3:]:
        if abs(y[idx] - x[idx]) > 0.015:
            ax.annotate(
                piv_acc.index[idx],
                (x[idx], y[idx]),
                fontsize=7.5,
                xytext=(4, 3),
                textcoords="offset points",
            )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{x_col} Mean Accuracy")
    ax.set_ylabel(f"{y_col} Mean Accuracy")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_all_scatters(piv_acc: pd.DataFrame, out_dir: Path) -> None:
    comparisons = [
        ("A_tuned", "A_grid", "RQ1: Grid Ensemble vs. Tuned DTW", "fig_scatter_a_grid_vs_tuned.pdf"),
        ("A_full", "A_bagged", "RQ1: Bagged DTW vs. Full-Window DTW", "fig_scatter_a_bagged_vs_full.pdf"),
        ("B_best", "B_full", "RQ2: Full Pool (Equal) vs. Best Single Distance", "fig_scatter_b_full_vs_best.pdf"),
        ("B_best", "B_greedy", "RQ2: Greedy Selection vs. Best Single Distance", "fig_scatter_b_greedy_vs_best.pdf"),
    ]
    for x_col, y_col, title, filename in comparisons:
        plot_single_scatter(piv_acc, x_col, y_col, title, out_dir / filename)


def plot_single_cost_tradeoff(
    summary_df: pd.DataFrame,
    group: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.6))

    sub = summary_df[summary_df["strategy"].isin(group)].copy()
    x_vals = sub["warm_predict_time_mean"].values
    ax.scatter(
        x_vals,
        sub["acc_mean"],
        s=45 + 18 * sub["n_classifiers_mean"],
        c="#1f77b4",
        alpha=0.85,
        edgecolors="black",
        linewidth=0.7,
    )
    x_max = float(x_vals.max())
    for _, row in sub.iterrows():
        label = f"{row['strategy']} (n={row['n_classifiers_mean']:.1f})"
        near_right = row["warm_predict_time_mean"] >= 0.75 * x_max
        ax.annotate(
            label,
            (row["warm_predict_time_mean"], row["acc_mean"]),
            fontsize=8,
            xytext=(-6, 5) if near_right else (6, 4),
            textcoords="offset points",
            ha="right" if near_right else "left",
        )
    ax.set_xscale("log")
    ax.set_xlim(float(x_vals.min()) * 0.65, x_max * 1.45)
    y_min, y_max = float(sub["acc_mean"].min()), float(sub["acc_mean"].max())
    y_pad = max(0.002, (y_max - y_min) * 0.15)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean Warm Prediction Time per Resample (s, log scale)")
    ax.set_ylabel("Mean Accuracy Across 20 Datasets")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(True, which="major", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_all_cost_tradeoffs(summary_df: pd.DataFrame, out_dir: Path) -> None:
    panels = [
        (PART_A, "Part A (RQ1): Accuracy vs. Prediction Time", "fig_cost_tradeoff_part_a.pdf"),
        (PART_B, "Part B (RQ2): Accuracy vs. Prediction Time", "fig_cost_tradeoff_part_b.pdf"),
    ]
    for group, title, filename in panels:
        plot_single_cost_tradeoff(summary_df, group, title, out_dir / filename)


def summarize_distance_selections(df: pd.DataFrame, out_dir: Path) -> None:
    b_best = df[df["strategy"] == "B_best"]
    b_greedy = df[df["strategy"] == "B_greedy"]

    best_counts = Counter(b_best["selected"])
    greedy_member_counts = Counter()
    for sel in b_greedy["selected"]:
        for dist in str(sel).split("+"):
            greedy_member_counts[dist] += 1

    rows = []
    for d in DISTANCES:
        rows.append(
            {
                "distance": d,
                "b_best_count": best_counts.get(d, 0),
                "b_greedy_appearance_count": greedy_member_counts.get(d, 0),
            }
        )
    freq_df = pd.DataFrame(rows)
    freq_df.to_csv(out_dir / "distance_selection_freq.csv", index=False)

    print("\n=== Distance Selection Frequency (out of 200 dataset-resample runs) ===")
    print(freq_df.to_string(index=False))
    print("B_greedy ensemble size counts:", b_greedy["n_classifiers"].value_counts().sort_index().to_dict())


def export_dataset_characteristics(out_dir: Path) -> None:
    rows = []
    print("\n=== Dataset Characteristics (for LaTeX table) ===")
    for name in DATASETS:
        X_tr, y_tr, X_te, y_te = load_resample(name, 0)
        all_labels = list(y_tr) + list(y_te)
        counts = Counter(all_labels)
        total = len(all_labels)
        sorted_classes = sorted(
            counts.keys(), key=lambda x: float(x) if x.lstrip("-").isdigit() else x
        )
        dist_str = " / ".join(f"{counts[c] / total * 100:.1f}%" for c in sorted_classes)
        rows.append(
            {
                "dataset": name,
                "display_name": DISPLAY_NAMES.get(name, name),
                "series_length": int(X_tr.shape[-1]),
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_total": int(total),
                "n_classes": int(len(counts)),
                "class_balance": dist_str,
            }
        )
    ds_df = pd.DataFrame(rows)
    ds_df.to_csv(out_dir / "dataset_characteristics.csv", index=False)
    print(ds_df[["display_name", "series_length", "n_train", "n_test", "n_classes", "class_balance"]].to_string(index=False))


def main() -> None:
    results_path = CODE_DIR / "results.csv"
    out_dir = CODE_DIR / "analysis_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    ds_means, summary_df = summarize_strategies(df, out_dir)

    piv_acc = ds_means.pivot(index="dataset", columns="strategy", values="accuracy")
    piv_bal = ds_means.pivot(index="dataset", columns="strategy", values="balanced_accuracy")

    pa_acc_stats = run_stats_group(piv_acc, PART_A, "PART A - Accuracy")
    pb_acc_stats = run_stats_group(piv_acc, PART_B, "PART B - Accuracy")
    pa_bal_stats = run_stats_group(piv_bal, PART_A, "PART A - Balanced Accuracy")
    pb_bal_stats = run_stats_group(piv_bal, PART_B, "PART B - Balanced Accuracy")

    pa_acc_stats.to_csv(out_dir / "stats_part_a_acc.csv", index=False)
    pb_acc_stats.to_csv(out_dir / "stats_part_b_acc.csv", index=False)
    pa_bal_stats.to_csv(out_dir / "stats_part_a_bal_acc.csv", index=False)
    pb_bal_stats.to_csv(out_dir / "stats_part_b_bal_acc.csv", index=False)

    plot_all_scatters(piv_acc, out_dir)
    plot_all_cost_tradeoffs(summary_df, out_dir)
    summarize_distance_selections(df, out_dir)
    export_dataset_characteristics(out_dir)


if __name__ == "__main__":
    main()