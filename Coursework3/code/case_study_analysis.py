"""Focused case study analysis on a single dataset using cached distance matrices.

Builds on the helper functions in Case_Study.py and loads precomputed matrices
from code/cache via resampling.load_or_calculate_cache.

Outputs (written to code/case_study_outputs/ by default):
- case_study_dtw_curve.csv: LOOCV and test accuracy/balanced_accuracy per DTW window.
- case_study_dtw_disagreement.csv: Pairwise test-prediction disagreement across DTW windows.
- case_study_distances.csv: Per-distance tuned LOOCV/test accuracy and selection frequency.
- case_study_distance_disagreement.csv: Pairwise test-prediction disagreement across tuned distances.
- case_study_full_pool_greedy.csv: Comparison of B_best, B_greedy (tuned pool),
  B_greedy_all (greedy over all 71 distance-parameter candidates), and B_weighted.
- case_study_bootstrap_diversity.csv: Unique training cases and OOB/test stats for bagged DTW.
- fig_case_study_arrowhead.pdf: Multi-panel summary figure for the paper.
"""

from pathlib import Path
import sys

# Allow running directly from either Coursework3/ or Coursework3/code/
CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
for p in (str(ROOT_DIR), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from main import ensemble_vote, predict_1nn_loocv, predict_1nn_test
from coursework3_greedy import greedy_select
from coursework3_setup import DISTANCES, GRIDS, N_RESAMPLES
from resampling import load_normalized_resample, load_or_calculate_cache


def pairwise_disagreement(preds_matrix: np.ndarray) -> np.ndarray:
    """Fraction of cases where two classifiers predict different labels.

    Parameters
    ----------
    preds_matrix : np.ndarray of shape (n_classifiers, n_cases)
    """
    n_clf = preds_matrix.shape[0]
    dis = np.zeros((n_clf, n_clf), dtype=np.float64)
    for i in range(n_clf):
        for j in range(i + 1, n_clf):
            rate = float(np.mean(preds_matrix[i] != preds_matrix[j]))
            dis[i, j] = rate
            dis[j, i] = rate
    return dis


def format_param_label(method: str, param_dict: dict) -> str:
    if not param_dict:
        return method
    params = ",".join(f"{k}={v}" for k, v in param_dict.items())
    return f"{method}({params})"


def run_case_study(
    dataset: str = "ArrowHead",
    cache_dir: Path = CODE_DIR / "cache",
    out_dir: Path = CODE_DIR / "case_study_outputs",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dtw_grid = GRIDS["dtw"]
    window_labels = [str(p["window"]) for p in dtw_grid]
    n_windows = len(dtw_grid)
    n_distances = len(DISTANCES)

    dtw_curve_rows = []
    dtw_dis_sum = np.zeros((n_windows, n_windows), dtype=np.float64)

    dist_rows = []
    dist_dis_sum = np.zeros((n_distances, n_distances), dtype=np.float64)

    full_pool_rows = []
    bag_rows = []

    for resample_id in range(N_RESAMPLES):
        X_train, y_train, X_test, y_test = load_normalized_resample(dataset, resample_id)
        classes = np.unique(y_train)

        # --- 1. Part A: DTW window curve and pairwise disagreement ---
        dtw_test_preds = []
        dtw_D_test_full = None
        for wi, param_dict in enumerate(dtw_grid):
            D_tr, D_te, _, _ = load_or_calculate_cache(
                cache_dir, dataset, resample_id, param_dict, "dtw", X_train, X_test
            )
            p_loocv = predict_1nn_loocv(D_tr, y_train)
            p_test = predict_1nn_test(D_te, y_train)
            dtw_test_preds.append(p_test)
            if wi == n_windows - 1:
                dtw_D_test_full = D_te

            dtw_curve_rows.append(
                {
                    "dataset": dataset,
                    "resample": resample_id,
                    "window": param_dict["window"],
                    "loocv_acc": accuracy_score(y_train, p_loocv),
                    "loocv_bal_acc": balanced_accuracy_score(y_train, p_loocv),
                    "test_acc": accuracy_score(y_test, p_test),
                    "test_bal_acc": balanced_accuracy_score(y_test, p_test),
                }
            )

        dtw_test_mat = np.vstack(dtw_test_preds)
        dtw_dis_sum += pairwise_disagreement(dtw_test_mat)

        # --- 1b. Bagging diversity check (same RNG seed as main.py) ---
        rng = np.random.default_rng(seed=resample_id)
        n_train = len(y_train)
        boot_preds = []
        unique_counts = []
        for _ in range(n_windows):
            b_idx = rng.choice(n_train, size=n_train, replace=True)
            unique_counts.append(len(np.unique(b_idx)))
            nn_in_boot = np.argmin(dtw_D_test_full[:, b_idx], axis=1)
            boot_preds.append(y_train[b_idx[nn_in_boot]])
        boot_mat = np.vstack(boot_preds)
        bag_vote = ensemble_vote(boot_preds, y_train)
        bag_dis = pairwise_disagreement(boot_mat)
        upper = np.triu_indices(n_windows, k=1)
        bag_rows.append(
            {
                "dataset": dataset,
                "resample": resample_id,
                "n_train": n_train,
                "mean_unique_cases": float(np.mean(unique_counts)),
                "mean_boot_acc": float(np.mean([accuracy_score(y_test, p) for p in boot_preds])),
                "bagged_acc": accuracy_score(y_test, bag_vote),
                "full_dtw_acc": accuracy_score(y_test, dtw_test_preds[-1]),
                "mean_boot_disagreement": float(np.mean(bag_dis[upper])),
            }
        )

        # --- 2. Part B: Per-distance tuned pool and full un-tuned grid ---
        tuned_loocv_preds = []
        tuned_test_preds = []
        tuned_loocv_accs = []

        all_cand_labels = []
        all_loocv_preds = []
        all_test_preds = []

        for method in DISTANCES:
            param_grid = GRIDS[method]
            m_loocv_preds = []
            m_loocv_accs = []
            m_test_preds = []

            for param_dict in param_grid:
                D_tr, D_te, _, _ = load_or_calculate_cache(
                    cache_dir, dataset, resample_id, param_dict, method, X_train, X_test
                )
                p_loocv = predict_1nn_loocv(D_tr, y_train)
                p_test = predict_1nn_test(D_te, y_train)
                acc_loocv = accuracy_score(y_train, p_loocv)

                m_loocv_preds.append(p_loocv)
                m_loocv_accs.append(acc_loocv)
                m_test_preds.append(p_test)

                all_cand_labels.append(format_param_label(method, param_dict))
                all_loocv_preds.append(p_loocv)
                all_test_preds.append(p_test)

            best_idx = int(np.argmax(m_loocv_accs))  # grid tie-break
            tuned_loocv_preds.append(m_loocv_preds[best_idx])
            tuned_test_preds.append(m_test_preds[best_idx])
            tuned_loocv_accs.append(m_loocv_accs[best_idx])

            dist_rows.append(
                {
                    "dataset": dataset,
                    "resample": resample_id,
                    "distance": method,
                    "best_param": format_param_label(method, param_grid[best_idx]),
                    "loocv_acc": m_loocv_accs[best_idx],
                    "test_acc": accuracy_score(y_test, m_test_preds[best_idx]),
                    "test_bal_acc": balanced_accuracy_score(y_test, m_test_preds[best_idx]),
                }
            )

        tuned_test_mat = np.vstack(tuned_test_preds)
        dist_dis_sum += pairwise_disagreement(tuned_test_mat)

        # Compare B_best, B_greedy (8 tuned candidates), vs B_greedy_all (all 71 candidates)
        best_dist_idx = int(np.argmax(tuned_loocv_accs))
        b_best_pred = tuned_test_preds[best_dist_idx]

        sel_tuned, _ = greedy_select(np.vstack(tuned_loocv_preds), y_train, classes)
        b_greedy_pred = ensemble_vote([tuned_test_preds[i] for i in sel_tuned], y_train)

        sel_all, _ = greedy_select(np.vstack(all_loocv_preds), y_train, classes)
        all_test_mat = np.vstack(all_test_preds)
        b_greedy_all_pred = ensemble_vote([all_test_preds[i] for i in sel_all], y_train)

        full_pool_rows.append(
            {
                "dataset": dataset,
                "resample": resample_id,
                "B_best_acc": accuracy_score(y_test, b_best_pred),
                "B_best_dist": DISTANCES[best_dist_idx],
                "B_greedy_acc": accuracy_score(y_test, b_greedy_pred),
                "B_greedy_n": len(sel_tuned),
                "B_greedy_sel": "+".join(DISTANCES[i] for i in sel_tuned),
                "B_greedy_all_acc": accuracy_score(y_test, b_greedy_all_pred),
                "B_greedy_all_n": len(sel_all),
                "B_greedy_all_sel": "+".join(all_cand_labels[i] for i in sel_all),
            }
        )

    # Save tabular outputs
    dtw_curve_df = pd.DataFrame(dtw_curve_rows)
    dtw_curve_df.to_csv(out_dir / f"{dataset}_dtw_curve.csv", index=False)

    dtw_dis_df = pd.DataFrame(
        dtw_dis_sum / N_RESAMPLES, index=window_labels, columns=window_labels
    )
    dtw_dis_df.to_csv(out_dir / f"{dataset}_dtw_disagreement.csv")

    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(out_dir / f"{dataset}_distances.csv", index=False)

    dist_dis_df = pd.DataFrame(
        dist_dis_sum / N_RESAMPLES, index=DISTANCES, columns=DISTANCES
    )
    dist_dis_df.to_csv(out_dir / f"{dataset}_distance_disagreement.csv")

    full_pool_df = pd.DataFrame(full_pool_rows)
    full_pool_df.to_csv(out_dir / f"{dataset}_greedy_pool_comparison.csv", index=False)

    bag_df = pd.DataFrame(bag_rows)
    bag_df.to_csv(out_dir / f"{dataset}_bagging_diversity.csv", index=False)

    # Print concise summary for inspection
    curve_summary = dtw_curve_df.groupby("window")[
        ["loocv_acc", "test_acc"]
    ].agg(["mean", "std"])
    print(f"\n=== Case Study: {dataset} — DTW Window Curve (mean over {N_RESAMPLES} resamples) ===")
    for w, row in curve_summary.iterrows():
        print(
            f"  window={w:5.3f} | LOOCV={row[('loocv_acc', 'mean')]:.4f} (±{row[('loocv_acc', 'std')]:.4f})"
            f" | Test={row[('test_acc', 'mean')]:.4f} (±{row[('test_acc', 'std')]:.4f})"
        )

    dist_summary = dist_df.groupby("distance", as_index=False)[
        ["loocv_acc", "test_acc"]
    ].mean().sort_values("test_acc", ascending=False)
    print(f"\n=== Case Study: {dataset} — Tuned Distance Accuracy ===")
    print(dist_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n=== Case Study: {dataset} — Tuned Greedy vs Full Un-tuned Pool Greedy ===")
    print(
        full_pool_df[
            ["B_best_acc", "B_greedy_acc", "B_greedy_all_acc", "B_greedy_n", "B_greedy_all_n"]
        ]
        .mean()
        .to_string()
    )

    print(f"\n=== Case Study: {dataset} — Bagged DTW Diversity ===")
    print(
        bag_df[
            ["n_train", "mean_unique_cases", "mean_boot_acc", "bagged_acc", "full_dtw_acc", "mean_boot_disagreement"]
        ]
        .mean()
        .to_string()
    )

    # Generate multi-panel Case Study figure
    plot_case_study(
        dataset=dataset,
        dtw_curve_df=dtw_curve_df,
        dtw_dis_df=dtw_dis_df,
        dist_df=dist_df,
        out_path=out_dir / f"fig_case_study_{dataset.lower()}.pdf",
    )


def plot_case_study(
    dataset: str,
    dtw_curve_df: pd.DataFrame,
    dtw_dis_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: LOOCV vs Test accuracy across DTW warping windows
    ax = axes[0]
    grp = dtw_curve_df.groupby("window")
    windows = [str(w) for w in grp["loocv_acc"].mean().index]
    x = np.arange(len(windows))
    loocv_mean = grp["loocv_acc"].mean().values
    loocv_std = grp["loocv_acc"].std().values
    test_mean = grp["test_acc"].mean().values
    test_std = grp["test_acc"].std().values

    ax.errorbar(x, loocv_mean, yerr=loocv_std, marker="o", capsize=3, label="LOOCV accuracy")
    ax.errorbar(x, test_mean, yerr=test_std, marker="s", capsize=3, label="Test accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(windows, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("DTW Warping Window (proportion of length)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{dataset}: DTW Window Sweep", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Pairwise disagreement heatmap across DTW windows
    ax = axes[1]
    im = ax.imshow(dtw_dis_df.values, cmap="YlOrRd", vmin=0.0)
    ax.set_xticks(x)
    ax.set_yticks(x)
    ax.set_xticklabels(windows, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(windows, fontsize=7.5)
    ax.set_title(f"{dataset}: Test Disagreement Across Windows", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Disagreement rate")

    # Panel C: Per-distance LOOCV vs Test accuracy
    ax = axes[2]
    dgrp = dist_df.groupby("distance")[["loocv_acc", "test_acc"]].mean().loc[DISTANCES]
    dx = np.arange(len(DISTANCES))
    width = 0.38
    ax.bar(dx - width / 2, dgrp["loocv_acc"].values, width, label="LOOCV (tuned)")
    ax.bar(dx + width / 2, dgrp["test_acc"].values, width, label="Test (tuned)")
    ax.set_xticks(dx)
    ax.set_xticklabels(DISTANCES, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Mean Accuracy")
    ax.set_ylim(max(0.0, float(dgrp.min().min()) - 0.08), 1.0)
    ax.set_title(f"{dataset}: Tuned Distance Comparison", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    run_case_study("ArrowHead")
