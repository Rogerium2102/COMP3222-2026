import time
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from resampling import load_or_calculate_cache
from coursework3_greedy import greedy_select
import numpy as np
from pathlib import Path

def predict_1nn_test(d_test: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    nn_indices = np.argmin(d_test, axis=1)
    return y_train[nn_indices]

def predict_1nn_loocv(d_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    d = d_train.copy()
    np.fill_diagonal(d, np.inf)
    nn_indices = np.argmin(d, axis=1)
    return y_train[nn_indices]

def preds_one_hot(preds: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return (preds[:, None] == classes[None, :]).astype(np.float64)

def ensemble_vote(
        pred_list: list[np.ndarray],
        y_train: np.ndarray,
        weights: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    classes = np.unique(y_train)
    n_samples = len(pred_list[0])
    vote_totals = np.zeros((n_samples, len(classes)), dtype=np.float64)

    if weights is None:
        weights = np.ones(len(pred_list), dtype=np.float64)
    for preds, w in zip(pred_list, weights):
        vote_totals += w * preds_one_hot(preds, classes)
    winning_col_indices = np.argmax(vote_totals, axis=1)
    return classes[winning_col_indices]


def format_result_row(
        dataset: str,
        resample_id: int,
        strategy: str,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        train_time: float,
        predict_time: float,
        n_classifiers: int,
        selected: str
) -> dict:
    return {
        "dataset": dataset,
        "resample": resample_id,
        "strategy": strategy,
        "accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
        "balanced_accuracy": f"{balanced_accuracy_score(y_test, y_pred):.4f}",
        "train_time": train_time,
        "predict_time": predict_time,
        "n_classifiers": n_classifiers,
        "selected": selected
    }

def evaluate_part_a(
        cache_dir: Path,
        dataset: str,
        resample_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dtw_param_grid: list[dict],
        m: int,
) -> tuple[list[dict], dict]:
    k = len(dtw_param_grid)
    assert 1 <= m <= k

    window_labels = [str(p.get("window", "full")) for p in dtw_param_grid]

    d_trains, d_tests = [], []
    train_mat_times, test_mat_times = [], []
    loocv_preds, loocv_accs, test_preds = [], [], []
    loocv_eval_times, test_eval_times = [], []

    for param_dict in dtw_param_grid:
        d_tr, d_te, tr_t, te_t = load_or_calculate_cache(
            cache_dir, dataset, resample_id, param_dict, "dtw", X_train, X_test
        )
        d_trains.append(d_tr)
        d_tests.append(d_te)
        train_mat_times.append(tr_t)
        test_mat_times.append(te_t)

        t0 = time.perf_counter()
        p_loocv = predict_1nn_loocv(d_tr, y_train)
        acc = accuracy_score(y_train, p_loocv)
        loocv_eval_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        p_test = predict_1nn_test(d_te, y_train)
        test_eval_times.append(time.perf_counter() - t0)

        loocv_accs.append(acc)
        loocv_preds.append(p_loocv)
        test_preds.append(p_test)

    rows = []
    rows.append(
        format_result_row(
            dataset,
            resample_id,
            strategy="A_full",
            y_test=y_test,
            y_pred=test_preds[-1],
            train_time=0.0,
            predict_time=test_mat_times[-1] + test_eval_times[-1],
            n_classifiers=1,
            selected=window_labels[-1],
        )
    )

    best_idx = int(np.argmax(loocv_accs))
    total_grid_train_time = sum(train_mat_times) + sum(loocv_eval_times)
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="A_tuned",
            y_test=y_test,
            y_pred=test_preds[best_idx],
            train_time=total_grid_train_time,
            predict_time=test_mat_times[best_idx] + test_eval_times[best_idx],
            n_classifiers=1,
            selected=window_labels[best_idx],
        )
    )

    t0 = time.perf_counter()
    y_pred_grid = ensemble_vote(test_preds, y_train, weights=None)
    grid_vote_time = time.perf_counter() - t0
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="A_grid",
            y_test=y_test,
            y_pred=y_pred_grid,
            train_time=0.0,
            predict_time=sum(test_mat_times) + sum(test_eval_times) + grid_vote_time,
            n_classifiers=k,
            selected="+".join(window_labels),
        )
    )

    ranked_indices = np.argsort(-np.array(loocv_accs), kind="stable")
    top_m_indicies = ranked_indices[:m]

    t0 = time.perf_counter()
    y_pred_top_m = ensemble_vote([test_preds[i] for i in top_m_indicies], y_train, weights=None)
    top_m_vote_time = time.perf_counter() - t0
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="A_top_m",
            y_test=y_test,
            y_pred=y_pred_top_m,
            train_time=total_grid_train_time,
            predict_time=sum(test_mat_times[i] for i in top_m_indicies)
                         + sum(test_eval_times[i] for i in top_m_indicies)
                         + top_m_vote_time,
            n_classifiers=m,
            selected="+".join(window_labels[i] for i in top_m_indicies),
        )
    )

    rng = np.random.default_rng(seed=resample_id)
    n_train = len(y_train)
    d_te_full = d_tests[-1]

    t0 = time.perf_counter()
    boot_indices = [rng.choice(n_train, size=n_train, replace=True) for _ in range(k)]
    bag_train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    bag_preds = []
    for b_idx in boot_indices:
        nn_in_boot = np.argmin(d_te_full[:, b_idx], axis=1)
        bag_preds.append(y_train[b_idx[nn_in_boot]])
    y_pred_bagged = ensemble_vote(bag_preds, y_train, weights=None)
    bag_eval_time = time.perf_counter() - t0

    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="A_bagged",
            y_test=y_test,
            y_pred=y_pred_bagged,
            train_time=bag_train_time,
            predict_time=test_mat_times[-1] + bag_eval_time,
            n_classifiers=k,
            selected="+".join([window_labels[-1]] * k),
        )
    )

    tuned_dtw_candidate = {
        "method" : "dtw",
        "best_param": dtw_param_grid[best_idx],
        "loocv_pred": loocv_preds[best_idx],
        "loocv_acc": loocv_accs[best_idx],
        "test_pred": test_preds[best_idx],
        "tune_train_time": total_grid_train_time,
        "test_pred_time": test_mat_times[best_idx] + test_eval_times[best_idx],
    }

    return rows, tuned_dtw_candidate

def evaluate_part_b(
        cache_dir: Path,
        dataset: str,
        resample_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        distances_dict: dict[str, list[dict]],
        tuned_dtw_candidate: dict,
) -> list[dict]:
    candidate_pool = []

    for method, param_grid in distances_dict.items():
        if method == "dtw":
            candidate_pool.append(tuned_dtw_candidate)
            continue
        loocv_preds, loocv_accs, test_preds = [], [], []
        train_mat_times, test_mat_times = [], []
        loocv_eval_times, test_eval_times = [], []

        for param_dict in param_grid:
            D_tr, D_te, tr_t, te_t = load_or_calculate_cache(
                cache_dir, dataset, resample_id, param_dict, method, X_train, X_test
            )
            train_mat_times.append(tr_t)
            test_mat_times.append(te_t)

            t0 = time.perf_counter()
            p_loocv = predict_1nn_loocv(D_tr, y_train)
            acc = accuracy_score(y_train, p_loocv)
            loocv_eval_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_test = predict_1nn_test(D_te, y_train)
            test_eval_times.append(time.perf_counter() - t0)

            loocv_preds.append(p_loocv)
            loocv_accs.append(acc)
            test_preds.append(p_test)

        best_idx = np.argmax(loocv_accs)
        candidate_pool.append({
            "method": method,
            "best_param": param_grid[best_idx],
            "loocv_pred": loocv_preds[best_idx],
            "loocv_acc": loocv_accs[best_idx],
            "test_pred": test_preds[best_idx],
            "tune_train_time": sum(train_mat_times) + sum(loocv_eval_times),
            "test_pred_time": test_mat_times[best_idx] + test_eval_times[best_idx],
        })

    pool_tune_time = sum(c["tune_train_time"] for c in candidate_pool)
    pool_loocv_accs = [c["loocv_acc"] for c in candidate_pool]
    pool_loocv_preds = [c["loocv_pred"] for c in candidate_pool]
    pool_test_preds = [c["test_pred"] for c in candidate_pool]
    pool_names = [c["method"] for c in candidate_pool]

    rows = []

    best_dist_idx = int(np.argmax(pool_loocv_accs))
    best_cand = candidate_pool[best_dist_idx]
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="B_best",
            y_test=y_test,
            y_pred=best_cand["test_pred"],
            train_time=pool_tune_time,
            predict_time=best_cand["test_pred_time"],
            n_classifiers=1,
            selected=best_cand["method"],
        )
    )

    t0 = time.perf_counter()
    y_pred_full = ensemble_vote(pool_test_preds, y_train, weights=None)
    full_vote_time = time.perf_counter() - t0
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="B_full",
            y_test=y_test,
            y_pred=y_pred_full,
            train_time=pool_tune_time,
            predict_time=sum(c["test_pred_time"] for c in candidate_pool) + full_vote_time,
            n_classifiers=len(candidate_pool),
            selected="+".join(pool_names),
        )
    )

    t0 = time.perf_counter()
    y_pred_weighted = ensemble_vote(pool_test_preds, y_train, weights=pool_loocv_accs)
    weighted_vote_time = time.perf_counter() - t0
    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="B_weighted",
            y_test=y_test,
            y_pred=y_pred_weighted,
            train_time=pool_tune_time,
            predict_time=sum(c["test_pred_time"] for c in candidate_pool) + weighted_vote_time,
            n_classifiers=len(candidate_pool),
            selected="+".join(pool_names),
        )
    )

    loocv_matrix = np.vstack(pool_loocv_preds)

    t0 = time.perf_counter()
    selected_idx, _ = greedy_select(loocv_matrix, y_train, np.unique(y_train))
    greedy_select_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred_greedy = ensemble_vote(
        [pool_test_preds[i] for i in selected_idx], y_train, weights=None
    )
    greedy_vote_time = time.perf_counter() - t0

    rows.append(
        format_result_row(
            dataset=dataset,
            resample_id=resample_id,
            strategy="B_greedy",
            y_test=y_test,
            y_pred=y_pred_greedy,
            train_time=pool_tune_time + greedy_select_time,
            predict_time=sum(candidate_pool[i]["test_pred_time"] for i in selected_idx) + greedy_vote_time,
            n_classifiers=len(selected_idx),
            selected="+".join(pool_names[i] for i in selected_idx),
        )
    )

    return rows
