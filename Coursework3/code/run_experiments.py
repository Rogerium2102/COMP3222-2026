import pandas as pd
from pathlib import Path


from main import evaluate_part_a, evaluate_part_b
from coursework3_setup import DATASETS, N_RESAMPLES, DISTANCES, GRIDS
from resampling import load_normalized_resample

def run_all_experiments(
        cache_dir: Path = Path("cache"),
        output_csv: Path = Path("results.csv"),
        m_top: int = 3,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    dtw_param_grid = GRIDS["dtw"]
    all_rows = []
    for dataset in DATASETS:
        print(f"Processing {dataset}")
        for resample_id in range(N_RESAMPLES):
            X_train, y_train, X_test, y_test = load_normalized_resample(dataset, resample_id)

            part_a_rows, tuned_dtw = evaluate_part_a(
                cache_dir=cache_dir,
                dataset=dataset,
                resample_id=resample_id,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                dtw_param_grid=dtw_param_grid,
                m=m_top,
            )
            all_rows.extend(part_a_rows)

            part_b_rows = evaluate_part_b(
                cache_dir=cache_dir,
                dataset=dataset,
                resample_id=resample_id,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                distances_dict=GRIDS,
                tuned_dtw_candidate=tuned_dtw,
            )
            all_rows.extend(part_b_rows)

    columns = [
        "dataset",
        "resample",
        "strategy",
        "accuracy",
        "balanced_accuracy",
        "train_time",
        "predict_time",
        "n_classifiers",
        "selected",
    ]
    df = pd.DataFrame(all_rows)[columns]
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} rows to {output_csv}")

if __name__ == "__main__":
    run_all_experiments(m_top = 5)