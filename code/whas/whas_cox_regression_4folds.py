import os
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter

def run_cox_regression(train_df, val_df, test_df, fold_name):
    print(f"\n{'='*50}")
    print(f"Running Cox Regression for {fold_name}")
    print(f"{'='*50}")
    print(f"Train size: {len(train_df)} | Val size: {len(val_df)} | Test size: {len(test_df)}")

    cph = CoxPHFitter()
    print("Fitting model on Train data...")
    try:
        cph.fit(train_df, duration_col='duration', event_col='event')
    except Exception as e:
        print(f"Standard fit failed ({e}), retrying with penalizer=0.01...")
        cph = CoxPHFitter(penalizer=0.01)
        cph.fit(train_df, duration_col='duration', event_col='event')

    cph.print_summary()

    train_c = cph.score(train_df, scoring_method="concordance_index")
    val_c = cph.score(val_df, scoring_method="concordance_index")
    test_c = cph.score(test_df, scoring_method="concordance_index")

    print(f"\nPerformance Metrics ({fold_name}):")
    print(f"  -> Train C-index: {train_c:.5f}")
    print(f"  -> Val C-index:   {val_c:.5f}")
    print(f"  -> Test C-index:  {test_c:.5f}")

    return train_c, val_c, test_c

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "whas_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "whas_4folds"))
    os.makedirs(results_dir, exist_ok=True)

    results = []
    print(f"Starting Cox Regression across 4 WHAS folds...\nDataset Path: {dataset_dir}")

    for fold in range(1, 5):
        fold_dir = os.path.join(dataset_dir, f"fold_{fold}")
        train_path = os.path.join(fold_dir, "train.csv")
        val_path = os.path.join(fold_dir, "val.csv")
        test_path = os.path.join(fold_dir, "test.csv")

        if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
            print(f"Missing data files in {fold_dir}. Skipping fold {fold}.")
            continue

        train_df = pd.read_csv(train_path).dropna()
        val_df = pd.read_csv(val_path).dropna()
        test_df = pd.read_csv(test_path).dropna()

        fold_name = f"Fold {fold}"
        train_c, val_c, test_c = run_cox_regression(train_df, val_df, test_df, fold_name)

        results.append({
            'Fold': fold_name,
            'Train C-index': train_c,
            'Val C-index': val_c,
            'Test C-index': test_c
        })

    print("\n" + "="*50)
    print("Aggregate Results across 4 WHAS Folds (Cox Regression)")
    print("="*50)

    if results:
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        print("\n--- Average C-index ---")
        print(f"Train: {results_df['Train C-index'].mean():.5f} ± {results_df['Train C-index'].std():.5f}")
        print(f"Val:   {results_df['Val C-index'].mean():.5f} ± {results_df['Val C-index'].std():.5f}")
        print(f"Test:  {results_df['Test C-index'].mean():.5f} ± {results_df['Test C-index'].std():.5f}")

        output_csv = os.path.join(results_dir, "whas_cox_regression_4folds_results.csv")
        results_df.to_csv(output_csv, index=False)
        print(f"\nSaved summary results to {output_csv}")

if __name__ == "__main__":
    main()
