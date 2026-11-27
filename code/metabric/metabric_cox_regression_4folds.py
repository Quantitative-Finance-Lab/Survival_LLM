import os
import pandas as pd
from lifelines import CoxPHFitter

def run_cox_regression(train_df, val_df, test_df, fold_name):
    print(f"\n{'='*50}")
    print(f"Running Cox Regression for METABRIC {fold_name}")
    print(f"{'='*50}")
    print(f"Dataset shape -> Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

    cph = CoxPHFitter()
    cph.fit(train_df, duration_col='duration', event_col='event')
    cph.print_summary()

    train_c = cph.concordance_index_
    val_c = cph.score(val_df, scoring_method="concordance_index")
    test_c = cph.score(test_df, scoring_method="concordance_index")

    print(f"\nPerformance Metric ({fold_name}):")
    print(f"  -> Train C-index: {train_c:.5f}")
    print(f"  -> Val C-index:   {val_c:.5f}")
    print(f"  -> Test C-index:  {test_c:.5f}")

    return train_c, val_c, test_c

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "metabric_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "metabric_4folds"))
    os.makedirs(results_dir, exist_ok=True)

    results = []
    print(f"Starting Cox Regression across 4 METABRIC folds...\nDataset Path: {dataset_dir}")

    for fold in range(1, 5):
        fold_dir = os.path.join(dataset_dir, f"fold_{fold}")
        train_path = os.path.join(fold_dir, "train.csv")
        val_path = os.path.join(fold_dir, "val.csv")
        test_path = os.path.join(fold_dir, "test.csv")

        if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
            print(f"Missing data files in {fold_dir}. Skipping fold {fold}.")
            continue

        df_train = pd.read_csv(train_path).dropna()
        df_val = pd.read_csv(val_path).dropna()
        df_test = pd.read_csv(test_path).dropna()

        fold_name = f"Fold {fold}"
        train_c, val_c, test_c = run_cox_regression(df_train, df_val, df_test, fold_name)
        results.append({
            'Fold': fold_name,
            'Train C-index': train_c,
            'Val C-index': val_c,
            'Test C-index': test_c
        })

    print("\n" + "="*50)
    print("Aggregate Results across 4 METABRIC Folds (Cox Regression)")
    print("="*50)

    if results:
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        print("\n--- Average C-index ---")
        print(f"Train: {results_df['Train C-index'].mean():.5f} ± {results_df['Train C-index'].std():.5f}")
        print(f"Val:   {results_df['Val C-index'].mean():.5f} ± {results_df['Val C-index'].std():.5f}")
        print(f"Test:  {results_df['Test C-index'].mean():.5f} ± {results_df['Test C-index'].std():.5f}")

        output_csv = os.path.join(results_dir, "metabric_cox_regression_4folds_results.csv")
        results_df.to_csv(output_csv, index=False)
        print(f"\nSaved summary results to {output_csv}")

if __name__ == "__main__":
    main()
