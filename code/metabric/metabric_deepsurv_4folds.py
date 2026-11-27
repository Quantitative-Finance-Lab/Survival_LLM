import os
import warnings
import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

def run_deepsurv(df_train, df_val, df_test, fold_name):
    print(f"\n{'='*50}")
    print(f"Running DeepSurv for METABRIC {fold_name}")
    print(f"{'='*50}")
    print(f"Data Split Shapes -> Train: {df_train.shape}, Val: {df_val.shape}, Test: {df_test.shape}")

    cols_standardize = [c for c in df_train.columns if c not in ['duration', 'event']]
    scaler = StandardScaler()

    x_train = scaler.fit_transform(df_train[cols_standardize]).astype('float32')
    x_val = scaler.transform(df_val[cols_standardize]).astype('float32')
    x_test = scaler.transform(df_test[cols_standardize]).astype('float32')

    get_target = lambda df: (df['duration'].values.astype('float32'), df['event'].values.astype('float32'))
    y_train = get_target(df_train)
    y_val = get_target(df_val)
    durations_test, events_test = get_target(df_test)

    in_features = x_train.shape[1]
    net = tt.practical.MLPVanilla(
        in_features, [32, 32], 1, batch_norm=True, dropout=0.1, output_bias=False
    )

    model = CoxPH(net, tt.optim.Adam)
    batch_size = 256
    lrfinder = model.lr_finder(x_train, y_train, batch_size, tolerance=10)
    best_lr = lrfinder.get_best_lr()
    print(f"Best LR suggested: {best_lr}")
    model.optimizer.set_lr(best_lr)

    epochs = 512
    callbacks = [tt.cb.EarlyStopping()]

    print("Starting Training...")
    model.fit(
        x_train, y_train,
        batch_size, epochs,
        callbacks,
        val_data=(x_val, y_val),
        verbose=False,
        val_batch_size=batch_size
    )

    _ = model.compute_baseline_hazards()

    def _evaluate(x, d, e):
        surv = model.predict_surv_df(x)
        ev = EvalSurv(surv, d, e, censor_surv='km')
        return ev.concordance_td()

    train_c = _evaluate(x_train, y_train[0], y_train[1])
    val_c = _evaluate(x_val, y_val[0], y_val[1])
    test_c = _evaluate(x_test, durations_test, events_test)

    print(f"\nPerformance Metrics ({fold_name}):")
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
    print(f"Starting DeepSurv across 4 METABRIC folds...\nDataset Path: {dataset_dir}")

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
        train_c, val_c, test_c = run_deepsurv(df_train, df_val, df_test, fold_name)
        results.append({
            'Fold': fold_name,
            'Train C-index': train_c,
            'Val C-index': val_c,
            'Test C-index': test_c
        })

    print("\n" + "="*50)
    print("Aggregate Results across 4 METABRIC Folds (DeepSurv)")
    print("="*50)

    if results:
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        print("\n--- Average C-index ---")
        print(f"Train: {results_df['Train C-index'].mean():.5f} ± {results_df['Train C-index'].std():.5f}")
        print(f"Val:   {results_df['Val C-index'].mean():.5f} ± {results_df['Val C-index'].std():.5f}")
        print(f"Test:  {results_df['Test C-index'].mean():.5f} ± {results_df['Test C-index'].std():.5f}")

        output_csv = os.path.join(results_dir, "metabric_deepsurv_4folds_results.csv")
        results_df.to_csv(output_csv, index=False)
        print(f"\nSaved summary results to {output_csv}")

if __name__ == "__main__":
    main()
