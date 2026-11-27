import os
import argparse
from openai import OpenAI

client = OpenAI()

def fine_tune_fold(fold, dataset_dir, results_dir, num_pairs="1000"):
    print(f"\n{'='*50}")
    print(f"Starting Fine-Tuning Job for METABRIC Fold {fold} ({num_pairs} pairs)")
    print(f"{'='*50}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_res_dir, exist_ok=True)

    train_filename = f"train_pairs_{num_pairs}.jsonl"
    job_id_filename = f"fine_tune_metabric_fold{fold}_{num_pairs}_job_id.txt"
    suffix = f"metabric-fold{fold}-{num_pairs}pairs"

    train_path = os.path.join(fold_data_dir, train_filename)
    val_path = os.path.join(fold_data_dir, "val_pairs_400.jsonl")

    print(f"Uploading training file ({train_path})...")
    with open(train_path, "rb") as f:
        training_response = client.files.create(file=f, purpose="fine-tune")
    training_file_id = training_response.id
    print(f"Training File ID: {training_file_id}")

    print(f"Uploading validation file ({val_path})...")
    with open(val_path, "rb") as f:
        validation_response = client.files.create(file=f, purpose="fine-tune")
    validation_file_id = validation_response.id
    print(f"Validation File ID: {validation_file_id}")

    print(f"Starting fine-tuning job (Fold {fold}, {num_pairs} pairs)...")
    response = client.fine_tuning.jobs.create(
        training_file=training_file_id,
        validation_file=validation_file_id,
        model="gpt-4o-mini-2024-07-18",
        hyperparameters={
            "n_epochs": 2,
            "batch_size": 16,
            "learning_rate_multiplier": 1
        },
        suffix=suffix
    )

    job_id = response.id
    print(f"Fine-tuning Job ID: {job_id}")

    job_file_path = os.path.join(fold_res_dir, job_id_filename)
    with open(job_file_path, "w", encoding="utf-8") as f:
        f.write(job_id)
    print(f"Saved Job ID to {job_file_path}")

def main():
    parser = argparse.ArgumentParser(description="Fine-tune OpenAI GPT-4o-mini across 4 METABRIC folds")
    parser.add_argument("--num-pairs", default="1000", choices=["1000", "2000", "3000"], help="Training pair count (1000, 2000, or 3000)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "metabric_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "metabric_4folds"))

    for fold in range(1, 5):
        fine_tune_fold(fold, dataset_dir, results_dir, num_pairs=args.num_pairs)

if __name__ == "__main__":
    main()
