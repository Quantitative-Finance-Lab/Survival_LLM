import os
import time
from openai import OpenAI

# Initialize Client (uses OPENAI_API_KEY from environment or fallback)
client = OpenAI()

# Fold-specific epoch settings matching original experiments (Fold 1,3: 2 epochs; Fold 2,4: 1 epoch)
FOLD_EPOCHS = {1: 2, 2: 1, 3: 2, 4: 1}

def fine_tune_fold(fold, dataset_dir, results_dir):
    print(f"\n{'='*50}")
    print(f"Starting Fine-Tuning Setup for WHAS Fold {fold}")
    print(f"{'='*50}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_res_dir, exist_ok=True)

    train_file_path = os.path.join(fold_data_dir, "train_pairs_v44.jsonl")
    val_file_path = os.path.join(fold_data_dir, "val_pairs_v44.jsonl")

    print(f"Uploading {train_file_path} for GPT-4o-mini...")
    with open(train_file_path, "rb") as f:
        train_file = client.files.create(file=f, purpose="fine-tune")
    print(f"Train File ID: {train_file.id}")

    print(f"Uploading {val_file_path} for GPT-4o-mini...")
    with open(val_file_path, "rb") as f:
        val_file = client.files.create(file=f, purpose="fine-tune")
    print(f"Validation File ID: {val_file.id}")

    print("Waiting 5s for file processing...")
    time.sleep(5)

    n_epochs = FOLD_EPOCHS.get(fold, 2)
    print(f"Creating Fine-tuning Job (v44 - GPT-4o-mini) for WHAS Fold {fold} (n_epochs={n_epochs})...")
    job = client.fine_tuning.jobs.create(
        training_file=train_file.id,
        validation_file=val_file.id,
        model="gpt-4o-mini-2024-07-18",
        hyperparameters={
            "n_epochs": n_epochs,
            "batch_size": 16,
            "learning_rate_multiplier": 1
        },
        suffix=f"whas_f{fold}_v44_mini"
    )

    print(f"Job Created Successfully! Job ID: {job.id} | Status: {job.status}")

    saved_job_id_path = os.path.join(fold_res_dir, f"fine_tune_whas_fold{fold}_job_id.txt")
    with open(saved_job_id_path, "w", encoding="utf-8") as f:
        f.write(job.id)
    print(f"Job ID saved to {saved_job_id_path}")

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "whas_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "whas_4folds"))

    for fold in range(1, 5):
        fine_tune_fold(fold, dataset_dir, results_dir)

if __name__ == "__main__":
    main()
