import os
import json
import argparse
import numpy as np
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

client = OpenAI()

COLUMN_MAP = {
    'MKI67': 'Gene_MKI67', 'EGFR': 'Gene_EGFR', 'PGR': 'Gene_PGR', 'ERBB2': 'Gene_ERBB2',
    'Hormone_Treatment': 'Treatment_Hormone', 'Radiotherapy': 'Treatment_Radio', 'Chemotherapy': 'Treatment_Chemo',
    'ER_Positive': 'Gene_ER_Pos', 'Age': 'Age'
}

BLIND_MAP = {
    'Gene_MKI67': 'Marker_Alpha', 'Gene_EGFR': 'Marker_Beta', 'Gene_PGR': 'Marker_Gamma',
    'Gene_ERBB2': 'Marker_Delta', 'Treatment_Hormone': 'Tx_A', 'Treatment_Radio': 'Tx_B',
    'Treatment_Chemo': 'Tx_C', 'Gene_ER_Pos': 'Marker_Epsilon', 'Age': 'Demographic_Z'
}

def get_job_id(fold_res_dir, fold, num_pairs="1000"):
    fname = f"fine_tune_metabric_fold{fold}_{num_pairs}_job_id.txt"
    job_file_path = os.path.join(fold_res_dir, fname)
    try:
        with open(job_file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"[Fold {fold}] Job ID file not found: {job_file_path}")
        return None

def get_fine_tuned_model(job_id):
    if not job_id:
        return None
    try:
        job = client.fine_tuning.jobs.retrieve(job_id)
        if job.status == "succeeded":
            return job.fine_tuned_model
        return None
    except Exception as e:
        print(f"Error retrieving job ({job_id}): {e}")
        return None

def format_patient(row_dict, label, stage=2):
    parts = []
    for col in ['Gene_MKI67', 'Gene_ERBB2', 'Gene_ER_Pos', 'Gene_PGR', 'Gene_EGFR', 'Age', 'Treatment_Chemo', 'Treatment_Hormone', 'Treatment_Radio']:
        val = row_dict.get(col, 0)
        name = BLIND_MAP.get(col, col) if stage == 1 else col
        fmt_val = f"{val:.1f}" if col in ['Gene_ER_Pos', 'Age', 'Treatment_Chemo', 'Treatment_Hormone', 'Treatment_Radio'] else f"{val:.2f}"
        parts.append(f"{name}: {fmt_val}")
    return f"Patient {label}: {', '.join(parts)}"

def get_system_prompt(stage):
    base_prompt = (
        "You are an Oncology Specialist. Compare two Breast Cancer patients and predict valid survival time order.\n"
        "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Tumor / Age]-driven mortality factors.\n"
    )
    if stage == 1:
        return base_prompt + "Variables are anonymized. Rely on learned patterns to identify risk."
    elif stage == 2:
        return base_prompt + "Analyze molecular subtypes (ER, HER2, PGR), tumor kinetics (MKI67, EGFR), and treatment appropriateness relative to age."
    elif stage == 3:
        return base_prompt + """CONTEXT: The data comes from the METABRIC study.
Cox Proportional Hazards Model Coefficients (Approximate):
Risk Score = + 0.05 * Age + 1.00 * (if Gene_MKI67 > 6.0 [High Proliferation]) + 1.00 * (if Gene_EGFR > 6.0 [Aggressive]) + 1.50 * (if HER2-enriched) + 2.00 * (if TNBC) - 1.00 * (if Treatment_Hormone is given) + 0.50 * (if Chemo is given [Indicates severity])
INSTRUCTION: Calculate the approximate risk score for both patients using this formula. The patient with the HIGHER score has the higher risk."""
    return base_prompt

def predict_pair(model, system_prompt, row_A_dict, row_B_dict, stage):
    user_content = (
        f"Compare:\n{format_patient(row_A_dict, 'A', stage)}\n{format_patient(row_B_dict, 'B', stage)}\n"
        f"Question: Based on these clinical indicators, who is predicted to have a shorter expected survival time (higher overall mortality risk)?"
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
            temperature=0.0, max_tokens=200
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error: {e}")
        return "Error"

def parse_prediction(content):
    if content == "Error" or not content:
        return None
    if "Patient A" in content and "Patient B" not in content.split("Conclusion:")[-1]:
        return "A"
    if "Patient B" in content and "Patient A" not in content.split("Conclusion:")[-1]:
        return "B"
    if "Conclusion: Patient A" in content:
        return "A"
    if "Conclusion: Patient B" in content:
        return "B"
    return None

def score_match(model, stage, p1_idx, p2_idx, row1, row2, cache_dict):
    match_id = f"{min(p1_idx, p2_idx)}_{max(p1_idx, p2_idx)}"
    if match_id in cache_dict:
        return match_id, p1_idx, p2_idx, cache_dict[match_id]

    sys_prompt = get_system_prompt(stage)
    is_p1_A = p1_idx < p2_idx
    row_A = row1 if is_p1_A else row2
    row_B = row2 if is_p1_A else row1

    ans = predict_pair(model, sys_prompt, row_A.to_dict(), row_B.to_dict(), stage)
    pred = parse_prediction(ans)

    winner = None
    if pred == "A":
        winner = p1_idx if is_p1_A else p2_idx
    elif pred == "B":
        winner = p2_idx if is_p1_A else p1_idx

    return match_id, p1_idx, p2_idx, winner

def evaluate_c_index(scores_dict, target_df):
    indices = list(scores_dict.keys())
    correct = 0
    valid_pairs = 0

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            idx1, idx2 = indices[i], indices[j]
            r1, r2 = target_df.loc[idx1], target_df.loc[idx2]
            t1, e1 = r1['duration'], r1['event']
            t2, e2 = r2['duration'], r2['event']

            target = None
            if e1 == 1 and e2 == 1:
                target = "A" if t1 < t2 else "B"
            elif e1 == 1 and e2 == 0 and t1 < t2:
                target = "A"
            elif e1 == 0 and e2 == 1 and t2 < t1:
                target = "B"

            if target:
                valid_pairs += 1
                s1, s2 = scores_dict[idx1], scores_dict[idx2]
                if s1 > s2 and target == "A":
                    correct += 1
                elif s2 > s1 and target == "B":
                    correct += 1
                elif s1 == s2:
                    correct += 0.5

    return correct / valid_pairs if valid_pairs > 0 else 0

def evaluate_fold(fold, dataset_dir, results_dir, num_pairs="1000"):
    print(f"\n{'='*60}")
    print(f"   STARTING METABRIC TOURNAMENT EVALUATION - FOLD {fold} ({num_pairs} pairs)")
    print(f"{'='*60}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_res_dir, exist_ok=True)

    test_df = pd.read_csv(os.path.join(fold_data_dir, "test.csv")).rename(columns=COLUMN_MAP)
    patient_indices = test_df.index.tolist()
    all_pairs = list(combinations(patient_indices, 2))
    print(f"Loaded {len(patient_indices)} patients ({len(all_pairs)} matches per stage).")

    job_id = get_job_id(fold_res_dir, fold, num_pairs=num_pairs)
    fine_tuned_model = None

    stage_results = {}

    for stage in [1, 2, 3]:
        print(f"\n--- [Fold {fold}] Running Stage {stage} ---")
        cache_file = os.path.join(fold_res_dir, f"matches_metabric_fold{fold}_{num_pairs}_tournament_stage{stage}.json")
        cache_matches = {}
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cache_matches = json.load(f)
            except Exception:
                pass

        missing_pairs = [(p1, p2) for (p1, p2) in all_pairs if f"{min(p1,p2)}_{max(p1,p2)}" not in cache_matches]

        if missing_pairs:
            if not fine_tuned_model:
                fine_tuned_model = get_fine_tuned_model(job_id)
                if not fine_tuned_model:
                    print(f"[Fold {fold}] Model not available for live queries. Skipping uncached matches.")
                    continue
                print(f"Using Fine-Tuned Model: {fine_tuned_model}")

            print(f"Playing {len(missing_pairs)} remaining matches...")
            with ThreadPoolExecutor(max_workers=20) as executor:
                futures = {
                    executor.submit(
                        score_match, fine_tuned_model, stage,
                        p1, p2, test_df.loc[p1], test_df.loc[p2], cache_matches
                    ): (p1, p2) for (p1, p2) in missing_pairs
                }
                completed = 0
                for future in as_completed(futures):
                    match_id, p1, p2, winner = future.result()
                    cache_matches[match_id] = winner
                    completed += 1
                    if completed % 100 == 0:
                        print(f"Played {completed}/{len(missing_pairs)} matches")
                    if completed % 500 == 0:
                        with open(cache_file, "w", encoding="utf-8") as f:
                            json.dump(cache_matches, f)

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_matches, f)

        patient_scores = {idx: 0.0 for idx in patient_indices}
        for match_id, winner in cache_matches.items():
            if winner is not None:
                if int(winner) in patient_scores:
                    patient_scores[int(winner)] += 1
            else:
                p1, p2 = map(int, match_id.split("_"))
                if p1 in patient_scores: patient_scores[p1] += 0.5
                if p2 in patient_scores: patient_scores[p2] += 0.5

        c_index = evaluate_c_index(patient_scores, test_df)
        print(f"[Fold {fold}] Stage {stage} Tournament C-index: {c_index:.4f}")
        stage_results[f"Stage {stage}"] = c_index

        ranked_df = pd.DataFrame([
            {
                "PatientID": idx,
                "WinScore": score,
                "Duration": test_df.loc[idx, 'duration'],
                "Event": test_df.loc[idx, 'event']
            }
            for idx, score in patient_scores.items()
        ]).sort_values(by="WinScore", ascending=False)
        ranked_df.to_csv(
            os.path.join(fold_res_dir, f"ranking_metabric_fold{fold}_{num_pairs}_tournament_stage{stage}.csv"),
            index=False
        )

    return stage_results

def main():
    parser = argparse.ArgumentParser(description="Evaluate METABRIC 4-Folds Pairwise Ranking Tournament")
    parser.add_argument("--num-pairs", default="1000", choices=["1000", "2000", "3000"], help="Training pair count variant to evaluate")
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4], help="Folds to evaluate (default: 1 2 3 4)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "metabric_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "metabric_4folds"))

    all_fold_results = []
    for fold in args.folds:
        res = evaluate_fold(fold, dataset_dir, results_dir, num_pairs=args.num_pairs)
        row = {"Fold": f"Fold {fold}"}
        row.update(res)
        all_fold_results.append(row)

    print(f"\n{'='*60}")
    print(f"   METABRIC 4-FOLDS TOURNAMENT C-INDEX SUMMARY ({args.num_pairs} pairs)")
    print(f"{'='*60}")
    summary_df = pd.DataFrame(all_fold_results)
    print(summary_df.to_string(index=False))

    agg_out = os.path.join(results_dir, f"metabric_llm_tournament_4folds_{args.num_pairs}_summary.csv")
    summary_df.to_csv(agg_out, index=False)
    print(f"\nSaved 4-fold summary to {agg_out}")

if __name__ == "__main__":
    main()
