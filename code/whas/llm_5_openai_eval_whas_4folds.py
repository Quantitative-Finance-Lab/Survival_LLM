import os
import json
import time
import argparse
import numpy as np
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations

client = OpenAI()

BLIND_MAP = {
    'afb': 'Condition_A',
    'av3': 'Condition_B',
    'sho': 'Condition_C',
    'chf': 'Condition_D',
    'cvd': 'Condition_E',
    'miord': 'Event_Category',
    'mitype': 'Event_Subcategory',
    'age': 'Demographic_A',
    'gender': 'Demographic_B',
    'bmi': 'Metric_Alpha',
    'hr': 'Metric_Beta',
    'sysbp': 'Metric_Gamma',
    'diasbp': 'Metric_Delta'
}

def get_job_id(fold_res_dir, fold):
    job_file_path = os.path.join(fold_res_dir, f"fine_tune_whas_fold{fold}_job_id.txt")
    try:
        with open(job_file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"[Fold {fold}] Job ID file not found at {job_file_path}.")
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

def format_patient(row, label, stage=2):
    parts = []
    if stage == 1:
        for col in ['afb', 'av3', 'sho', 'chf', 'cvd', 'miord', 'mitype', 'age', 'gender', 'bmi', 'hr', 'sysbp', 'diasbp']:
            name = BLIND_MAP[col]
            val = row.get(col, 0)
            if col in ['age', 'bmi', 'hr', 'sysbp', 'diasbp']:
                parts.append(f"{name}: {val:.1f}")
            elif col == 'miord':
                parts.append(f"{name}: {'Type_1' if val == 1.0 else 'Type_0'}")
            elif col == 'mitype':
                parts.append(f"{name}: {'Sub_1' if val == 1.0 else ('Sub_2' if val == 2.0 else 'Sub_0')}")
            else:
                parts.append(f"{name}: {'Yes' if val == 1.0 else 'No'}")
    else:
        parts.append(f"Atrial_Fibrillation: {'Yes' if row.get('afb', 0) == 1.0 else 'No'}")
        parts.append(f"Complete_Heart_Block: {'Yes' if row.get('av3', 0) == 1.0 else 'No'}")
        parts.append(f"Cardiogenic_Shock: {'Yes' if row.get('sho', 0) == 1.0 else 'No'}")
        parts.append(f"Congestive_Heart_Failure: {'Yes' if row.get('chf', 0) == 1.0 else 'No'}")
        parts.append(f"History_CVD: {'Yes' if row.get('cvd', 0) == 1.0 else 'No'}")
        parts.append(f"MI_Order: {'Recurrent' if row.get('miord', 0) == 1.0 else 'First'}")
        parts.append(f"MI_Type: {'Q-wave' if row.get('mitype', 0) == 1.0 else ('Not Q-wave' if row.get('mitype', 0) == 2.0 else 'Indeterminate')}")
        parts.append(f"Age: {row.get('age', 0):.1f}")
        parts.append(f"Gender: {'Female' if row.get('gender', 0) == 1.0 else 'Male'}")
        parts.append(f"BMI: {row.get('bmi', 0):.1f}")
        parts.append(f"Heart_Rate: {row.get('hr', 0):.1f}")
        parts.append(f"Systolic_BP: {row.get('sysbp', 0):.1f}")
        parts.append(f"Diastolic_BP: {row.get('diasbp', 0):.1f}")

    return f"Patient {label}:\n" + "\n".join(["- " + p for p in parts])

def get_system_prompt(stage, version="v44"):
    base_prompt = (
        "You are a Cardiology Specialist. Compare two Myocardial Infarction patients and predict valid survival time order.\n"
        "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Acute Cardiac / Frailty/Vitals / Mixed / Unmeasured]-driven mortality factors.\n"
    )
    if stage == 1:
        return base_prompt + "Variables are anonymized. Rely on learned patterns to identify risk."
    elif stage == 2:
        return base_prompt + "Analyze acute cardiac severity (MI order/type, complications like CHF, Shock, AFib, Heart Block), vitals (HR, BP) and frailty (Age, BMI)."
    elif stage == 3:
        if version == "v55":
            cox_context = """
CONTEXT: The data comes from the WHAS500 study.
Risk Score Approximation based on Fold 2 Cox Regression:
  - 0.233 * (1 if Atrial_Fibrillation is Yes else 0)
  + 0.044 * Age
  - 0.213 * (1 if Complete_Heart_Block is Yes else 0)
  - 0.039 * BMI
  + 0.422 * (1 if Congestive_Heart_Failure is Yes else 0)
  + 0.090 * (1 if History_CVD is Yes else 0)
  - 0.015 * Diastolic_BP
  - 0.537 * (1 if Gender is Female else 0)
  + 0.028 * Heart_Rate
  + 0.313 * (1 if MI_Order is Recurrent else 0)
  - 0.557 * (1 if MI_Type is Q-wave else 2 if Not Q-wave else 0)
  + 1.515 * (1 if Cardiogenic_Shock is Yes else 0)
  - 0.006 * Systolic_BP
  
INSTRUCTION: Calculate the approximate risk score for both patients using this formula. The patient with the HIGHER score has the higher risk.
"""
        else:
            cox_context = """
CONTEXT: The data comes from the WHAS500 study.
Risk Score Approximation based on clinical severity mapping:
  + 4.00 * (if Cardiogenic Shock)
  + 3.00 * (if Congestive Heart Failure)
  + 2.00 * (if Recurrent MI)
  + 2.00 * (if Complete Heart Block)
  + 1.50 * (if Atrial Fibrillation)
  + 1.00 * (if History of CVD)
  + 0.50 * (if Q-wave MI)
  + 3.00 * (if Age > 80) else + 2.00 * (if Age > 70) else + 1.00 * (if Age > 60)
  + 3.00 * (if Systolic BP < 90)
  + 1.00 * (if Heart Rate > 100)
  + 1.50 * (if BMI < 18.5)
  + 1.00 * (if BMI >= 35.0)
  
INSTRUCTION: Calculate the approximate risk score for both patients using this formula. The patient with the HIGHER score has the higher risk.
"""
        return base_prompt + cox_context
    return base_prompt

def predict_pair(model, system_prompt, row_A_dict, row_B_dict, stage, max_retries=5):
    user_content = (
        f"Compare these two myocardial infarction patients:\n\n"
        f"{format_patient(row_A_dict, 'A', stage)}\n\n"
        f"{format_patient(row_B_dict, 'B', stage)}\n\n"
        f"Question: Based on these clinical indicators, who is predicted to have a shorter expected survival time (higher overall mortality risk)?"
    )
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
                temperature=0.0
            )
            return response.choices[0].message.content
        except Exception as e:
            wait_time = (2 ** attempt) + np.random.uniform(0, 1)
            print(f"Error calling LLM (Attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_time:.1f}s...")
            time.sleep(wait_time)
    return "Error"

def parse_prediction(content):
    if content == "Error" or content is None:
        return None
    if "Patient A" in content and "Patient B" not in content.split("Conclusion:")[-1]:
        return "A"
    if "Patient B" in content and "Patient A" not in content.split("Conclusion:")[-1]:
        return "B"
    if "Conclusion: Patient A" in content:
        return "A"
    if "Conclusion: Patient B" in content:
        return "B"
    if "High Risk: Patient A" in content:
        return "A"
    if "High Risk: Patient B" in content:
        return "B"
    return None

def score_match(model, stage, p1_idx, p2_idx, row1, row2, cache_dict, version="v44"):
    match_id = f"{min(p1_idx, p2_idx)}_{max(p1_idx, p2_idx)}"
    if match_id in cache_dict:
        return match_id, p1_idx, p2_idx, cache_dict[match_id]

    sys_prompt = get_system_prompt(stage, version=version)
    if p1_idx < p2_idx:
        ans = parse_prediction(predict_pair(model, sys_prompt, row1, row2, stage))
        winner_idx = p1_idx if ans == "A" else (p2_idx if ans == "B" else None)
    else:
        ans = parse_prediction(predict_pair(model, sys_prompt, row2, row1, stage))
        winner_idx = p2_idx if ans == "A" else (p1_idx if ans == "B" else None)

    return match_id, p1_idx, p2_idx, winner_idx

def evaluate_c_index_from_ranking(ranked_indices, df):
    N = len(ranked_indices)
    scores = {idx: N - i for i, idx in enumerate(ranked_indices)}
    correct = 0
    valid_pairs = 0
    indices = df.index.tolist()

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            idx1, idx2 = indices[i], indices[j]
            r1, r2 = df.loc[idx1], df.loc[idx2]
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
                s1, s2 = scores[idx1], scores[idx2]
                if s1 > s2 and target == "A":
                    correct += 1
                elif s2 > s1 and target == "B":
                    correct += 1
                elif s1 == s2:
                    correct += 0.5

    return correct / valid_pairs if valid_pairs > 0 else 0

def evaluate_fold(fold, dataset_dir, results_dir, version="v44"):
    print(f"\n{'='*60}")
    print(f"   STARTING WHAS TOURNAMENT EVALUATION - FOLD {fold} ({version})")
    print(f"{'='*60}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_res_dir, exist_ok=True)

    test_df = pd.read_csv(os.path.join(fold_data_dir, "test.csv"))
    print(f"Loaded {len(test_df)} patients for Fold {fold} Test Set.")

    job_id = get_job_id(fold_res_dir, fold)
    model_id = None

    indices = test_df.index.tolist()
    all_pairs = list(combinations(indices, 2))
    results_summary = {}

    for stage in [1, 2, 3]:
        print(f"\n--- [Fold {fold}] Running Stage {stage} Tournament ---")
        cache_file = os.path.join(fold_res_dir, f"tournament_cache_stage{stage}_{version}.json")
        match_cache = {}
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                match_cache = json.load(f)

        missing_pairs = [(p1, p2) for (p1, p2) in all_pairs if f"{min(p1,p2)}_{max(p1,p2)}" not in match_cache]

        if missing_pairs:
            if not model_id:
                model_id = get_fine_tuned_model(job_id) or "gpt-4o-mini"
                print(f"Using Model for live API calls: {model_id}")

            print(f"Playing {len(missing_pairs)} uncached matches via API...")
            with ThreadPoolExecutor(max_workers=20) as executor:
                futures = [
                    executor.submit(
                        score_match, model_id, stage, p1_idx, p2_idx,
                        test_df.loc[p1_idx].to_dict(), test_df.loc[p2_idx].to_dict(),
                        match_cache, version
                    )
                    for p1_idx, p2_idx in missing_pairs
                ]
                completed = 0
                for future in as_completed(futures):
                    match_id, p1_idx, p2_idx, winner_idx = future.result()
                    match_cache[match_id] = winner_idx
                    completed += 1
                    if completed % 10 == 0:
                        with open(cache_file, "w", encoding="utf-8") as f:
                            json.dump(match_cache, f)
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(match_cache, f)
        else:
            print(f"Loaded all {len(all_pairs)} matches from cache ({os.path.basename(cache_file)}).")

        wins = {idx: 0 for idx in indices}
        for p1_idx, p2_idx in all_pairs:
            match_id = f"{min(p1_idx, p2_idx)}_{max(p1_idx, p2_idx)}"
            winner_idx = match_cache.get(match_id)
            if winner_idx is not None and int(winner_idx) in wins:
                wins[int(winner_idx)] += 1

        ranked_indices = sorted(wins.keys(), key=lambda x: wins[x], reverse=True)
        ranked_df = pd.DataFrame([
            {
                "Rank": i + 1,
                "PatientID": idx,
                "Wins": wins[idx],
                "Duration": test_df.loc[idx, 'duration'],
                "Event": test_df.loc[idx, 'event']
            }
            for i, idx in enumerate(ranked_indices)
        ])
        ranking_out = os.path.join(fold_res_dir, f"ranking_whas_f{fold}_{version}_stage{stage}.csv")
        ranked_df.to_csv(ranking_out, index=False)

        c_index = evaluate_c_index_from_ranking(ranked_indices, test_df)
        print(f"[Fold {fold}] Stage {stage} C-index: {c_index:.4f}")
        results_summary[f"Stage {stage}"] = c_index

    summary_out = os.path.join(fold_res_dir, f"summary_whas_f{fold}_{version}_stages.csv")
    pd.DataFrame(list(results_summary.items()), columns=['Stage', 'C-index']).to_csv(summary_out, index=False)
    return results_summary

def main():
    parser = argparse.ArgumentParser(description="Evaluate WHAS 4-Folds Pairwise Ranking Tournament")
    parser.add_argument("--version", default="v44", choices=["v44", "v55"], help="Prompt/cache version (default: v44)")
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4], help="Folds to evaluate (default: 1 2 3 4)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "whas_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "whas_4folds"))

    all_fold_results = []
    for fold in args.folds:
        res = evaluate_fold(fold, dataset_dir, results_dir, version=args.version)
        row = {"Fold": f"Fold {fold}"}
        row.update(res)
        all_fold_results.append(row)

    print(f"\n{'='*60}")
    print(f"   WHAS 4-FOLDS AGGREGATE TOURNAMENT C-INDEX ({args.version})")
    print(f"{'='*60}")
    summary_df = pd.DataFrame(all_fold_results)
    print(summary_df.to_string(index=False))

    if len(summary_df) > 1:
        print("\n--- Mean ± Std across Folds ---")
        for stg in ["Stage 1", "Stage 2", "Stage 3"]:
            if stg in summary_df.columns:
                print(f"{stg}: {summary_df[stg].mean():.4f} ± {summary_df[stg].std():.4f}")

    agg_out = os.path.join(results_dir, f"whas_llm_tournament_4folds_{args.version}_summary.csv")
    summary_df.to_csv(agg_out, index=False)
    print(f"\nSaved 4-fold aggregate summary to {agg_out}")

if __name__ == "__main__":
    main()
