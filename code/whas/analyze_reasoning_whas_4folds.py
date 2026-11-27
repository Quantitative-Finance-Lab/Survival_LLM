"""
Stage 1 & Stage 2 LLM Reasoning Analysis across 4 WHAS Folds
"""
import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openai import OpenAI

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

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
COL_ORDER = list(BLIND_MAP.keys())

SYSTEM_PROMPT_STAGE1 = (
    "You are a Cardiology Specialist. Compare two Myocardial Infarction patients and predict valid survival time order.\n"
    "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Acute Cardiac / Frailty/Vitals / Mixed / Unmeasured]-driven mortality factors.\n"
    "Variables are anonymized. Rely on learned patterns to identify risk."
)

SYSTEM_PROMPT_STAGE2 = (
    "You are a Cardiology Specialist. Compare two Myocardial Infarction patients and predict valid survival time order.\n"
    "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Acute Cardiac / Frailty/Vitals / Mixed / Unmeasured]-driven mortality factors.\n"
    "Analyze acute cardiac severity (MI order/type, complications like CHF, Shock, AFib, Heart Block), vitals (HR, BP) and frailty (Age, BMI)."
)

def get_fine_tuned_model(fold_res_dir, fold):
    job_file_path = os.path.join(fold_res_dir, f"fine_tune_whas_fold{fold}_job_id.txt")
    with open(job_file_path, "r", encoding="utf-8") as f:
        job_id = f.read().strip()
    job = client.fine_tuning.jobs.retrieve(job_id)
    if job.status == "succeeded":
        return job.fine_tuned_model
    raise RuntimeError(f"Fine-tuning for fold {fold} not succeeded.")

def compute_win_scores(cache_matches, patient_indices):
    scores = {idx: 0.0 for idx in patient_indices}
    for match_id, winner in cache_matches.items():
        if winner is not None:
            if int(winner) in scores:
                scores[int(winner)] += 1
        else:
            p1, p2 = map(int, match_id.split("_"))
            if p1 in scores: scores[p1] += 0.5
            if p2 in scores: scores[p2] += 0.5
    return scores

def plot_variable_importance_direction(win_scores, df, save_path, fold):
    results = []
    for col in COL_ORDER:
        bname = BLIND_MAP[col]
        vals = df[col].values
        scores = np.array([win_scores[i] for i in df.index])
        try:
            corr = np.corrcoef(vals.astype(float), scores)[0, 1]
            dur_corr = np.corrcoef(vals.astype(float), df['duration'].values)[0, 1]
        except Exception:
            corr, dur_corr = 0.0, 0.0

        if pd.isna(corr): corr = 0.0
        if pd.isna(dur_corr): dur_corr = 0.0

        direction = 'Positive' if corr > 0.15 else ('Negative' if corr < -0.15 else 'Neutral')
        color = '#e74c3c' if direction == 'Positive' else ('#27ae60' if direction == 'Negative' else '#f39c12')
        results.append({
            'blind_name': bname, 'real_name': col,
            'win_corr': float(corr), 'dur_corr': float(dur_corr),
            'llm_direction': direction, 'color': color
        })

    res_df = pd.DataFrame(results).sort_values('win_corr', key=abs, ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]
    ax.barh(res_df['blind_name'], res_df['win_corr'], color=res_df['color'], alpha=0.8, edgecolor='white')
    ax.axvline(0, color='black', lw=1)
    for i, (_, row) in enumerate(res_df.iterrows()):
        ax.text(row['win_corr'] + (0.01 if row['win_corr'] >= 0 else -0.01),
                i, f"  ({row['real_name']})", va='center', fontsize=8, color='#555555',
                ha='left' if row['win_corr'] >= 0 else 'right')
    ax.set_title(f"WHAS Fold {fold} Stage 1: LLM Learned Direction (vs WinScore)")

    ax2 = axes[1]
    x = np.arange(len(res_df))
    w = 0.35
    ax2.bar(x - w/2, res_df['win_corr'], w, label='LLM WinScore Corr', color='#3498db')
    ax2.bar(x + w/2, -res_df['dur_corr'], w, label='Actual Risk (-Duration Corr)', color='#e67e22')
    ax2.axhline(0, color='black', lw=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(res_df['blind_name'], rotation=45, ha='right')
    ax2.legend()
    ax2.set_title(f"WHAS Fold {fold} Stage 1: LLM vs Actual Risk Correlation")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return res_df

def ask_stage1_directionality(model):
    prompt = """
In a Myocardial Infarction patient survival risk prediction experiment, a Fine-tuned GPT model was given 
anonymized patient data. Based on your learned patterns from training, analyze each anonymized variable's general relationship with survival risk.

Variables:
- Condition_A, Condition_B, Condition_C, Condition_D, Condition_E (Categorical Yes/No)
- Event_Category, Event_Subcategory (Categorical subtypes)
- Demographic_A, Demographic_B (Continuous / Categorical Demographics)
- Metric_Alpha, Metric_Beta, Metric_Gamma, Metric_Delta (Continuous Metrics)

For each variable, provide:
- Direction: Positive / Negative / Neutral
- Importance: High / Medium / Low
- Reasoning: Brief explanation mechanism
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_STAGE1}, {"role": "user", "content": prompt}],
        max_tokens=800, temperature=0.1
    )
    return response.choices[0].message.content

def ask_stage2_directionality(model):
    prompt = """
Please analyze the relationship between the following clinical variables and Myocardial Infarction survival risk (mortality) based on the specific clinical context.
Variables: Atrial_Fibrillation, Complete_Heart_Block, Cardiogenic_Shock, Congestive_Heart_Failure, History_CVD, MI_Order, MI_Type, Age, Gender, BMI, Heart_Rate, Systolic_BP, Diastolic_BP.

For each variable, respond with 'positive' (increases risk), 'neutral', or 'negative' (decreases risk/protective), followed by ([High/Medium/Low] importance) and provide a brief explanation.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_STAGE2}, {"role": "user", "content": prompt}],
        max_tokens=800, temperature=0.1
    )
    return response.choices[0].message.content

def analyze_fold(fold, dataset_dir, results_dir, query_llm=False):
    print(f"\n{'='*60}")
    print(f"  WHAS Reasoning & Correlation Analysis - Fold {fold}")
    print(f"{'='*60}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    test_df = pd.read_csv(os.path.join(fold_data_dir, "test.csv"))

    cache_file = os.path.join(fold_res_dir, "tournament_cache_stage1_v44.json")
    if not os.path.exists(cache_file):
        print(f"Stage 1 cache file not found for Fold {fold}. Skipping.")
        return

    with open(cache_file, "r", encoding="utf-8") as f:
        cache_matches = json.load(f)

    win_scores = compute_win_scores(cache_matches, test_df.index.tolist())
    plot_path = os.path.join(fold_res_dir, f"whas_fold{fold}_stage1_variable_importance.png")
    res_df = plot_variable_importance_direction(win_scores, test_df, plot_path, fold)
    print(f"Saved correlation plot to {plot_path}")

    if query_llm:
        model = get_fine_tuned_model(fold_res_dir, fold)
        s1_text = ask_stage1_directionality(model)
        s2_text = ask_stage2_directionality(model)
        with open(os.path.join(fold_res_dir, f"stage2_whas_fold{fold}_analysis.txt"), "w", encoding="utf-8") as f:
            f.write(s2_text)
        output = {
            'batch_directionality': s1_text,
            'variable_corr': res_df[['blind_name', 'real_name', 'win_corr', 'dur_corr', 'llm_direction']].to_dict('records')
        }
        with open(os.path.join(fold_res_dir, f"whas_fold{fold}_stage1_analysis_results.json"), "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Analyze WHAS Stage 1 & Stage 2 Reasoning across 4 Folds")
    parser.add_argument("--query-llm", action="store_true", help="Query fine-tuned LLM via OpenAI API for text explanations")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "whas_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "whas_4folds"))

    for fold in range(1, 5):
        analyze_fold(fold, dataset_dir, results_dir, query_llm=args.query_llm)

if __name__ == "__main__":
    main()
