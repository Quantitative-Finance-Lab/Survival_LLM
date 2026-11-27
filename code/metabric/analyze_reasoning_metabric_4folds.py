"""
Stage 1 & Stage 2 LLM Reasoning Analysis across 4 METABRIC Folds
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

COLUMN_MAP = {
    'MKI67': 'Gene_MKI67', 'EGFR': 'Gene_EGFR', 'PGR': 'Gene_PGR',
    'ERBB2': 'Gene_ERBB2', 'Hormone_Treatment': 'Treatment_Hormone',
    'Radiotherapy': 'Treatment_Radio', 'Chemotherapy': 'Treatment_Chemo',
    'ER_Positive': 'Gene_ER_Pos', 'Age': 'Age'
}

BLIND_MAP = {
    'Gene_MKI67':        'Marker_Alpha',
    'Gene_EGFR':         'Marker_Beta',
    'Gene_PGR':          'Marker_Gamma',
    'Gene_ERBB2':        'Marker_Delta',
    'Treatment_Hormone': 'Tx_A',
    'Treatment_Radio':   'Tx_B',
    'Treatment_Chemo':   'Tx_C',
    'Gene_ER_Pos':       'Marker_Epsilon',
    'Age':               'Demographic_Z'
}
COL_ORDER = ['Gene_MKI67', 'Gene_ERBB2', 'Gene_ER_Pos', 'Gene_PGR',
             'Gene_EGFR', 'Age', 'Treatment_Chemo', 'Treatment_Hormone', 'Treatment_Radio']

SYSTEM_PROMPT_STAGE1 = (
    "You are an Oncology Specialist. Compare two Breast Cancer patients and predict valid survival time order.\n"
    "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Tumor / Age]-driven mortality factors.\n"
    "Variables are anonymized. Rely on learned patterns to identify risk."
)

SYSTEM_PROMPT_STAGE2 = (
    "You are an Oncology Specialist. Compare two Breast Cancer patients and predict valid survival time order.\n"
    "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Tumor / Age / Treatment / Mixed / Unmeasured]-driven mortality factors.\n"
    "Analyze Tumor factors (MKI67, EGFR, PGR, ERBB2, ER_Pos), Treatment (Hormone, Radio, Chemo) and Age."
)

def get_fine_tuned_model(fold_res_dir, fold, num_pairs="1000"):
    fname = f"fine_tune_metabric_fold{fold}_{num_pairs}_job_id.txt"
    job_file_path = os.path.join(fold_res_dir, fname)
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
        corr = np.corrcoef(vals, scores)[0, 1]
        dur_corr = np.corrcoef(vals, df['duration'].values)[0, 1]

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
        ax.text(row['win_corr'] + (0.005 if row['win_corr'] >= 0 else -0.005),
                i, f"  ({row['real_name']})", va='center', fontsize=7.5, color='#555555',
                ha='left' if row['win_corr'] >= 0 else 'right')
    ax.set_title(f"METABRIC Fold {fold} Stage 1: LLM Learned Variable Direction")

    ax2 = axes[1]
    x = np.arange(len(res_df))
    w = 0.35
    ax2.bar(x - w/2, res_df['win_corr'], w, label='LLM WinScore Corr', color='#3498db', alpha=0.8)
    ax2.bar(x + w/2, -res_df['dur_corr'], w, label='Actual Risk (-Duration Corr)', color='#e67e22', alpha=0.8)
    ax2.axhline(0, color='black', lw=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(res_df['blind_name'], rotation=45, ha='right', fontsize=9)
    ax2.legend(fontsize=9)
    ax2.set_title(f"METABRIC Fold {fold} Stage 1: LLM vs Actual Survival Risk")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return res_df

def ask_batch_directionality_stage1(model):
    prompt = """
In a Breast Cancer patient survival risk prediction experiment, a Fine-tuned GPT model was given 
anonymized patient data and asked to predict which of two patients has a shorter expected survival time.

The anonymized variables used were:
- Marker_Alpha, Marker_Beta, Marker_Gamma, Marker_Delta (continuous biomarkers)
- Marker_Epsilon (binary: 0.0 or 1.0)
- Demographic_Z (continuous age profile)
- Tx_A, Tx_B, Tx_C (binary treatments)

Analyze each variable's general relationship with survival risk (Positive / Negative / Neutral), Importance (High / Medium / Low), and Reasoning.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_STAGE1}, {"role": "user", "content": prompt}],
        max_tokens=800, temperature=0.1
    )
    return response.choices[0].message.content

def ask_batch_directionality_stage2(model):
    prompt = """
Please analyze the relationship between the following clinical variables and breast cancer survival risk (mortality) based on the specific clinical context.
Variables: Gene_MKI67, Gene_ERBB2, Gene_ER_Pos, Gene_PGR, Gene_EGFR, Age, Treatment_Chemo, Treatment_Hormone, Treatment_Radio.

For each variable, respond with 'positive' (increases risk), 'neutral', or 'negative' (decreases risk/protective), followed by ([High/Medium/Low] importance) and provide a brief explanation.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT_STAGE2}, {"role": "user", "content": prompt}],
        max_tokens=800, temperature=0.1
    )
    return response.choices[0].message.content

def analyze_fold(fold, dataset_dir, results_dir, num_pairs="1000", query_llm=False):
    print(f"\n{'='*60}")
    print(f"  METABRIC Reasoning & Correlation Analysis - Fold {fold} ({num_pairs} pairs)")
    print(f"{'='*60}")

    fold_data_dir = os.path.join(dataset_dir, f"fold_{fold}")
    fold_res_dir = os.path.join(results_dir, f"fold_{fold}")
    os.makedirs(fold_res_dir, exist_ok=True)
    test_df = pd.read_csv(os.path.join(fold_data_dir, "test.csv")).rename(columns=COLUMN_MAP)

    cache_file = os.path.join(fold_res_dir, f"matches_metabric_fold{fold}_{num_pairs}_tournament_stage1.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            cache_matches = json.load(f)
        win_scores = compute_win_scores(cache_matches, test_df.index.tolist())
        plot_path = os.path.join(fold_res_dir, f"metabric_fold{fold}_stage1_variable_importance.png")
        plot_variable_importance_direction(win_scores, test_df, plot_path, fold)
        print(f"Saved Stage 1 variable importance plot to {plot_path}")
    else:
        print(f"No cached Stage 1 match file found at {cache_file}.")

    if query_llm:
        model = get_fine_tuned_model(fold_res_dir, fold, num_pairs=num_pairs)
        s1_res = ask_batch_directionality_stage1(model)
        s2_res = ask_batch_directionality_stage2(model)
        with open(os.path.join(fold_res_dir, f"stage1_metabric_fold{fold}_analysis.txt"), "w", encoding="utf-8") as f:
            f.write(s1_res)
        with open(os.path.join(fold_res_dir, f"stage2_metabric_fold{fold}_analysis.txt"), "w", encoding="utf-8") as f:
            f.write(s2_res)

def main():
    parser = argparse.ArgumentParser(description="Analyze METABRIC Stage 1 & Stage 2 Reasoning across 4 Folds")
    parser.add_argument("--num-pairs", default="1000", choices=["1000", "2000", "3000"], help="Training pair count variant")
    parser.add_argument("--query-llm", action="store_true", help="Query fine-tuned LLM via OpenAI API")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "metabric_4folds"))
    results_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "results", "metabric_4folds"))

    for fold in range(1, 5):
        analyze_fold(fold, dataset_dir, results_dir, num_pairs=args.num_pairs, query_llm=args.query_llm)

if __name__ == "__main__":
    main()
