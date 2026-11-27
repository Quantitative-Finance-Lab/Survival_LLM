import os
import json
import argparse
import numpy as np
import pandas as pd

np.random.seed(42)

RENAME_MAP = {
    'MKI67': 'Gene_MKI67', 'EGFR': 'Gene_EGFR', 'PGR': 'Gene_PGR',
    'ERBB2': 'Gene_ERBB2', 'Hormone_Treatment': 'Treatment_Hormone',
    'Radiotherapy': 'Treatment_Radio', 'Chemotherapy': 'Treatment_Chemo',
    'ER_Positive': 'Gene_ER_Pos'
}

def format_patient(row, label):
    parts = [
        f"Gene_MKI67: {row['Gene_MKI67']:.2f}",
        f"Gene_ERBB2: {row['Gene_ERBB2']:.2f}",
        f"Gene_ER_Pos: {row['Gene_ER_Pos']:.1f}",
        f"Gene_PGR: {row['Gene_PGR']:.2f}",
        f"Gene_EGFR: {row['Gene_EGFR']:.2f}",
        f"Age: {row['Age']:.1f}",
        f"Treatment_Chemo: {row['Treatment_Chemo']:.1f}",
        f"Treatment_Hormone: {row['Treatment_Hormone']:.1f}",
        f"Treatment_Radio: {row['Treatment_Radio']:.1f}"
    ]
    return f"Patient {label}: {', '.join(parts)}"

def generate_reasoning(row_A, row_B, target):
    def analyze_profile(row):
        er_pos = row['Gene_ER_Pos'] == 1.0
        her2_pos = row['Gene_ERBB2'] > 5.9
        pgr_val = row['Gene_PGR']
        mki_high = row['Gene_MKI67'] > 6.0

        if er_pos:
            if her2_pos:
                subtype, bio_score = "Luminal B (HER2-positive)", 3.0
            elif mki_high:
                subtype, bio_score = "Luminal B (High Proliferation)", 2.0
            else:
                subtype, bio_score = "Luminal A (Indolent)", 1.0
        else:
            if her2_pos:
                subtype, bio_score = "HER2-enriched (Aggressive)", 3.5
            elif pgr_val < 9.0:
                subtype, bio_score = "Triple Negative (TNBC)", 4.0
            else:
                subtype, bio_score = "Aberrant PR-positive", 2.5

        stage_risk = 2.0 if row['Treatment_Chemo'] == 1.0 else 0.0
        stage_desc = "Advanced Stage / High Tumor Burden (Inferred from Chemo)" if stage_risk > 0 else "Early Stage (Likely)"

        if row['Age'] > 75:
            frailty_risk, frailty_desc = 3.0, "Critical Frailty (Age > 75)"
        elif row['Age'] > 65:
            frailty_risk, frailty_desc = 1.5, "Moderate Frailty (Age > 65)"
        else:
            frailty_risk, frailty_desc = 0.0, "Fit"

        return {
            "Subtype": subtype,
            "Bio_Score": bio_score,
            "Stage_Desc": stage_desc,
            "Frailty_Desc": frailty_desc,
            "Stage_Risk": stage_risk,
            "Frailty_Risk": frailty_risk,
            "Age": row['Age'],
            "Total_Score": bio_score + stage_risk + frailty_risk
        }

    pA = analyze_profile(row_A)
    pB = analyze_profile(row_B)

    if pA['Bio_Score'] > pB['Bio_Score']:
        bio_winner = "A"
        s1 = f"Patient A has a more aggressive tumor biology ({pA['Subtype']}) compared to Patient B ({pB['Subtype']})."
    elif pB['Bio_Score'] > pA['Bio_Score']:
        bio_winner = "B"
        s1 = f"Patient B has a more aggressive tumor biology ({pB['Subtype']}) compared to Patient A ({pA['Subtype']})."
    else:
        bio_winner = "Tie"
        s1 = f"Both patients share similar tumor biology ({pA['Subtype']})."

    s2_parts = []
    for label, p in [("A", pA), ("B", pB)]:
        rf = []
        if p['Stage_Risk'] > 0: rf.append(p['Stage_Desc'])
        if p['Frailty_Risk'] > 0: rf.append(f"{p['Frailty_Desc']} - High Competing Risk")
        if rf:
            s2_parts.append(f"Patient {label} presents significant non-biological mortality risks: {', '.join(rf)}.")
        else:
            s2_parts.append(f"Patient {label} appears fit with no overt signs of advanced stage.")
    s2 = " ".join(s2_parts)

    winner = target
    loser = "B" if target == "A" else "A"
    pWin = pA if winner == "A" else pB
    pLose = pB if winner == "A" else pA

    win_clinical = pWin['Stage_Risk'] + pWin['Frailty_Risk']
    lose_clinical = pLose['Stage_Risk'] + pLose['Frailty_Risk']

    if bio_winner == winner:
        track = "Mixed" if win_clinical > lose_clinical else "Tumor"
    else:
        track = "Frailty" if win_clinical > lose_clinical else "Unmeasured"

    s3_parts = []
    if track == "Mixed":
        s3_parts.append(f"Patient {winner} is predicted to have a shorter expected survival time due to Tumor and Frailty-driven mortality factors.")
        s3_parts.append(f"This is a 'Double Hit' scenario where Patient {winner} suffers from both a more aggressive tumor biology ({pWin['Subtype']}) AND significantly higher clinical risks.")
        risks = [r for r, v in [(pWin['Frailty_Desc'], pWin['Frailty_Risk']), (pWin['Stage_Desc'], pWin['Stage_Risk'])] if v > 0]
        s3_parts.append(f"The combination of biological virulence and {', '.join(risks)} creates a compounded mortality risk that strictly outweighs Patient {loser}'s profile.")
    elif track == "Tumor":
        s3_parts.append(f"Patient {winner} is predicted to have a shorter expected survival time due to Tumor-driven mortality.")
        if bio_winner == "Tie":
            s3_parts.append(f"While both patients have similar tumor biology, Patient {winner} likely harbors subtle molecular aggressiveness not fully captured by standard markers.")
        else:
            s3_parts.append(f"The high aggressiveness of the {pWin['Subtype']} tumor outweighs the baseline risks of Patient {loser}.")
        s3_parts.append("Despite any potential treatment interventions, the biological virulence serves as the primary driver for early event occurrence.")
    elif track == "Frailty":
        s3_parts.append(f"Patient {winner} is predicted to have a shorter expected survival time due to Frailty/Stage-driven mortality.")
        if bio_winner == loser:
            s3_parts.append(f"Although Patient {loser} has a more aggressive tumor subtype ({pLose['Subtype']}),")
        elif bio_winner == "Tie":
            s3_parts.append("Although tumor biology is comparable,")
        else:
            s3_parts.append(f"Comparison of tumor biology shows Patient {winner} is less aggressive, however")
        risks = [r for r, v in [(pWin['Frailty_Desc'], pWin['Frailty_Risk']), (pWin['Stage_Desc'], pWin['Stage_Risk'])] if v > 0]
        s3_parts.append(f"Patient {winner}'s risk profile is dominated by {', '.join(risks)}.")
        s3_parts.append(f"These competing risks act as a stronger 'Death Vector' than the tumor biology of Patient {loser}, leading to earlier mortality.")
    elif track == "Unmeasured":
        s3_parts.append(f"Patient {winner} is predicted to have a shorter expected survival time due to Unmeasured/Unknown Factors.")
        s3_parts.append(f"Patient {winner} appears to have a favorable profile (Fit, Early Stage, {pWin['Subtype']}), yet experienced an earlier event than Patient {loser}.")
        s3_parts.append("This suggests the presence of unrecorded high-risk factors, such as specific genomic mutations (e.g., BRACA1/2), treatment resistance, or non-cancer related competing events not captured in the standard variables.")

    s3 = " ".join(s3_parts)
    return (
        f"Analysis:\nStep 1 (Tumor Biology): {s1}\n"
        f"Step 2 (Hidden Stage & Frailty): {s2}\n"
        f"Step 3 (Competing Risk Trade-off): {s3}\n\n"
        f"Conclusion: Patient {target} is predicted to have a shorter expected survival time due to {track}-driven mortality factors."
    )

def run_generation(df, filename, num=2000):
    pairs = []
    indices = df.index.tolist()
    count, attempts = 0, 0

    while count < num and attempts < num * 50:
        attempts += 1
        i1, i2 = np.random.choice(indices, 2, replace=False)
        r1, r2 = df.loc[i1], df.loc[i2]
        t1, e1 = r1['duration'], r1['event']
        t2, e2 = r2['duration'], r2['event']

        target = None
        if e1 == 1 and e2 == 1:
            if t1 < t2: target = "A"
            elif t2 < t1: target = "B"
        elif e1 == 1 and e2 == 0 and t1 < t2:
            target = "A"
        elif e1 == 0 and e2 == 1 and t2 < t1:
            target = "B"

        if not target:
            continue
        pairs.append((r1, r2, target))
        count += 1

    print(f"Generated {len(pairs)} pairs -> {filename}")
    with open(filename, "w", encoding="utf-8") as f:
        for rA, rB, t in pairs:
            prompt = (
                f"Compare:\n{format_patient(rA, 'A')}\n{format_patient(rB, 'B')}\n"
                f"Question: Based on these clinical indicators, who is predicted to have a shorter expected survival time (higher overall mortality risk)?"
            )
            completion = generate_reasoning(rA, rB, t)
            msg = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an Oncology Specialist. Compare two Breast Cancer patients and predict valid survival time order.\n"
                            "Analysis:\nStep 1: Tumor Biology\nStep 2: Hidden Stage & Frailty\nStep 3: Competing Risk Trade-off\n"
                            "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Tumor / Age]-driven mortality factors."
                        )
                    },
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion}
                ]
            }
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

def main():
    parser = argparse.ArgumentParser(description="Prepare METABRIC Pairwise Ranking JSONL across 4 Folds")
    parser.add_argument("--num-pairs", default="all", choices=["1000", "2000", "3000", "all"], help="Number of training pairs to generate (1000, 2000, 3000, or all)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "metabric_4folds"))

    for i in range(1, 5):
        fold_dir = os.path.join(base_dir, f"fold_{i}")
        train_csv = os.path.join(fold_dir, "train.csv")
        val_csv = os.path.join(fold_dir, "val.csv")
        print(f"\nProcessing METABRIC Fold {i}...")

        if os.path.exists(train_csv):
            train_df = pd.read_csv(train_csv).rename(columns=RENAME_MAP)
            if args.num_pairs in ["1000", "all"]:
                run_generation(train_df, os.path.join(fold_dir, "train_pairs_1000.jsonl"), num=1000)
            if args.num_pairs in ["2000", "all"]:
                run_generation(train_df, os.path.join(fold_dir, "train_pairs_2000.jsonl"), num=2000)
            if args.num_pairs in ["3000", "all"]:
                run_generation(train_df, os.path.join(fold_dir, "train_pairs_3000.jsonl"), num=3000)

        if os.path.exists(val_csv):
            val_df = pd.read_csv(val_csv).rename(columns=RENAME_MAP)
            run_generation(val_df, os.path.join(fold_dir, "val_pairs_400.jsonl"), num=400)

if __name__ == "__main__":
    main()
