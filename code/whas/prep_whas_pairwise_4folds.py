import os
import json
import argparse
import numpy as np
import pandas as pd

np.random.seed(42)

def format_patient(row, label):
    parts = [
        f"Atrial_Fibrillation: {'Yes' if row.get('afb', 0) == 1.0 else 'No'}",
        f"Complete_Heart_Block: {'Yes' if row.get('av3', 0) == 1.0 else 'No'}",
        f"Cardiogenic_Shock: {'Yes' if row.get('sho', 0) == 1.0 else 'No'}",
        f"Congestive_Heart_Failure: {'Yes' if row.get('chf', 0) == 1.0 else 'No'}",
        f"History_CVD: {'Yes' if row.get('cvd', 0) == 1.0 else 'No'}",
        f"MI_Order: {'Recurrent' if row.get('miord', 0) == 1.0 else 'First'}",
        f"MI_Type: {'Q-wave' if row.get('mitype', 0) == 1.0 else ('Not Q-wave' if row.get('mitype', 0) == 2.0 else 'Indeterminate')}",
        f"Age: {row.get('age', 0):.1f}",
        f"Gender: {'Female' if row.get('gender', 0) == 1.0 else 'Male'}",
        f"BMI: {row.get('bmi', 0):.1f}",
        f"Heart_Rate: {row.get('hr', 0):.1f}",
        f"Systolic_BP: {row.get('sysbp', 0):.1f}",
        f"Diastolic_BP: {row.get('diasbp', 0):.1f}"
    ]
    return f"Patient {label}:\n" + "\n".join(["- " + p for p in parts])

def generate_reasoning(row_A, row_B, target):
    def analyze_profile(row):
        complications = []
        acute_score = 0.0
        if row.get('sho', 0) == 1.0:
            complications.append("Cardiogenic Shock")
            acute_score += 4.0
        if row.get('chf', 0) == 1.0:
            complications.append("Congestive Heart Failure")
            acute_score += 3.0
        if row.get('miord', 0) == 1.0:
            complications.append("Recurrent MI")
            acute_score += 2.0
        if row.get('av3', 0) == 1.0:
            complications.append("Complete Heart Block")
            acute_score += 2.0
        if row.get('afb', 0) == 1.0:
            complications.append("Atrial Fibrillation")
            acute_score += 1.5
        if row.get('cvd', 0) == 1.0:
            complications.append("History of CVD")
            acute_score += 1.0
        if row.get('mitype', 0) == 1.0:
            complications.append("Q-wave MI (Transmural)")
            acute_score += 0.5

        if len(complications) > 1:
            acute_desc = f"Multiple Acute Complications ({', '.join(complications)})"
        elif len(complications) == 1:
            acute_desc = complications[0]
        else:
            acute_desc = "Isolated MI Incident"

        vitals_score = 0.0
        age = row.get('age', 0)
        if age > 80: vitals_score += 3.0
        elif age > 70: vitals_score += 2.0
        elif age > 60: vitals_score += 1.0
        if row.get('sysbp', 120) < 90: vitals_score += 3.0
        if row.get('hr', 80) > 100: vitals_score += 1.0
        if row.get('bmi', 25) < 18.5: vitals_score += 1.5
        elif row.get('bmi', 25) >= 35.0: vitals_score += 1.0

        return {
            "Acute_Desc": acute_desc,
            "Acute_Score": acute_score,
            "Vitals_Score": vitals_score,
            "Age": age,
            "HR": row.get('hr', 0),
            "SBP": row.get('sysbp', 0),
            "BMI": row.get('bmi', 0),
            "Total_Score": acute_score + vitals_score
        }

    pA = analyze_profile(row_A)
    pB = analyze_profile(row_B)

    if pA['Acute_Score'] > pB['Acute_Score']:
        acute_winner = "A"
        s1 = f"Patient A presents with more severe acute cardiac conditions ({pA['Acute_Desc']}) compared to Patient B ({pB['Acute_Desc']})."
    elif pB['Acute_Score'] > pA['Acute_Score']:
        acute_winner = "B"
        s1 = f"Patient B presents with more severe acute cardiac conditions ({pB['Acute_Desc']}) compared to Patient A ({pA['Acute_Desc']})."
    else:
        acute_winner = "Tie"
        s1 = f"Both patients share a similar baseline of acute cardiac complications ({pA['Acute_Desc']})."

    s2_parts = ["Both patients maintain systolic blood pressure above the critical shock threshold (90 mmHg)."]
    if pA['HR'] > 100 and pA['HR'] > pB['HR']:
        s2_parts.append(f"Patient A's significantly elevated heart rate ({pA['HR']:.1f} vs B's {pB['HR']:.1f}) strictly increases myocardial oxygen demand and exacerbates cardiac stress.")
    elif pB['HR'] > 100 and pB['HR'] > pA['HR']:
        s2_parts.append(f"Patient B's significantly elevated heart rate ({pB['HR']:.1f} vs A's {pA['HR']:.1f}) strictly increases myocardial oxygen demand and exacerbates cardiac stress.")

    if pA['Age'] > pB['Age'] + 5:
        s2_parts.append(f"Patient A is significantly older ({pA['Age']:.1f} vs B's {pB['Age']:.1f}), which correlates with diminished physiological reserve and poorer recovery prognosis.")
    elif pB['Age'] > pA['Age'] + 5:
        s2_parts.append(f"Patient B is significantly older ({pB['Age']:.1f} vs A's {pA['Age']:.1f}), which correlates with diminished physiological reserve and poorer recovery prognosis.")
    s2 = " ".join(s2_parts)

    winner = target
    loser = "B" if target == "A" else "A"
    pWin = pA if winner == "A" else pB
    pLose = pB if winner == "A" else pA

    if acute_winner == winner and pWin['Vitals_Score'] >= pLose['Vitals_Score']:
        track = "Mixed"
        s3 = (
            f"Patient {winner} is predicted to have a shorter expected survival time due to a compounding 'Double Hit' "
            f"of both severe acute cardiac trauma ({pWin['Acute_Desc']}) and critically poor physiological reserve "
            f"(Age {pWin['Age']:.1f}, HR {pWin['HR']:.1f}, SBP {pWin['SBP']:.1f}). "
            f"This combined burden strictly outweighs Patient {loser}'s overall risk profile."
        )
    elif acute_winner == winner:
        track = "Acute Cardiac"
        s3 = (
            f"Patient {winner} is predicted to have a shorter expected survival time predominantly driven by acute cardiac severity "
            f"({pWin['Acute_Desc']}), which outweighs Patient {loser}'s baseline demographic factors."
        )
    elif pWin['Vitals_Score'] > pLose['Vitals_Score']:
        track = "Frailty/Vitals"
        s3 = (
            f"Patient {winner} is predicted to have a shorter expected survival time predominantly driven by systemic frailty and vital decompensation. "
            f"The depleted physiological reserve (Age {pWin['Age']:.1f}) prevents adequate recovery, leading to earlier mortality compared to Patient {loser}."
        )
    else:
        track = "Unmeasured"
        s3 = (
            f"Patient {winner} is predicted to have a shorter expected survival time, reflecting unmeasured, abrupt, or paradoxical clinical factors. "
            f"Earlier mortality in Patient {winner} (Age {pWin['Age']:.1f}, {pWin['Acute_Desc']}) implies catastrophic uncaptured events—such as sudden lethal arrhythmias "
            f"(VF/VT) secondary to the infarction or acute structural complications not fully summarized in standard variables."
        )

    return (
        f"Analysis:\nStep 1 (Acute Cardiac Severity): {s1}\n"
        f"Step 2 (Vitals & Baseline Reserve): {s2}\n"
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
                f"Compare these two myocardial infarction patients:\n\n"
                f"{format_patient(rA, 'A')}\n\n{format_patient(rB, 'B')}\n\n"
                f"Question: Based on these clinical indicators, who is predicted to have a shorter expected survival time (higher overall mortality risk)?"
            )
            completion = generate_reasoning(rA, rB, t)
            msg = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a Cardiology Specialist. Compare two Myocardial Infarction patients and predict valid survival time order.\n"
                            "Analysis:\nStep 1: Acute Cardiac Severity\nStep 2: Vitals & Frailty\nStep 3: Competing Risk Trade-off\n"
                            "Conclusion: Patient [X] is predicted to have a shorter expected survival time due to [Acute Cardiac / Frailty/Vitals / Mixed / Unmeasured]-driven mortality factors."
                        )
                    },
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion}
                ]
            }
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "dataset", "whas_4folds"))

    for i in range(1, 5):
        fold_dir = os.path.join(base_dir, f"fold_{i}")
        train_csv = os.path.join(fold_dir, "train.csv")
        val_csv = os.path.join(fold_dir, "val.csv")
        print(f"\nProcessing WHAS Fold {i}...")

        if os.path.exists(train_csv):
            train_df = pd.read_csv(train_csv)
            run_generation(train_df, os.path.join(fold_dir, "train_pairs_v44.jsonl"), num=2000)
        if os.path.exists(val_csv):
            val_df = pd.read_csv(val_csv)
            run_generation(val_df, os.path.join(fold_dir, "val_pairs_v44.jsonl"), num=300)

if __name__ == "__main__":
    main()
