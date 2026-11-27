# Survival Analysis via Pairwise Ranking with Fine-Tuned LLMs

This repository contains the datasets and source code for reproducing the 4-fold cross-validation survival analysis experiments on the **WHAS500** and **METABRIC** cohorts, comparing fine-tuned Large Language Models (LLMs) against standard statistical and deep learning baselines (**Cox Proportional Hazards** and **DeepSurv**).

---

## 1. Repository Structure

```text
.
├── dataset/
│   ├── whas_4folds/
│   │   └── fold_{1..4}/
│   │       ├── train.csv, val.csv, test.csv       # 4-fold data splits (includes 'duration' and 'event')
│   │       ├── train_pairs_v44.jsonl              # Fine-tuning training pairs (2,000 pairs)
│   │       └── val_pairs_v44.jsonl                # Fine-tuning validation pairs
│   └── metabric_4folds/
│       └── fold_{1..4}/
│           ├── train.csv, val.csv, test.csv       # 4-fold data splits (includes 'duration' and 'event')
│           ├── train_pairs_{1000,2000,3000}.jsonl # Fine-tuning training pairs (1,000 / 2,000 / 3,000 pairs)
│           └── val_pairs_400.jsonl                # Fine-tuning validation pairs (400 pairs)
│
└── code/
    ├── whas/
    │   ├── prep_whas_pairwise_4folds.py           # Generates pairwise JSONL files with CoT reasoning
    │   ├── llm_4_openai_finetune_whas_4folds.py   # Submits OpenAI fine-tuning jobs across 4 folds
    │   ├── llm_5_openai_eval_whas_4folds.py       # Evaluates Stage 1-3 round-robin tournaments (C-index)
    │   ├── analyze_reasoning_whas_4folds.py       # Analyzes learned covariate directionality & importance
    │   ├── whas_cox_regression_4folds.py          # Baseline: Cox Proportional Hazards (lifelines)
    │   └── whas_deepsurv_4folds.py                # Baseline: DeepSurv MLP (pycox)
    └── metabric/
        ├── prep_metabric_pairwise_4folds.py       # Generates pairwise JSONL files (1000/2000/3000 pairs)
        ├── llm_4_openai_finetune_metabric_4folds.py # Submits OpenAI fine-tuning jobs across 4 folds
        ├── llm_5_openai_eval_metabric_4folds.py   # Evaluates Stage 1-3 round-robin tournaments (C-index)
        ├── analyze_reasoning_metabric_4folds.py   # Analyzes learned covariate directionality & importance
        ├── metabric_cox_regression_4folds.py      # Baseline: Cox Proportional Hazards (lifelines)
        └── metabric_deepsurv_4folds.py            # Baseline: DeepSurv MLP (pycox)
```

---

## 2. Experimental Overview

1. **Pairwise Supervision & Chain-of-Thought (CoT)**:
   Valid comparable patient pairs $(A, B)$ are sampled from the training split such that the earlier event is uncensored ($E_i = 1$ and $T_i < T_j$). Each training instance is formatted with structured 3-step clinical reasoning leading to a pairwise risk ordering conclusion.
2. **Three-Stage Prompt Evaluation**:
   - **Stage 1 (Anonymized Covariates)**: Feature names are masked (e.g., `Marker_Alpha`, `Condition_A`) to evaluate pure pattern learning without pre-trained clinical priors.
   - **Stage 2 (Clinical Context)**: True clinical and genomic variable names are provided to leverage both domain knowledge and fine-tuned representations.
   - **Stage 3 (Formula-Guided Context)**: Approximate risk score weights are provided in-context alongside clinical variables.
3. **Tournament Ranking & Metric**:
   On each test fold, a full round-robin tournament is conducted over all $\binom{N}{2}$ patient pairs. Patients are ranked by their total win counts (Borda count), and predictive discrimination is measured via **Harrell's Concordance Index (C-index)**.

---

## 3. Requirements & Setup

- **Python** >= 3.9
- **Dependencies**:
  ```bash
  pip install numpy pandas scikit-learn lifelines torch torchtuples pycox openai matplotlib
  ```
- **API Key Configuration**:
  ```bash
  export OPENAI_API_KEY="your-openai-api-key"
  ```

---

## 4. Reproducing Experiments

All scripts automatically iterate over `fold_1` through `fold_4` and write outputs to `results/`.

### 4.1 WHAS500 Cohort
```bash
# 1. Baseline models (Cox PH & DeepSurv)
python code/whas/whas_cox_regression_4folds.py
python code/whas/whas_deepsurv_4folds.py

# 2. Pairwise dataset generation & LLM fine-tuning
python code/whas/prep_whas_pairwise_4folds.py
python code/whas/llm_4_openai_finetune_whas_4folds.py

# 3. Round-robin tournament evaluation & reasoning analysis
python code/whas/llm_5_openai_eval_whas_4folds.py --version v44
python code/whas/analyze_reasoning_whas_4folds.py
```

### 4.2 METABRIC Cohort
```bash
# 1. Baseline models (Cox PH & DeepSurv)
python code/metabric/metabric_cox_regression_4folds.py
python code/metabric/metabric_deepsurv_4folds.py

# 2. Pairwise dataset generation & LLM fine-tuning (--num-pairs: 1000 | 2000 | 3000)
python code/metabric/prep_metabric_pairwise_4folds.py --num-pairs all
python code/metabric/llm_4_openai_finetune_metabric_4folds.py --num-pairs 1000

# 3. Round-robin tournament evaluation & reasoning analysis
python code/metabric/llm_5_openai_eval_metabric_4folds.py --num-pairs 1000
python code/metabric/analyze_reasoning_metabric_4folds.py --num-pairs 1000
```
