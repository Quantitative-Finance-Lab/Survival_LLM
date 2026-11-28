
# Survival Analysis via Pairwise Ranking with Fine-Tuned LLMs

This repository contains the datasets and source code for reproducing the 4-fold cross-validation survival analysis experiments on the WHAS500 and METABRIC cohorts, comparing fine-tuned large language models (LLMs) against standard statistical and deep learning baselines (Cox Proportional Hazards and DeepSurv).

## Data Files

Data in this repository consist of CSV, JSONL, and analysis code files. The datasets are organized into four folds, with separate training, validation, and test files for each fold.

### WHAS500

The WHAS500 dataset files are stored in `dataset/whas_4folds/`. Each of the four fold directories (`fold_1` through `fold_4`) contains the following files:

- `train.csv`: Training dataset containing patient covariates, observed survival durations, and event indicators.
- `val.csv`: Validation dataset containing patient covariates, observed survival durations, and event indicators.
- `test.csv`: Test dataset containing patient covariates, observed survival durations, and event indicators.
- `train_pairs_v44.jsonl`: Pairwise training dataset containing 2,000 patient pairs used for LLM fine-tuning.
- `val_pairs_v44.jsonl`: Pairwise validation dataset used for LLM fine-tuning.

### METABRIC

The METABRIC dataset files are stored in `dataset/metabric_4folds/`. Each of the four fold directories (`fold_1` through `fold_4`) contains the following files:

- `train.csv`: Training dataset containing patient covariates, observed survival durations, and event indicators.
- `val.csv`: Validation dataset containing patient covariates, observed survival durations, and event indicators.
- `test.csv`: Test dataset containing patient covariates, observed survival durations, and event indicators.
- `train_pairs_1000.jsonl`: Pairwise training dataset containing 1,000 patient pairs used for LLM fine-tuning.
- `train_pairs_2000.jsonl`: Pairwise training dataset containing 2,000 patient pairs used for LLM fine-tuning.
- `train_pairs_3000.jsonl`: Pairwise training dataset containing 3,000 patient pairs used for LLM fine-tuning.
- `val_pairs_400.jsonl`: Pairwise validation dataset containing 400 patient pairs used for LLM fine-tuning.

## Code Files

The Python scripts used for pairwise dataset construction, LLM fine-tuning, predictive evaluation, covariate interpretation, and benchmark survival analysis are stored in the `code/` directory.

### WHAS500

The analysis scripts for the WHAS500 cohort are stored in `code/whas/`.

- `prep_whas_pairwise_4folds.py`: Constructs pairwise JSONL datasets containing structured chain-of-thought (CoT) reasoning for LLM fine-tuning.
- `llm_4_openai_finetune_whas_4folds.py`: Submits OpenAI fine-tuning jobs across the four data folds.
- `llm_5_openai_eval_whas_4folds.py`: Evaluates the three prompt specifications using round-robin tournaments and calculates the concordance index (C-index).
- `analyze_reasoning_whas_4folds.py`: Analyzes covariate directionality and variable importance identified by the fine-tuned LLMs.
- `whas_cox_regression_4folds.py`: Implements the Cox proportional hazards (CPH) model using the `lifelines` library.
- `whas_deepsurv_4folds.py`: Implements the DeepSurv model with a multilayer perceptron (MLP) architecture using the `pycox` library.

### METABRIC

The analysis scripts for the METABRIC cohort are stored in `code/metabric/`.

- `prep_metabric_pairwise_4folds.py`: Constructs pairwise JSONL datasets containing 1,000, 2,000, or 3,000 training pairs for LLM fine-tuning.
- `llm_4_openai_finetune_metabric_4folds.py`: Submits OpenAI fine-tuning jobs across the four data folds.
- `llm_5_openai_eval_metabric_4folds.py`: Evaluates the three prompt specifications using round-robin tournaments and calculates the concordance index (C-index).
- `analyze_reasoning_metabric_4folds.py`: Analyzes covariate directionality and variable importance identified by the fine-tuned LLMs.
- `metabric_cox_regression_4folds.py`: Implements the Cox proportional hazards (CPH) model using the `lifelines` library.
- `metabric_deepsurv_4folds.py`: Implements the DeepSurv model with a multilayer perceptron (MLP) architecture using the `pycox` library.

## Experimental Overview

### Pairwise Supervision and Chain-of-Thought Reasoning

Comparable patient pairs are sampled from the training dataset. A pair is considered comparable when the patient with the shorter observed survival duration experienced the event.

The comparability condition is defined as follows:

```text
E_i = 1 and T_i < T_j
```

Each training instance contains structured three-step clinical reasoning followed by a conclusion regarding the relative risk ordering of the two patients.

### Prompt Specifications

Three prompt specifications with increasing levels of contextual information are used to evaluate the predictive performance and reasoning capabilities of the fine-tuned LLMs.

- `Stage 1 (Anonymized Covariates)`: Covariate names are anonymized (e.g., `Marker_Alpha` and `Condition_A`) to evaluate pattern learning without pre-trained clinical knowledge of the individual variables.
- `Stage 2 (Clinical Context)`: The original clinical and genomic variable names are provided to incorporate both domain knowledge and representations learned during fine-tuning.
- `Stage 3 (Formula-Guided Context)`: Approximate risk score weights are provided alongside the clinical variables as additional quantitative guidance for patient comparisons.

### Tournament Ranking and Evaluation

Within each test fold, a full round-robin tournament is conducted over all possible patient pairs. For a test dataset containing N patients, the total number of pairwise comparisons is calculated as follows:

```text
Number of patient pairs = N(N − 1) / 2
```

Patients are ranked according to their total win counts using the Borda count method. Predictive discrimination is evaluated using Harrell's concordance index (C-index).

## Requirements

The analysis requires Python 3.9 or later and the following Python libraries:

- `numpy`
- `pandas`
- `scikit-learn`
- `lifelines`
- `torch`
- `torchtuples`
- `pycox`
- `openai`
- `matplotlib`

The required libraries can be installed using the following command:

```bash
pip install numpy pandas scikit-learn lifelines torch torchtuples pycox openai matplotlib
```

An OpenAI API key is required for LLM fine-tuning and evaluation. The API key can be configured using the following command:

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

## Reproducing the Experiments

All analysis scripts automatically iterate over the four data folds (`fold_1` through `fold_4`) and save the experimental outputs in the `results/` directory.

### WHAS500

The benchmark survival models can be estimated using the following commands:

```bash
python code/whas/whas_cox_regression_4folds.py
python code/whas/whas_deepsurv_4folds.py
```

The pairwise datasets can be constructed and the LLMs can be fine-tuned using the following commands:

```bash
python code/whas/prep_whas_pairwise_4folds.py
python code/whas/llm_4_openai_finetune_whas_4folds.py
```

The round-robin tournament evaluation and covariate reasoning analysis can be conducted using the following commands:

```bash
python code/whas/llm_5_openai_eval_whas_4folds.py --version v44
python code/whas/analyze_reasoning_whas_4folds.py
```

### METABRIC

The benchmark survival models can be estimated using the following commands:

```bash
python code/metabric/metabric_cox_regression_4folds.py
python code/metabric/metabric_deepsurv_4folds.py
```

The pairwise datasets can be constructed and the LLMs can be fine-tuned using the following commands:

```bash
python code/metabric/prep_metabric_pairwise_4folds.py --num-pairs all
python code/metabric/llm_4_openai_finetune_metabric_4folds.py --num-pairs 1000
```

The round-robin tournament evaluation and covariate reasoning analysis can be conducted using the following commands:

```bash
python code/metabric/llm_5_openai_eval_metabric_4folds.py --num-pairs 1000
python code/metabric/analyze_reasoning_metabric_4folds.py --num-pairs 1000
```

The `--num-pairs` argument specifies the number of patient pairs used for LLM fine-tuning. The available options are `1000`, `2000`, and `3000`.

## Associated Study

Research code associated with the working paper:

**Risk prediction and clinical reasoning using a large language model**
