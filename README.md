# Titanic Survival Prediction — Feature Engineering, Interpretability & Experiment Tracking

A complete classification pipeline on the Titanic dataset covering custom feature engineering, sklearn pipelines, SHAP-based model interpretability, and MLflow experiment tracking.

---

## Project Overview

The goal is to predict passenger survival using engineered features derived from raw passenger data, then explain *why* the model makes each prediction using SHAP values, and track all experiments systematically using MLflow.

This project goes beyond basic model training — the focus is on building a pipeline worthy of production, understanding model decisions at the individual prediction level, and treating model selection as a reproducible experiment rather than a one-time trail.


## Dataset

**Source:** [Kaggle — Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)  
**Size:** 891 passengers, 12 raw features  
**Target:** `Survived` (0 = Did not survive, 1 = Survived)

## Approach

### 1. Feature Engineering
Raw passenger data was extended with 8 engineered features. Each feature was motivated by a specific survival hypothesis:

| Feature | Reasoning |
|---|---|
| `Title` | Extracted from Name. "Master" predicts children, "Mrs" predicts married women — both high-survival groups |
| `Family_Size` | Passengers traveling alone vs. in large groups had different evacuation dynamics |
| `Is_Alone` | Binary flag — solo travelers had lower survival rates |
| `Family_Type` | Bucketed into Alone / Small (2–4) / Large (5+) based on survival rate analysis | The Thought process about this is that those who are alone would probably not worry about anyone except themselves and they will try to escape as fast as possible and also with large families
| `Sex_Pclass` | Interaction feature — gender and class combined capture the "women and children first" policy per deck |
| `Fare_Indiv` | Fare divided by group size — corrects for shared tickets where raw fare is inflated |
| `Has_Cabin` | Missingness indicator — cabin records correlate with wealth (Class 1) which correlates with survival |
| `Deck` | Extracted from Cabin letter — upper decks were closer to lifeboats |

### 2. Preprocessing Pipeline
A custom `TitanicFeaturizer` was implemented as a proper sklearn `BaseEstimator / TransformerMixin`. It learns statistics (e.g., median age per title group) from the training set in `fit()` and applies them in `transform()` — ensuring no data leakage at inference time.

The full pipeline:
```
TitanicFeaturizer → ColumnTransformer (imputation + scaling + OHE) → RandomForestClassifier
```

### 3. Modeling
Three models were trained and compared on an 80/20 stratified split:

| Model | Accuracy | F1 (Survived) | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.827 | 0.800 | 0.822 |
| Random Forest | 0.821 | 0.795 | 0.817 |
| Deep Learning (PyTorch) | 0.810 | 0.776 | 0.803 |
| **RF + DL Ensemble** | — | — | **0.867** |

### 4. Experiment Tracking (MLflow)
Four experiments were logged with varying hyperparameters:

| Run Name | n_estimators | max_depth | criterion | ROC-AUC |
|---|---|---|---|---|
| Baseline_RF | 100 | None | gini | 0.9099 |
| Constrained_Depth | 100 | 5 | gini | 0.8866 |
| High_Complexity | 200 | 15 | gini | 0.9062 |
| **Balanced_Entropy** | **150** | **8** | **entropy** | **0.9106** |

Best run retrieved programmatically using `mlflow.search_runs()` and loaded directly from the artifact store for final evaluation.

### 5. SHAP Interpretability
SHAP values were computed on the test set to explain model decisions at both the global and individual prediction level:

- **Summary plot (beeswarm):** Shows which features push predictions toward survival or death across all test passengers
- **Bar plot:** Global feature importance ranked by mean absolute SHAP value
- **Waterfall plot:** Single misclassified passenger explained — shows exactly which features pushed the model toward the wrong prediction and by how much

**Top 3 features by SHAP importance:**
1. `Sex_Pclass` — strongest single predictor; male third-class passengers had a large negative SHAP contribution
2. `Title` — "Master" (young boys) had a strong positive contribution; "Mr" had a strong negative one
3. `Fare_Indiv` — higher individual fare strongly associated with survival

### 6. Error Analysis
Misclassified passengers were systematically analyzed:

- The model made more **False Negatives** (survivors predicted as dead) than False Positives
- First-class men (`Sex_Pclass = male_1`) were disproportionately misclassified — they were wealthy (survival signal) but male (death signal), creating conflicting feature pressure
- False Negatives are the more costly error here: falsely predicting death for a survivor is a worse outcome than flagging a non-survivor as survived

---

## Project Structure

```
titanic-survival-prediction/
│
├── Titanic_Survival_Prediction.ipynb      # Main notebook
├── Model_Interpretability_Experiment_Tracking.ipynb  # SHAP + MLflow notebook
logs (auto-generated after running) 
└── README.md
```

## Key Takeaways

- A custom sklearn transformer (`TitanicFeaturizer`) has everything inside it which are feature engineering inside the pipeline — no leakage between train and test
- SHAP and Random Forest feature importance tell different stories: RF importance is biased toward high-cardinality features; SHAP measures actual contribution per prediction
- Picking the best model by test set ROC-AUC across multiple runs inflates estimates — the correct approach is cross-validation for selection, test set for final reporting only
- Ensemble averaging of RF and DL probability outputs (not hard predictions) gave a meaningful ROC-AUC boost from 0.910 to 0.867

---

## Results

| Metric | Value |
|---|---|
| Best Single Model ROC-AUC | 0.9106 (Balanced_Entropy RF) |
| Ensemble ROC-AUC | 0.867 |
| Best F1 on Survived Class | 0.800 |
| MLflow Experiments Logged | 4 |
| Engineered Features | 8 |
