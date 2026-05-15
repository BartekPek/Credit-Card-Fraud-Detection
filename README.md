# Credit Card Fraud Detection: GPU-Accelerated XGBoost & Explainable AI

## Project Overview
This project is an end-to-end Machine Learning pipeline designed to detect fraudulent credit card transactions. Dealing with a highly imbalanced dataset (frauds account for ~0.17%), the primary goal was not just to achieve high accuracy, but to **optimize business value** by finding the perfect balance between catching true frauds (Recall) and minimizing false alarms that block legitimate customers (Precision).

## Tech Stack & Architecture
* **Modeling:** XGBoost (GPU-accelerated), Logistic Regression (Baseline)
* **Techniques:** SMOTE (Synthetic Minority Over-sampling Technique), Scikit-Learn Pipelines
* **Evaluation:** Stratified K-Fold Cross-Validation, Dynamic Threshold Tuning
* **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations)
* **Language:** Python 

## Methodology & Engineering Best Practices
To avoid common pitfalls in imbalanced classification, the following strict methodologies were applied:

1. **No Data Leakage:** A "Hold-out Test Set" (20%) was kept strictly unseen. SMOTE was applied **only** inside the Cross-Validation folds on the training data using `imblearn.pipeline`.
2. **Dynamic Threshold Tuning:** Instead of using the default 0.5 threshold, a custom function calculates the exact threshold that mathematically maximizes the F1-Score on the training set (found to be `~0.92`), significantly reducing Customer Friction (False Positives).
3. **GPU Acceleration:** Using `device='cuda'` in XGBoost slashed the training time of a 1000-estimator ensemble from minutes to seconds.

## Business & Data Insights: Transaction Amount Patterns

A key discovery during the Exploratory Data Analysis (EDA) phase was the non-linear relationship between transaction volumes and fraudulent activity. Since the raw transaction values were highly skewed, a log transformation (`np.log1p`) was applied to better analyze the distribution.

<p align="center">
  <img src="images/log_amount_density.png" alt="Log Amount Density by Class" width="600"/>
</p>

### Core Findings & Hypotheses:
* **Card Testing Detection:** The normalized density plot reveals an aggressive spike in fraudulent transactions at near-zero amounts (log value ~0-1, representing $0 to $2). This mathematically captures typical **"Card Testing"** behavior — fraudsters running automated micro-transactions to verify if skimmmed credit cards are active before attempting major thefts.
* **Evading Detection:** The fraud distribution shows a secondary peak that perfectly overlaps with the "belly" of legitimate transactions (log value 4-5). This confirms that perpetrators deliberately mimic normal day-to-day spending sizes to fly under standard heuristic-based bank radars.
* **Value for XGBoost:** While linear correlation between the `Amount` feature and the target variable is near zero, these distinct non-linear operational patterns provide powerful splitting criteria for tree-based models like XGBoost.

## Business Results
The model was evaluated against a Baseline (Logistic Regression). The XGBoost model successfully maintained high recall while drastically reducing false alarms.

**XGBoost (GPU) Final Test Set Performance:**
* **ROC-AUC:** `0.9804`
* **Recall:** `0.8571` (Caught 86% of all frauds)
* **Precision:** `0.7119` (Low false alarm rate)
* **F1-Score:** `0.7778`

### Confusion Matrix Comparison
* **Baseline (Logistic Regression):** Caught 90 frauds, but generated **1,437 False Positives**, which would overwhelm customer service.
* **Optimized XGBoost:** Caught 84 frauds and generated only **34 False Positives** — a **>97% reduction in false alarms**.

<p align="center">
  <img src="images/confusion_matrix.png" alt="XGBoost Confusion Matrix" width="500"/>
</p>

## Explainable AI (SHAP)
To ensure the model is not a "black box," SHAP values were extracted to understand feature impacts on predictions.

<p align="center">
  <img src="images/shap_summary.png" alt="SHAP Summary Plot" width="500"/>
</p>

**Key Insights:**
* Features `V4`, `V14`, and `V12` are the strongest predictors.
* Low values of `V14` and high values of `V4` strongly push the model to classify a transaction as fraudulent.

## How to Run
1. **Dataset:** Download the `creditcard.csv` dataset from [Kaggle](https://www.kaggle.com/datasets/whenamancodes/fraud-detection) and place it inside the `data/` directory.
2. Run the main pipeline:
```bash
python run_model.py