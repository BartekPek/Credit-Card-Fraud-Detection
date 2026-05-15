import os
import shap
import matplotlib.pyplot as plt
from pathlib import Path

os.environ['LOKY_MAX_CPU_COUNT'] = '4'

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from src.data_prep import load_and_split_data
from src.evaluation_with_cv import evaluate_model, evaluate_with_cv, find_optimal_threshold

BASE_DIR = Path.cwd()
DATA_FILE = BASE_DIR / 'data' / 'creditcard.csv' 

def main():
    # 1. Load and split the dataset.
    print(">>> 1. Loading and splitting data (Hold-out Test Set)...")
    X_train, X_test, y_train, y_test = load_and_split_data(DATA_FILE)
    
    # 2. Define the baseline and XGBoost models.
    print(">>> 2. Configuring models (Baseline vs GPU XGBoost)...")
    
    # Baseline logistic regression model.
    baseline_model = LogisticRegression(max_iter=1000, class_weight='balanced', n_jobs=-1)
    
    xgb_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('model', XGBClassifier(
            n_estimators=1000,
            learning_rate=0.01,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=10,
            verbosity=0,
            device='cuda' 
        ))
    ])
    
    # Evaluate the baseline model first.
    print("\n>>> [BENCHMARK] Training and evaluating Baseline (Logistic Regression)...")
    baseline_model.fit(X_train, y_train)
    y_proba_base = baseline_model.predict_proba(X_test)[:, 1]
    
    # Use the default 0.5 threshold for the balanced baseline model.
    evaluate_model(y_test, y_proba_base, threshold=0.5, model_name="Logistic Regression (Baseline)")
    
    # 3. Perform cross-validation to check model stability.
    print("\n>>> 3. Running Cross-Validation for XGBoost...")
    evaluate_with_cv(xgb_pipeline, X_train, y_train, cv_splits=5)
    
    # 4. Train the final XGBoost model on the entire training set.
    print("\n>>> 4. Training the final model on the entire training set...")
    xgb_pipeline.fit(X_train, y_train)
    
    # 5. Find the optimal decision threshold based on the training set.
    print("\n>>> 5. Searching for the optimal decision threshold...")
    y_proba_train = xgb_pipeline.predict_proba(X_train)[:, 1]
    best_thresh = find_optimal_threshold(y_train, y_proba_train)
    
    # 6. Evaluate the final model on the unseen test data.
    print("\n>>> 6. Testing on unseen data (Test Set)...")
    y_proba_test = xgb_pipeline.predict_proba(X_test)[:, 1]
    evaluate_model(y_test, y_proba_test, threshold=best_thresh, model_name="XGBoost (GPU)")
    
    # 7. Generate SHAP values for model explainability.
    print("\n>>> 7. Generating SHAP explanations (XAI)...")
    final_model = xgb_pipeline.named_steps['model']
    explainer = shap.TreeExplainer(final_model)
    
    X_sample = X_test.sample(1000, random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("Feature importance via SHAP (Impact on Model Output)")
    plt.show()
    
if __name__ == "__main__":
    main()