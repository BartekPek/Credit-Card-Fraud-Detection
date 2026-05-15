import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate

def evaluate_with_cv(model, X, y, cv_splits=5):
    """Performs cross-validation and returns averaged evaluation metrics."""
    
    print(f'\nStarting {cv_splits}-fold cross-validation...')
    
    # Maintains class proportions across all folds.
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    
    scoring = {'roc_auc': 'roc_auc', 'f1': 'f1', 'recall': 'recall', 'precision': 'precision'}
    
    scores = cross_validate(model, X, y, scoring=scoring, return_train_score=False)

    print('--- Cross-Validation Results (Mean +- Std. Dev.) ---')
    print(f"ROC-AUC:   {np.mean(scores['test_roc_auc']):.4f} +/- {np.std(scores['test_roc_auc']):.4f}")
    print(f"F1-Score:  {np.mean(scores['test_f1']):.4f} +/- {np.std(scores['test_f1']):.4f}")
    print(f"Recall:    {np.mean(scores['test_recall']):.4f} +/- {np.std(scores['test_recall']):.4f}")
    
    return scores
    
def find_optimal_threshold(y_true, y_proba):
    """Finds the decision threshold that maximizes the F1-Score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    
    # Prevents division by zero during F1 calculation.
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"\n[Auto-Tuning] Found optimal threshold: {optimal_threshold:.4f} (Max F1: {f1_scores[optimal_idx]:.4f})")
    
    return optimal_threshold

def evaluate_model(y_true, y_proba, threshold=0.5, model_name='Model'):
    """Calculates test set metrics and plots the confusion matrix for a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    
    print(f"\n--- Final Test Set Results: {model_name} (Threshold: {threshold:.4f}) ---")
    print(f"ROC-AUC:   {roc_auc_score(y_true, y_proba):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred):.4f}")
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Confusion Matrix ({model_name} @ {threshold:.2f})')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()