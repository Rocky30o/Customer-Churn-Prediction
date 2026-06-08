import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def evaluate_model(model, X_test, y_test, model_name):
    """
    Computes standard evaluation metrics for a trained model.
    """
    y_pred = model.predict(X_test)
    # Ensure binary or probability outputs for ROC-AUC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        # Fallback if model doesn't support predict_proba
        y_prob = y_pred
        
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }
    
    return metrics, y_pred, y_prob

def plot_confusion_matrices(models_dict, X_test, y_test, output_dir):
    """
    Plots confusion matrices side-by-side for all models and saves the image.
    """
    num_models = len(models_dict)
    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 5))
    if num_models == 1:
        axes = [axes]
        
    for idx, (name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Format percentages and raw numbers
        group_names = ['True Neg', 'False Pos', 'False Neg', 'True Pos']
        group_counts = ["{0:0.0f}".format(value) for value in cm.flatten()]
        group_percentages = ["{0:.2%}".format(value) for value in cm.flatten()/np.sum(cm)]
        labels = [f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
        labels = np.asarray(labels).reshape(2,2)
        
        sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False, ax=axes[idx],
                    xticklabels=['Retained (0)', 'Churned (1)'],
                    yticklabels=['Retained (0)', 'Churned (1)'])
        axes[idx].set_title(f"{name} Confusion Matrix", fontsize=14, weight='bold')
        axes[idx].set_xlabel('Predicted Label')
        axes[idx].set_ylabel('True Label')
        
    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def plot_feature_importance(model, feature_names, model_name, output_dir, top_n=10):
    """
    Extracts, plots, and saves feature importances for tree-based models or coefficients for linear models.
    """
    plt.figure(figsize=(10, 6))
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        title = f"{model_name} - Top {top_n} Feature Importances"
        ylabel = "Relative Importance"
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
        title = f"{model_name} - Top {top_n} Feature Coefficients (Absolute Value)"
        ylabel = "Coefficient Value"
    else:
        print(f"Model {model_name} does not have feature importances or coefficients.")
        return
        
    # Create DataFrame of features and their importance
    feat_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(top_n)
    
    # Plotting
    sns.barplot(data=feat_imp, x='Importance', y='Feature', palette='viridis')
    plt.title(title, fontsize=16, weight='bold', pad=15)
    plt.xlabel(ylabel, fontsize=14)
    plt.ylabel("Features", fontsize=14)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, f"{model_name.lower().replace(' ', '_')}_feature_importance.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")

def generate_comparison_table(metrics_list):
    """
    Compiles a list of metric dicts into a markdown comparison table.
    """
    df = pd.DataFrame(metrics_list)
    # Format floating numbers for neat display
    cols_to_format = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    for col in cols_to_format:
        if col in df.columns:
            df[col] = df[col].map(lambda x: f"{x:.4f}")
            
    markdown_table = df.to_markdown(index=False)
    return markdown_table
