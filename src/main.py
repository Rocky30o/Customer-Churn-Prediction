import os
import joblib
import pandas as pd
from download_data import download_dataset
from preprocessing import load_data, inspect_data, clean_data, preprocess_and_split
from eda import generate_all_plots
from models import train_logistic_regression, train_random_forest, train_xgboost, save_model
from evaluate import evaluate_model, plot_confusion_matrices, plot_feature_importance, generate_comparison_table
from predict_interface import predict_churn

def run_pipeline():
    # Setup paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "Telco-Customer-Churn.csv")
    models_dir = os.path.join(base_dir, "models")
    outputs_dir = os.path.join(base_dir, "outputs")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    print("==================================================")
    print("    Customer Churn Prediction ML Pipeline        ")
    print("==================================================")
    
    # 1. Download dataset if not exists
    if not os.path.exists(data_path):
        print("Dataset not found locally. Triggering download...")
        success = download_dataset()
        if not success:
            print("Pipeline aborted due to download error.")
            return
    else:
        print("Dataset already exists locally.")
        
    # 2. Preprocessing & Inspection
    df = load_data(data_path)
    inspect_data(df)
    
    # 3. Generate EDA Plots
    print("\n[Step 3] Generating EDA visualizations...")
    generate_all_plots(df, outputs_dir)
    
    # 4. Clean & Split
    print("\n[Step 4] Cleaning and splitting dataset...")
    df_cleaned = clean_data(df)
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess_and_split(df_cleaned)
    
    # Save preprocessing metadata for prediction interface
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(models_dir, "feature_names.pkl"))
    print("Preprocess artifacts (scaler.pkl, feature_names.pkl) saved.")
    
    # 5. Train Models
    print("\n[Step 5] Training models...")
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)
    
    # Save trained models
    save_model(lr_model, os.path.join(models_dir, "logistic_regression.pkl"))
    save_model(rf_model, os.path.join(models_dir, "random_forest.pkl"))
    save_model(xgb_model, os.path.join(models_dir, "xgb_classifier.pkl"))
    
    # 6. Evaluate Models
    print("\n[Step 6] Evaluating models...")
    models = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
        "XGBoost": xgb_model
    }
    
    metrics_list = []
    for name, model in models.items():
        metrics, _, _ = evaluate_model(model, X_test, y_test, name)
        metrics_list.append(metrics)
        
    # Generate and print performance comparison table
    markdown_table = generate_comparison_table(metrics_list)
    print("\n=== Model Performance Comparison ===")
    print(markdown_table)
    print("====================================\n")
    
    # Save markdown comparison table
    table_path = os.path.join(outputs_dir, "model_comparison.md")
    with open(table_path, "w") as f:
        f.write("# Model Performance Comparison\n\n")
        f.write(markdown_table)
    print(f"Saved: {table_path}")
    
    # Plot and save confusion matrices
    plot_confusion_matrices(models, X_test, y_test, outputs_dir)
    
    # Plot feature importances
    plot_feature_importance(rf_model, feature_names, "Random Forest", outputs_dir)
    plot_feature_importance(xgb_model, feature_names, "XGBoost", outputs_dir)
    plot_feature_importance(lr_model, feature_names, "Logistic Regression", outputs_dir)
    
    # 7. Test Prediction System
    print("\n[Step 7] Testing prediction interface...")
    res_a, prob_a = predict_churn(
        tenure=2, monthly_charges=85.5, contract='Month-to-month', 
        internet_service='Fiber optic', payment_method='Electronic check',
        model=xgb_model, scaler=scaler, feature_names=feature_names
    )
    print(f"Test Scenario A (New Customer, High Charges): {res_a} (Probability: {prob_a:.2%})")
    
    res_b, prob_b = predict_churn(
        tenure=60, monthly_charges=25.0, contract='Two year', 
        internet_service='DSL', payment_method='Credit card (automatic)',
        model=xgb_model, scaler=scaler, feature_names=feature_names
    )
    print(f"Test Scenario B (Loyal Customer, Low Charges): {res_b} (Probability: {prob_b:.2%})")
    
    print("\nPipeline execution completed successfully!")

if __name__ == "__main__":
    run_pipeline()
