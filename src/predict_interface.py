import pandas as pd
import numpy as np
import os
import joblib

def create_prediction_input(tenure, monthly_charges, contract, internet_service, payment_method):
    """
    Creates a raw dictionary representing a single customer with user inputs 
    and sensible default values for other demographic/service features.
    """
    # Compute TotalCharges as tenure * monthly_charges
    # For a tenure of 0, TotalCharges is 0
    total_charges = tenure * monthly_charges
    
    # Base dictionary with standard default profiles (non-churn characteristics)
    customer_dict = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': tenure,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': internet_service,
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': contract,
        'PaperlessBilling': 'Yes',
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    
    # If InternetService is 'No', override security/backup/streaming columns to 'No internet service'
    if internet_service == 'No':
        for col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
            customer_dict[col] = 'No internet service'
            
    return pd.DataFrame([customer_dict])

def preprocess_new_input(df_input, scaler, feature_names):
    """
    Preprocesses the new user input DataFrame to align exactly with the trained model features.
    """
    df_encoded = df_input.copy()
    
    # 1. Map binary variables
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0})
            
    if 'gender' in df_encoded.columns:
        df_encoded['gender'] = df_encoded['gender'].map({'Female': 1, 'Male': 0})
        df_encoded = df_encoded.rename(columns={'gender': 'gender_Female'})

    # 2. One-hot encode multiclass variables
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                'Contract', 'PaymentMethod']
    
    # Apply dummy encoding
    df_encoded = pd.get_dummies(df_encoded, columns=cat_cols)
    
    # 3. Align columns with training feature set (filling missing dummy columns with 0)
    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
    
    # 4. Scale numeric columns
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df_encoded[numeric_cols] = scaler.transform(df_encoded[numeric_cols])
    
    return df_encoded

def predict_churn(tenure, monthly_charges, contract, internet_service, payment_method, model, scaler, feature_names):
    """
    Predicts customer churn and returns classification labels and probabilities.
    """
    # Create input df
    df_raw = create_prediction_input(tenure, monthly_charges, contract, internet_service, payment_method)
    
    # Preprocess
    df_processed = preprocess_new_input(df_raw, scaler, feature_names)
    
    # Predict
    prediction = model.predict(df_processed)[0]
    
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(df_processed)[0][1] # Probability of Churn (class 1)
    else:
        probability = float(prediction)
        
    result = "Likely to Churn" if prediction == 1 else "Not Likely to Churn"
    
    return result, probability

if __name__ == "__main__":
    # Test script if executed directly
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    
    # Try to load artifacts
    try:
        model = joblib.load(os.path.join(models_dir, "xgb_classifier.pkl"))
        scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))
        
        print("\n--- Testing Prediction Interface ---")
        # Scenario A: Risky customer (High charge, short tenure, month-to-month contract)
        res_a, prob_a = predict_churn(
            tenure=2, 
            monthly_charges=85.5, 
            contract='Month-to-month', 
            internet_service='Fiber optic', 
            payment_method='Electronic check', 
            model=model, scaler=scaler, feature_names=feature_names
        )
        print(f"Scenario A (High Risk): {res_a} (Probability: {prob_a:.2%})")
        
        # Scenario B: Safe customer (Low charge, long tenure, 2-year contract)
        res_b, prob_b = predict_churn(
            tenure=60, 
            monthly_charges=25.0, 
            contract='Two year', 
            internet_service='DSL', 
            payment_method='Credit card (automatic)', 
            model=model, scaler=scaler, feature_names=feature_names
        )
        print(f"Scenario B (Low Risk): {res_b} (Probability: {prob_b:.2%})")
        
    except Exception as e:
        print(f"Artifacts not ready to test: {e}. Run main.py training script first.")
