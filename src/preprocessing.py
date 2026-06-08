import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """
    Loads the Telco Customer Churn dataset from a CSV file.
    
    Parameters:
    file_path (str): Path to the CSV file.
    
    Returns:
    pd.DataFrame: Loaded DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Please run download_data.py first.")
    
    df = pd.read_csv(file_path)
    print("=== Dataset Loaded Successfully ===")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    return df

def inspect_data(df):
    """
    Performs initial exploratory inspection of the dataframe.
    """
    print("=== Dataset Info ===")
    print(df.info())
    print("\n=== Missing Values Check ===")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values (as NaN) detected initially.")
    
    print("\n=== Duplicate Records Check ===")
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")
    
    print("\n=== Target Variable (Churn) Distribution ===")
    churn_counts = df['Churn'].value_counts()
    churn_pct = df['Churn'].value_counts(normalize=True) * 100
    for val, count in churn_counts.items():
        print(f"Churn = {val}: {count} ({churn_pct[val]:.2f}%)")
    print("==================================\n")

def clean_data(df):
    """
    Cleans the dataframe by handling data types, missing values, and dropping unused columns.
    
    Key Step:
    TotalCharges is read as a string because of blank spaces ' ' in some rows.
    We convert these to NaN, impute them, and convert the column to float.
    """
    df_clean = df.copy()
    
    # 1. Drop customerID since it has no predictive power
    if 'customerID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['customerID'])
        print("Dropped 'customerID' column.")
        
    # 2. Handle TotalCharges blank spaces
    # Find blank spaces
    blanks = df_clean[df_clean['TotalCharges'].str.strip() == '']
    print(f"Found {len(blanks)} rows with blank spaces in 'TotalCharges'.")
    
    # Replace blank spaces with NaN and convert to float
    df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    
    # Impute missing TotalCharges with 0 (since tenure for all these rows is 0, they are new customers)
    nan_count_before = df_clean['TotalCharges'].isnull().sum()
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0.0)
    print(f"Imputed {nan_count_before} NaN values in 'TotalCharges' with 0.0 (tenure is 0 for these customers).")
    
    # Ensure SeniorCitizen is treated as categorical or numeric correctly
    # It's already 0/1, so we can keep it as numeric
    
    return df_clean

def preprocess_and_split(df, target_col='Churn', test_size=0.2, random_state=42):
    """
    Encodes categorical features and splits the data into training and testing sets.
    
    We map binary columns (Yes/No, Male/Female) to 0/1, and One-Hot encode multiclass variables.
    """
    df_encoded = df.copy()
    
    # 1. Map binary variables
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0})
            
    if 'gender' in df_encoded.columns:
        df_encoded['gender'] = df_encoded['gender'].map({'Female': 1, 'Male': 0})
        df_encoded = df_encoded.rename(columns={'gender': 'gender_Female'}) # 1=Female, 0=Male
        print("Mapped binary variables to 0/1.")

    # 2. Identify multiclass categorical features
    # These are columns of object type that are not binary
    cat_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)
        
    print(f"Multiclass categorical columns to One-Hot Encode: {cat_cols}")
    
    # Perform One-Hot Encoding
    df_encoded = pd.get_dummies(df_encoded, columns=cat_cols, drop_first=True)
    print(f"Feature space shape after One-Hot Encoding: {df_encoded.shape}")
    
    # 3. Split features and target
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]
    
    # Split train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # 4. Scale numeric columns
    # Scaling is crucial for distance-based and gradient-based models like Logistic Regression.
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    print(f"Scaled numeric columns: {numeric_cols}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X_train.columns.tolist(), scaler

# Helper imports for standalone runs
import os
