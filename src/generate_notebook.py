import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.9.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Helper function to append markdown cells
    def add_markdown(source_lines):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source_lines]
        })

    # Helper function to append code cells
    def add_code(source_lines):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source_lines]
        })

    # --- CELL 1: Header & Objective ---
    add_markdown([
        "# Customer Churn Prediction using Machine Learning",
        "### A Comprehensive End-to-End Data Science Project",
        "",
        "**Objective:** Build a machine learning model that predicts whether a customer is likely to leave (churn) a telecom provider based on demographic, subscription, and usage-related information.",
        "",
        "**Target Variable:** `Churn` (Yes = Customer left, No = Customer stayed)",
        "",
        "---",
        "*Created for college students and entry-level developers preparing for internship/job interviews. Detailed comments are provided for every single step.*"
    ])

    # --- CELL 2: Setup and Imports ---
    add_markdown([
        "## 1. Setup & Import Libraries",
        "Before starting, we import all the necessary libraries for data manipulation, cleaning, visualization, model building, and evaluation."
    ])
    add_code([
        "# Data Manipulation Libraries",
        "import pandas as pd",
        "import numpy as np",
        "",
        "# Data Visualization Libraries",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "",
        "# Model Preprocessing & Building Libraries",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.preprocessing import StandardScaler",
        "from sklearn.linear_model import LogisticRegression",
        "from sklearn.ensemble import RandomForestClassifier",
        "from xgboost import XGBClassifier",
        "",
        "# Evaluation Metrics",
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix",
        "import joblib",
        "import os",
        "",
        "# Set up modern visualization theme",
        "sns.set_theme(style=\"whitegrid\")",
        "plt.rcParams['figure.figsize'] = (10, 6)",
        "print(\"Libraries imported successfully!\")"
    ])

    # --- CELL 3: Data Loading and Inspection ---
    add_markdown([
        "## 2. Data Understanding",
        "We load the Telco Customer Churn dataset, check its dimensions, verify column data types, look for missing values, and inspect the distribution of our target variable (`Churn`)."
    ])
    add_code([
        "# Define path to the local dataset",
        "data_path = 'data/Telco-Customer-Churn.csv'",
        "",
        "# Load dataset using Pandas",
        "df = pd.read_csv(data_path)",
        "",
        "# Display the first 5 records of the dataset",
        "print(\"=== First 5 Records ===\")",
        "display(df.head())"
    ])

    # --- CELL 4: Check Shape and Info ---
    add_code([
        "# Display structural information of the dataset",
        "print(\"=== Dataset Structural Info ===\")",
        "df.info()"
    ])

    # --- CELL 5: Missing and Duplicate Check ---
    add_code([
        "# Checking for duplicate records",
        "duplicates = df.duplicated().sum()",
        "print(f\"Number of duplicate rows: {duplicates}\")",
        "",
        "# Checking for missing values (represented as NaN)",
        "print(\"\\n=== Missing Values Check ===\")",
        "print(df.isnull().sum())"
    ])

    # --- CELL 6: Churn Distribution ---
    add_code([
        "# Target Variable Distribution",
        "print(\"=== Target Variable Distribution (Churn) ===\")",
        "churn_counts = df['Churn'].value_counts()",
        "churn_pct = df['Churn'].value_counts(normalize=True) * 100",
        "for val, count in churn_counts.items():",
        "    print(f\"Churn = {val}: {count} ({churn_pct[val]:.2f}%)\")"
    ])

    # --- CELL 7: Data Cleaning explanation ---
    add_markdown([
        "## 3. Data Cleaning",
        "During data inspection, we noticed that:",
        "1. **`customerID`** is a unique identifier. It does not carry any predictive pattern and can be dropped to reduce noise.",
        "2. **`TotalCharges`** is read as an `object` (string) despite containing numeric values. This happens because there are some rows with blank spaces `' '` (which are not caught as standard nulls by `.isnull()`). Let's investigate these blank spaces.",
        "3. Convert **`TotalCharges`** to float and impute the blanks."
    ])
    add_code([
        "# Locate rows where 'TotalCharges' contains blank spaces",
        "blank_rows = df[df['TotalCharges'].str.strip() == '']",
        "print(f\"Number of rows with blank space in 'TotalCharges': {len(blank_rows)}\")",
        "print(\"\\nDisplaying tenure for these blank-space rows:\")",
        "print(blank_rows[['tenure', 'MonthlyCharges', 'TotalCharges']])"
    ])

    # --- CELL 8: Doing the cleaning ---
    add_markdown([
        "> **Interview Note:** Note that all customers with blank `TotalCharges` have a `tenure` of 0. This means they are brand new customers who have signed up but haven't been billed yet! Filling their `TotalCharges` with `0.0` is logical and mathematically sound."
    ])
    add_code([
        "# Drop customerID column",
        "df_clean = df.drop(columns=['customerID'])",
        "",
        "# Replace empty spaces with NaN, convert column to float, and fill NaN with 0.0",
        "df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(r'^\\s*$', np.nan, regex=True)",
        "df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')",
        "df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0.0)",
        "",
        "# Verify data type conversion",
        "print(f\"TotalCharges data type: {df_clean['TotalCharges'].dtype}\")",
        "print(f\"Remaining missing values in TotalCharges: {df_clean['TotalCharges'].isnull().sum()}\")"
    ])

    # --- CELL 9: EDA Visualizations intro ---
    add_markdown([
        "## 4. Exploratory Data Analysis (EDA)",
        "Visualizing patterns between customer behaviors, subscription packages, and the likelihood of churning using `Matplotlib` and `Seaborn`."
    ])

    # --- CELL 10: Churn pie plot ---
    add_code([
        "# 4.1 Churn Distribution (Pie Chart)",
        "plt.figure(figsize=(7, 6))",
        "colors = ['#2E86C1', '#EC7063']",
        "plt.pie(df_clean['Churn'].value_counts(), labels=['Retained (No)', 'Churned (Yes)'], ",
        "        autopct='%1.1f%%', startangle=90, colors=colors, explode=(0, 0.1), shadow=True,",
        "        textprops={'fontsize': 13, 'weight': 'bold'})",
        "plt.title(\"Overall Customer Churn Distribution\", fontsize=16, weight='bold', pad=20)",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 11: Contract Type vs Churn ---
    add_code([
        "# 4.2 Contract Type vs Churn",
        "plt.figure(figsize=(10, 6))",
        "temp_df = df_clean.groupby(['Contract', 'Churn']).size().reset_index(name='count')",
        "total_map = df_clean.groupby('Contract').size().to_dict()",
        "temp_df['percentage'] = temp_df.apply(lambda r: (r['count'] / total_map[r['Contract']]) * 100, axis=1)",
        "",
        "ax = sns.barplot(data=temp_df, x='Contract', y='percentage', hue='Churn', palette=colors)",
        "for p in ax.patches:",
        "    height = p.get_height()",
        "    if height > 0:",
        "        ax.annotate(f'{height:.1f}%', (p.get_x() + p.get_width() / 2., height),",
        "                    ha='center', va='bottom', fontsize=11, color='black', xytext=(0, 3), textcoords='offset points')",
        "",
        "plt.title(\"Churn Rate by Contract Type\", fontsize=16, weight='bold', pad=15)",
        "plt.xlabel(\"Contract Type\", fontsize=14)",
        "plt.ylabel(\"Percentage of Customers (%)\", fontsize=14)",
        "plt.ylim(0, 105)",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 12: Numeric Features Analysis ---
    add_code([
        "# 4.3 Numeric Features (Monthly Charges & Tenure) vs Churn",
        "fig, axes = plt.subplots(1, 2, figsize=(16, 6))",
        "",
        "# Monthly Charges vs Churn",
        "sns.kdeplot(data=df_clean[df_clean['Churn'] == 'No']['MonthlyCharges'], label='Retained', fill=True, color=colors[0], alpha=0.5, ax=axes[0])",
        "sns.kdeplot(data=df_clean[df_clean['Churn'] == 'Yes']['MonthlyCharges'], label='Churned', fill=True, color=colors[1], alpha=0.5, ax=axes[0])",
        "axes[0].set_title(\"Monthly Charges Distribution by Churn\", fontsize=14, weight='bold')",
        "axes[0].set_xlabel(\"Monthly Charges ($)\")",
        "axes[0].legend()",
        "",
        "# Tenure vs Churn",
        "sns.kdeplot(data=df_clean[df_clean['Churn'] == 'No']['tenure'], label='Retained', fill=True, color=colors[0], alpha=0.5, ax=axes[1])",
        "sns.kdeplot(data=df_clean[df_clean['Churn'] == 'Yes']['tenure'], label='Churned', fill=True, color=colors[1], alpha=0.5, ax=axes[1])",
        "axes[1].set_title(\"Tenure (Months) Distribution by Churn\", fontsize=14, weight='bold')",
        "axes[1].set_xlabel(\"Tenure in Months\")",
        "axes[1].legend()",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 13: Payment Method and Internet Service ---
    add_code([
        "# 4.4 Payment Method & Internet Service vs Churn",
        "fig, axes = plt.subplots(2, 1, figsize=(12, 12))",
        "",
        "# Internet Service vs Churn",
        "temp_internet = df_clean.groupby(['InternetService', 'Churn']).size().reset_index(name='count')",
        "total_internet = df_clean.groupby('InternetService').size().to_dict()",
        "temp_internet['percentage'] = temp_internet.apply(lambda r: (r['count'] / total_internet[r['InternetService']]) * 100, axis=1)",
        "sns.barplot(data=temp_internet, x='InternetService', y='percentage', hue='Churn', palette=colors, ax=axes[0])",
        "axes[0].set_title(\"Churn Rate by Internet Service Type\", fontsize=14, weight='bold')",
        "axes[0].set_ylabel(\"Percentage (%)\")",
        "axes[0].set_ylim(0, 105)",
        "",
        "# Payment Method vs Churn",
        "temp_payment = df_clean.groupby(['PaymentMethod', 'Churn']).size().reset_index(name='count')",
        "total_payment = df_clean.groupby('PaymentMethod').size().to_dict()",
        "temp_payment['percentage'] = temp_payment.apply(lambda r: (r['count'] / total_payment[r['PaymentMethod']]) * 100, axis=1)",
        "sns.barplot(data=temp_payment, x='PaymentMethod', y='percentage', hue='Churn', palette=colors, ax=axes[1])",
        "axes[1].set_title(\"Churn Rate by Payment Method\", fontsize=14, weight='bold')",
        "axes[1].set_ylabel(\"Percentage (%)\")",
        "axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=15)",
        "axes[1].set_ylim(0, 105)",
        "",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 14: Demographics grid ---
    add_code([
        "# 4.5 Demographic Analysis vs Churn",
        "fig, axes = plt.subplots(2, 2, figsize=(15, 12))",
        "demographics = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']",
        "titles = ['Gender vs Churn', 'Senior Citizen vs Churn (1 = Yes)', 'Partner Status vs Churn', 'Dependents vs Churn']",
        "",
        "for idx, col in enumerate(demographics):",
        "    row, c = idx // 2, idx % 2",
        "    temp_df = df_clean.groupby([col, 'Churn']).size().reset_index(name='count')",
        "    total_map = df_clean.groupby(col).size().to_dict()",
        "    temp_df['percentage'] = temp_df.apply(lambda r: (r['count'] / total_map[r[col]]) * 100, axis=1)",
        "    ",
        "    ax = sns.barplot(data=temp_df, x=col, y='percentage', hue='Churn', palette=colors, ax=axes[row, c])",
        "    axes[row, c].set_title(titles[idx], fontsize=13, weight='bold')",
        "    axes[row, c].set_ylabel(\"Percentage (%)\")",
        "    axes[row, c].set_ylim(0, 105)",
        "    ",
        "plt.suptitle(\"Demographic Columns vs Customer Churn Rate\", fontsize=18, weight='bold', y=0.99)",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 15: Correlation Heatmap ---
    add_code([
        "# 4.6 Correlation Matrix (Numeric & Binary Columns)",
        "df_corr = df_clean.copy()",
        "for col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']:",
        "    df_corr[col] = df_corr[col].map({'Yes': 1, 'No': 0})",
        "df_corr['gender'] = df_corr['gender'].map({'Female': 1, 'Male': 0})",
        "",
        "numeric_df = df_corr.select_dtypes(include=[np.number])",
        "plt.figure(figsize=(10, 8))",
        "sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)",
        "plt.title(\"Correlation Matrix Heatmap\", fontsize=15, weight='bold')",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 16: Feature Engineering intro ---
    add_markdown([
        "## 5. Feature Engineering",
        "We convert categorical features into numerical formats using:",
        "- **Label/Binary Mapping:** Map binary columns (`Yes`/`No`, `Male`/`Female`) directly to `1`/`0`.",
        "- **One-Hot Encoding:** Convert multiclass categorical variables (e.g. `Contract`, `InternetService`, `PaymentMethod`) into multiple binary columns (dummy variables) using `pd.get_dummies`.",
        "- **Feature Scaling:** Since variables have different ranges (e.g., tenure 0-72 months, Monthly Charges $18-$118), we scale them using `StandardScaler` so that all features contribute equally to models like Logistic Regression."
    ])
    add_code([
        "df_encoded = df_clean.copy()",
        "",
        "# Map binary features",
        "binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']",
        "for col in binary_cols:",
        "    df_encoded[col] = df_encoded[col].map({'Yes': 1, 'No': 0})",
        "    ",
        "# Map gender (1 for Female, 0 for Male)",
        "df_encoded['gender'] = df_encoded['gender'].map({'Female': 1, 'Male': 0})",
        "df_encoded = df_encoded.rename(columns={'gender': 'gender_Female'})",
        "",
        "# Extract multiclass columns to One-Hot Encode",
        "cat_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()",
        "df_encoded = pd.get_dummies(df_encoded, columns=cat_cols, drop_first=True)",
        "",
        "# Display final encoded feature shape",
        "print(f\"Encoded dataset shape: {df_encoded.shape}\")",
        "df_encoded.head()"
    ])

    # --- CELL 17: Split train and test ---
    add_code([
        "# Split features (X) and target (y)",
        "X = df_encoded.drop(columns=['Churn'])",
        "y = df_encoded['Churn']",
        "",
        "# Split into 80% Train, 20% Test, stratifying to preserve churn proportion",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)",
        "",
        "# Apply scaling on numerical columns",
        "numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']",
        "scaler = StandardScaler()",
        "",
        "# Fit on train set, transform on train and test sets",
        "X_train_scaled = X_train.copy()",
        "X_test_scaled = X_test.copy()",
        "X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])",
        "X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])",
        "",
        "print(f\"Training set size: {X_train.shape[0]} rows\")",
        "print(f\"Testing set size: {X_test.shape[0]} rows\")"
    ])

    # --- CELL 18: Model Building intro ---
    add_markdown([
        "## 6. Model Building",
        "We build and train three classification algorithms:",
        "1. **Logistic Regression:** A baseline linear model for classification.",
        "2. **Random Forest:** An ensemble tree-based model that builds multiple decision trees.",
        "3. **XGBoost:** A gradient boosting library optimized to build sequential decision trees, minimizing residual errors."
    ])
    add_code([
        "# 6.1 Initialize Models",
        "lr_model = LogisticRegression(random_state=42, max_iter=1000)",
        "rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)",
        "xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, eval_metric='logloss')",
        "",
        "# 6.2 Train Models",
        "print(\"Training Logistic Regression...\")",
        "lr_model.fit(X_train_scaled, y_train)",
        "",
        "print(\"Training Random Forest...\")",
        "rf_model.fit(X_train_scaled, y_train)",
        "",
        "print(\"Training XGBoost...\")",
        "xgb_model.fit(X_train_scaled, y_train)",
        "",
        "print(\"All models trained successfully!\")"
    ])

    # --- CELL 19: Model Evaluation ---
    add_markdown([
        "## 7. Model Evaluation",
        "We evaluate models on the test dataset using standard classification metrics:",
        "- **Accuracy:** Fraction of correct predictions.",
        "- **Precision:** Out of all positive predictions, how many were actually churned customers.",
        "- **Recall (Sensitivity):** Out of all actual churned customers, how many did the model correctly identify.",
        "- **F1 Score:** Harmonic mean of Precision and Recall.",
        "- **ROC-AUC:** Measures the model's ability to distinguish between classes (Area under Receiver Operating Characteristic curve)."
    ])
    add_code([
        "def compute_metrics(model, X_val, y_val, name):",
        "    preds = model.predict(X_val)",
        "    probs = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else preds",
        "    ",
        "    return {",
        "        'Model': name,",
        "        'Accuracy': accuracy_score(y_val, preds),",
        "        'Precision': precision_score(y_val, preds),",
        "        'Recall': recall_score(y_val, preds),",
        "        'F1 Score': f1_score(y_val, preds),",
        "        'ROC-AUC': roc_auc_score(y_val, probs)",
        "    }",
        "",
        "# Compute metrics for all models",
        "lr_metrics = compute_metrics(lr_model, X_test_scaled, y_test, 'Logistic Regression')",
        "rf_metrics = compute_metrics(rf_model, X_test_scaled, y_test, 'Random Forest')",
        "xgb_metrics = compute_metrics(xgb_model, X_test_scaled, y_test, 'XGBoost')",
        "",
        "# Render metrics in a nice table",
        "metrics_df = pd.DataFrame([lr_metrics, rf_metrics, xgb_metrics])",
        "display(metrics_df.round(4))"
    ])

    # --- CELL 20: Confusion Matrices ---
    add_code([
        "# Plot confusion matrices side-by-side",
        "models_dict = {",
        "    'Logistic Regression': lr_model,",
        "    'Random Forest': rf_model,",
        "    'XGBoost': xgb_model",
        "}",
        "",
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))",
        "for idx, (name, model) in enumerate(models_dict.items()):",
        "    preds = model.predict(X_test_scaled)",
        "    cm = confusion_matrix(y_test, preds)",
        "    ",
        "    group_names = ['True Neg', 'False Pos', 'False Neg', 'True Pos']",
        "    group_counts = [\"{0:0.0f}\".format(value) for value in cm.flatten()]",
        "    group_percentages = [\"{0:.2%}\".format(value) for value in cm.flatten()/np.sum(cm)]",
        "    labels = [f\"{v1}\\n{v2}\\n{v3}\" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]",
        "    labels = np.asarray(labels).reshape(2,2)",
        "    ",
        "    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False, ax=axes[idx],",
        "                xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])",
        "    axes[idx].set_title(f\"{name} Confusion Matrix\", fontsize=13, weight='bold')",
        "    axes[idx].set_xlabel('Predicted Label')",
        "    axes[idx].set_ylabel('True Label')",
        "    ",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 21: Feature Importance ---
    add_markdown([
        "## 8. Feature Importance Analysis",
        "Let's identify the most important features driving customer churn using the trained XGBoost model."
    ])
    add_code([
        "plt.figure(figsize=(10, 6))",
        "feat_importances = pd.Series(xgb_model.feature_importances_, index=X_train.columns)",
        "top_features = feat_importances.sort_values(ascending=False).head(10)",
        "",
        "sns.barplot(x=top_features.values, y=top_features.index, palette='viridis')",
        "plt.title(\"Top 10 Feature Importances (XGBoost)\", fontsize=15, weight='bold')",
        "plt.xlabel(\"Relative Importance Score\")",
        "plt.ylabel(\"Features\")",
        "plt.tight_layout()",
        "plt.show()"
    ])

    # --- CELL 22: Prediction System intro ---
    add_markdown([
        "## 9. Prediction System",
        "To make this project highly practical, we implement a prediction function where an operator or system can input key customer variables and get predictions dynamically."
    ])
    add_code([
        "def predict_customer_churn(tenure, monthly_charges, contract, internet_service, payment_method, model, scaler, feature_names):",
        "    \"\"\"",
        "    Accepts user inputs and predicts churn status and probability score.",
        "    \"\"\"",
        "    # Create input customer profile with defaults for other features",
        "    total_charges = tenure * monthly_charges",
        "    customer_dict = {",
        "        'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',",
        "        'tenure': tenure, 'PhoneService': 'Yes', 'MultipleLines': 'No',",
        "        'InternetService': internet_service, 'OnlineSecurity': 'No', 'OnlineBackup': 'No',",
        "        'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No', 'StreamingMovies': 'No',",
        "        'Contract': contract, 'PaperlessBilling': 'Yes', 'PaymentMethod': payment_method,",
        "        'MonthlyCharges': monthly_charges, 'TotalCharges': total_charges",
        "    }",
        "    ",
        "    # Handle 'No Internet' overrides",
        "    if internet_service == 'No':",
        "        for col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:",
        "            customer_dict[col] = 'No internet service'",
        "            ",
        "    df_raw = pd.DataFrame([customer_dict])",
        "    ",
        "    # Binary mappings",
        "    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']",
        "    for col in binary_cols:",
        "        df_raw[col] = df_raw[col].map({'Yes': 1, 'No': 0})",
        "    df_raw['gender'] = df_raw['gender'].map({'Female': 1, 'Male': 0})",
        "    df_raw = df_raw.rename(columns={'gender': 'gender_Female'})",
        "    ",
        "    # One-Hot Encoding",
        "    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', ",
        "                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', ",
        "                'Contract', 'PaymentMethod']",
        "    df_encoded = pd.get_dummies(df_raw, columns=cat_cols)",
        "    ",
        "    # Align columns to match training feature index",
        "    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)",
        "    ",
        "    # Scale numerical variables",
        "    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']",
        "    df_encoded[numeric_cols] = scaler.transform(df_encoded[numeric_cols])",
        "    ",
        "    # Make predictions",
        "    pred = model.predict(df_encoded)[0]",
        "    prob = model.predict_proba(df_encoded)[0][1] if hasattr(model, 'predict_proba') else float(pred)",
        "    ",
        "    result = \"Likely to Churn\" if pred == 1 else \"Not Likely to Churn\"",
        "    return result, prob"
    ])

    # --- CELL 23: Test prediction system ---
    add_code([
        "feature_list = X_train.columns.tolist()",
        "",
        "print(\"=== Testing Prediction Scenarios ===\")",
        "",
        "# Scenario A: High Risk Customer (Month-to-month, High monthly fee, Low tenure)",
        "res_a, prob_a = predict_customer_churn(",
        "    tenure=2, monthly_charges=95.0, contract='Month-to-month', ",
        "    internet_service='Fiber optic', payment_method='Electronic check',",
        "    model=xgb_model, scaler=scaler, feature_names=feature_list",
        ")",
        "print(f\"Scenario A (Short tenure, high fee): {res_a} (Churn Probability: {prob_a:.2%})\")",
        "",
        "# Scenario B: Low Risk Customer (Two-year contract, Low fee, Long tenure)",
        "res_b, prob_b = predict_customer_churn(",
        "    tenure=64, monthly_charges=25.0, contract='Two year', ",
        "    internet_service='DSL', payment_method='Credit card (automatic)',",
        "    model=xgb_model, scaler=scaler, feature_names=feature_list",
        ")",
        "print(f\"Scenario B (Long tenure, low fee): {res_b} (Churn Probability: {prob_b:.2%})\")"
    ])

    # --- CELL 24: Business Insights ---
    add_markdown([
        "## 10. Business Insights & Interview Highlights",
        "",
        "### Key Business Takeaways:",
        "1. **Contract Type Matters Most:** Customers on month-to-month contracts have the highest churn probability. Offering incentives to move month-to-month customers onto one- or two-year contracts is a prime business recommendation.",
        "2. **The High-Charge Pain Point:** Higher monthly charges increase the churn rate. Target high-value, high-churn risk customers with customized discount bundles or loyalty rewards.",
        "3. **Tenure as a Loyalty Indicator:** The longer a customer stays, the less likely they are to churn. Customer retention efforts should focus heavily on a user's first 6 months (onboarding period).",
        "4. **Internet Service Impact:** Fiber optic customers show a higher churn rate compared to DSL customers, possibly due to higher pricing or service reliability issues. Auditing fiber optic support experiences is recommended.",
        "",
        "### Technical Interview Preparation Points:",
        "- *How did you handle the string formats in TotalCharges?* I found 11 blank spaces, mapped them to a null value, converted the field to a numeric float, and filled them with 0 since their tenure was 0.",
        "- *Why did you scale data?* Standard scaling is essential for Logistic Regression so that larger scale numerical fields do not dominate gradients.",
        "- *Why did you use Stratified splits?* The dataset is imbalanced (26% Churn vs 74% Retained). Stratifying the split ensures the train/test splits reflect this exact distribution so testing is reliable."
    ])

    # Write notebook file
    filepath = "C:/Users/91811/OneDrive/Desktop/Customer-Churn-Prediction/churn_prediction.ipynb"
    with open(filepath, 'w') as f:
        json.dump(notebook, f, indent=1)
        
    print(f"Jupyter Notebook successfully created at: {filepath}")

if __name__ == "__main__":
    create_notebook()
