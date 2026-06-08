import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Trains a Logistic Regression model.
    """
    print("Training Logistic Regression...")
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, random_state=42):
    """
    Trains a Random Forest Classifier.
    """
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, random_state=42):
    """
    Trains an XGBoost Classifier.
    """
    print("Training XGBoost Classifier...")
    # Using eval_metric='logloss' to avoid warnings in newer versions of XGBoost
    model = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=5, 
        random_state=random_state, 
        eval_metric='logloss',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)
    return model

def save_model(model, filepath):
    """
    Saves a trained model to disk using joblib.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model successfully saved to: {filepath}")

def load_model(filepath):
    """
    Loads a saved model from disk.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No model found at {filepath}")
    return joblib.load(filepath)
