# Customer Churn Prediction using Machine Learning

A complete end-to-end Machine Learning project to identify customers who are likely to churn (leave a telecom service provider). This repository provides modular Python scripts, exploratory data visualizations, trained model serialized files, and a beginner-friendly Jupyter notebook complete with comments designed to help college students explain the workflow in internship interviews.

---

## 📂 Project Structure

```text
Customer-Churn-Prediction/
├── data/
│   └── Telco-Customer-Churn.csv         # Raw customer churn dataset
├── notebooks/                           # Empty/placeholder directory for experimental work
├── src/
│   ├── download_data.py                 # Downloads the dataset from public IBM source
│   ├── preprocessing.py                 # Cleans and preprocesses data
│   ├── eda.py                           # Generates EDA visualization charts
│   ├── models.py                        # Handles model training and serialization
│   ├── evaluate.py                      # Computes metrics and feature importances
│   └── predict_interface.py             # User prediction interface function
├── models/
│   ├── logistic_regression.pkl          # Saved Logistic Regression model
│   ├── random_forest.pkl                # Saved Random Forest Classifier
│   ├── xgb_classifier.pkl               # Saved XGBoost Classifier
│   ├── scaler.pkl                       # Trained StandardScaler for numeric scaling
│   └── feature_names.pkl                # Serialized list of feature column names
├── outputs/
│   ├── churn_distribution.png           # Visual breakdown of churn target variable
│   ├── contract_vs_churn.png            # Visual breakdown of contract type vs churn
│   ├── internet_service_vs_churn.png    # Visual breakdown of internet service vs churn
│   ├── payment_method_vs_churn.png      # Visual breakdown of payment method vs churn
│   ├── monthly_charges_vs_churn.png     # KDE density plot of monthly charges by churn
│   ├── tenure_vs_churn.png              # KDE density plot of tenure by churn
│   ├── demographics_vs_churn.png        # demographic variables grid vs churn
│   ├── correlation_matrix.png           # Correlation matrix heatmap
│   ├── confusion_matrix_comparison.png  # Confusion matrices side-by-side
│   ├── xgboost_feature_importance.png   # Top features driving churn
│   └── model_comparison.md              # Markdown file containing metrics table
├── requirements.txt                     # List of Python dependencies
├── README.md                            # Comprehensive project guide and resume points
└── churn_prediction.ipynb               # Highly documented Jupyter Notebook explaining every step
```

---

## 📊 Dataset Description

The project uses the **Telco Customer Churn dataset** (originating from IBM and Kaggle). It contains 7,043 rows and 21 columns. The features include:
* **CustomerID:** Unique identifier (dropped during cleaning)
* **Gender, SeniorCitizen, Partner, Dependents:** Demographic details
* **Tenure:** Number of months the customer has stayed with the company
* **PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies:** Services signed up for
* **Contract:** Contract term (Month-to-month, One year, Two year)
* **PaperlessBilling:** Billing style (Yes/No)
* **MonthlyCharges, TotalCharges:** Financial charges
* **PaymentMethod:** Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)
* **Churn (Target):** Yes (customer left within the last month) or No (customer stayed)

---

## 🔍 Exploratory Data Analysis (EDA) Findings

The generated plots in the `outputs/` folder reveal several key insights about customer churn:
1. **Contract Type:** Month-to-month contract holders are by far the most volatile segment, exhibiting a **~42.7%** churn rate. One-year and two-year contract customers are highly stable, exhibiting churn rates of **~11.3%** and **~2.8%** respectively.
2. **Monthly Charges:** Customers who churn tend to have higher monthly charges. The KDE density peak for churned customers lies between **$70 and $100 per month**.
3. **Tenure:** Churn is heavily concentrated in the first few months. The density of churned customers drops off dramatically after the first **6-12 months**, meaning long-term customers are extremely loyal.
4. **Internet Service:** Fiber optic customers show a significantly higher churn rate (**~41.9%**) compared to DSL customers (**~19.0%**), pointing to pricing packages or potential service issues with fiber optic.
5. **Payment Method:** Customers using **Electronic check** churn much more frequently (**~45.3%**) compared to those using automatic payment methods (Credit card / Bank transfer) which have churn rates under **16%**.

---

## 📈 Model Performance Comparison

After splitting the dataset into an **80/20 train/test split** (using stratified sampling to retain class balances), the models achieved the following results:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8070** | **0.6604** | **0.5615** | **0.6069** | **0.8422** |
| **XGBoost Classifier** | 0.7956 | 0.6378 | 0.5321 | 0.5802 | 0.8412 |
| **Random Forest** | 0.7878 | 0.6271 | 0.4947 | 0.5531 | 0.8271 |

> [!NOTE]
> **Logistic Regression** and **XGBoost** perform very similarly in terms of ROC-AUC. Logistic Regression achieved slightly better general precision and recall on the test set under default settings. In real-world projects, hyperparameter tuning could further boost XGBoost and Random Forest.

---

## 🛠️ Feature Importance

Based on feature coefficients and importances:
* **Contract_Month-to-month:** Having a month-to-month contract is the single strongest positive predictor of churn.
* **Tenure:** Long tenure is the strongest negative predictor of churn (meaning high tenure prevents churn).
* **Monthly Charges:** Higher charges strongly drive customers to leave.
* **InternetService_Fiber optic:** Fiber optic subscriptions are strongly associated with higher churn rates.

---

## 🔮 Prediction System

We implemented a function in `src/predict_interface.py` that accepts the top 5 churn-driving customer attributes and outputs the prediction:

```python
from predict_interface import predict_churn
# Inputs: tenure, monthly_charges, contract, internet_service, payment_method

result, probability = predict_churn(
    tenure=2,
    monthly_charges=85.5,
    contract='Month-to-month',
    internet_service='Fiber optic',
    payment_method='Electronic check',
    model=xgb_model,
    scaler=scaler,
    feature_names=feature_names
)
print(f"Prediction: {result} (Probability: {probability:.2%})")
# Output: Likely to Churn (Probability: 71.07%)
```

---

## 💼 Business Insights & Recommendations

1. **Move Month-to-Month Customers to Contracts:** Offer small promotional discounts (e.g., $5 off per month) to incentivize month-to-month customers to sign 1-year or 2-year contracts.
2. **Promote Automatic Payments:** Electronic check users have massive churn rates. Offer a one-time $10 credit to set up Credit Card or Bank Transfer autopay.
3. **Fiber Optic Quality Check:** Conduct audits on Fiber Optic connections to determine if churn is driven by service issues or simply higher relative pricing.
4. **First 6 Months Retention Campaign:** Focus customer satisfaction calls, email check-ins, and onboarding support on customers in their first 6 months.

---

## 📝 Resume Bullet Points (ATS-Friendly)

* **Developed a machine learning model to predict customer churn** using demographic and service usage data, achieving an **84.2% ROC-AUC** score on the Telco Customer Churn dataset.
* **Performed data cleaning, exploratory data analysis (EDA), and feature engineering** (One-Hot Encoding, Label Encoding, StandardScaler) on 7,043 records using **Pandas** and **NumPy**, handling corrupted datatypes and missing values programmatically.
* **Trained and compared classification models** including **Logistic Regression**, **Random Forest**, and **XGBoost** using **Scikit-learn**, evaluating performance metrics like F1 Score, Accuracy, Precision, Recall, and confusion matrices.
* **Engineered a dynamic real-time inference system** in Python to output churn probability scores, providing critical data-driven recommendations for targeted customer retention campaigns.

---

## 🚀 How to Run the Project

1. **Install Dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib tabulate
   ```
2. **Run the Complete Pipeline:**
   ```bash
   python src/main.py
   ```
   This script will check for the dataset (downloading it if missing), run data cleaning, generate all visualization plots inside `outputs/`, train all three models, output the performance comparison table, and serialize files to the `models/` directory.
3. **Interact with the Jupyter Notebook:**
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```
   Open `churn_prediction.ipynb` in Jupyter to view the interactive, step-by-step walkthrough of the project, including detailed explanations of the code, data cleaning logic, visual plots, and metrics.
