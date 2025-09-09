import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer

# -------------------------------------------------------------------------
# Load labelled transaction dataset
# -------------------------------------------------------------------------
df = pd.read_csv('Transaction_age_agegroup_salary_lables.csv')

# -------------------------------------------------------------------------
# Define feature set and target variable
# -------------------------------------------------------------------------
features = [
    'CustGender', 'CustAccountBalance', 'TransactionAmount (INR)',
    'Customer_age', 'Synthetic Salary', 'Transaction_Hour',
    'Transaction_Min', 'Transaction_Sec', 'Transaction_Day', 'IsWeekend'
]
X = df[features]
y = df['Anomaly_Lables']

# -------------------------------------------------------------------------
# Train–test split with stratification to preserve class distribution
# -------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Class imbalance handling: ratio of positive to negative samples
scale_pos_weight = (y_train == 1).sum() / (y_train == 0).sum()

# -------------------------------------------------------------------------
# Handle missing values using median imputation
# -------------------------------------------------------------------------
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# -------------------------------------------------------------------------
# Define monotonic constraints for selected features
# -------------------------------------------------------------------------
monotone_constraints = (-1, 0, 0, 0, 1, 0, 0, 0, 1, 0)

# -------------------------------------------------------------------------
# Initialise XGBoost classifier with tuned hyperparameters
# -------------------------------------------------------------------------
model = XGBClassifier(
    objective='binary:logistic',
    eval_metric='aucpr',
    use_label_encoder=False,
    random_state=12,

    n_estimators=300,
    learning_rate=0.02,
    max_depth=8,
    min_child_weight=3,
    gamma=1,
    monotone_constraints=monotone_constraints,

    subsample=0.8,
    colsample_bytree=0.8,

    reg_alpha=0.5,
    reg_lambda=1.0
)

# -------------------------------------------------------------------------
# Train model and evaluate performance
# -------------------------------------------------------------------------
model.fit(X_train_imputed, y_train)
y_pred = model.predict(X_test_imputed)

print(classification_report(y_test, y_pred))