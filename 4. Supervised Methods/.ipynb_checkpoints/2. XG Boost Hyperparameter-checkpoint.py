import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, make_scorer
from itertools import product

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

# Class imbalance ratio (positive:negative) for potential use in tuning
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
# Define hyperparameter grid for manual search
# -------------------------------------------------------------------------
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.02],
    'max_depth': [6, 8],
    'min_child_weight': [1, 3],
    'gamma': [0, 1],
    'subsample': [0.8],
    'colsample_bytree': [0.7, 0.8],
    'reg_alpha': [0],
    'reg_lambda': [1.0],

    # DART-specific parameters
    'booster': ['dart'],
    'rate_drop': [0.1, 0.2],
    'skip_drop': [0.0],
    'normalize_type': ['forest'],
    'sample_type': ['uniform', 'weighted'],
    'one_drop': [True]
}

# Generate all parameter combinations
keys, values = zip(*param_grid.items())
param_combos = [dict(zip(keys, v)) for v in product(*values)]

# -------------------------------------------------------------------------
# Evaluate each parameter combination without cross-validation
# -------------------------------------------------------------------------
results = []
for combo in param_combos:
    model = XGBClassifier(
        objective='binary:logistic',
        eval_metric='aucpr',
        use_label_encoder=False,
        tree_method='hist',
        max_bin=256,
        predictor='auto',
        random_state=12,
        monotone_constraints=monotone_constraints,
        **combo
    )

    # Fit model on imputed training data
    model.fit(X_train_imputed, y_train)

    # Predict on imputed test data
    y_pred = model.predict(X_test_imputed)

    # Calculate precision and recall for the positive class
    precision_val = precision_score(y_test, y_pred, pos_label=1)
    recall_val = recall_score(y_test, y_pred, pos_label=1)

    # Store results with corresponding parameter set
    results.append({
        **combo,
        'precision': precision_val,
        'recall': recall_val
    })

# -------------------------------------------------------------------------
# Save all parameter combinations and their performance metrics
# -------------------------------------------------------------------------
pd.DataFrame(results).to_csv("manual_grid_no_cv_results.csv", index=False)