import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import ParameterGrid

# Load transaction dataset with salary, age, and age group
df = pd.read_csv('transaction_with_salary_age_age_group.csv')

# -------------------------------------------------------------------------
# Function to run grid search for a given age group
# -------------------------------------------------------------------------
def run_grid_search(x, param_grid, fixed_args, age_group):
    """
    Executes a manual grid search over the specified parameter grid for Isolation Forest.
    Stores parameter combinations and corresponding predictions for later analysis.
    """
    grid_results = []
    pred_dict = {}

    for i, params in enumerate(ParameterGrid(param_grid)):
        # Merge fixed arguments with current parameter set
        if_args = {**fixed_args, **params}

        # Fit Isolation Forest and generate predictions
        model = IsolationForest(**if_args)
        preds = model.fit_predict(x)

        # Record parameter combination and metadata
        result = params.copy()
        result["grid_i"] = i
        result['Age_group'] = age_group
        # Optional metrics can be added here (e.g., silhouette score, anomaly count)

        grid_results.append(result)
        pred_dict[i] = preds

    return pd.DataFrame(grid_results), pred_dict

# -------------------------------------------------------------------------
# Define parameter grid and fixed arguments
# -------------------------------------------------------------------------
param_grid = {
    "n_estimators": [100, 300, 500],
    "max_samples": [0.5, 0.75, 1.0, "auto"],
    "max_features": [0.5, 0.75, 1.0],
    "bootstrap": [False, True]
}

fixed_args = {
    "contamination": 0.01,
    "random_state": 42,
    "n_jobs": -1
}

# -------------------------------------------------------------------------
# Run grid search for each age group and collect results
# -------------------------------------------------------------------------
results_df = []
all_pred = []

for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()

    # Select model features and handle missing values
    x = group_data[['CustAccountBalance', 'CustGender', 'TransactionAmount (INR)',
                    'Synthetic Salary', 'Customer_age', 'Transaction_Hour',
                    'Transaction_Minute', 'Transaction_Second', 'Is_Weekend']].fillna(0)

    if x.empty:
        continue

    # Execute grid search for the current age group
    results, pred_dict = run_grid_search(x, param_grid, fixed_args, group)
    results_df.append(results)

    # Append predictions for each parameter combination
    pred_df = pd.DataFrame(pred_dict, index=group_data.index).add_prefix('pred_')
    group_with_pred = pd.concat([group_data, pred_df], axis=1)
    all_pred.append(group_with_pred)

# -------------------------------------------------------------------------
# Save parameter combinations and all predictions
# -------------------------------------------------------------------------
final_results = pd.concat(results_df, ignore_index=True)
final_results.to_csv('param combination.csv', index=False)

final_all_pred = pd.concat(all_pred, ignore_index=True)
final_all_pred.to_csv('All_72_pred.csv', index=False)