import pandas as pd
import numpy as np

# Load transaction data (with customer age) and synthetic age–salary dataset
transaction_with_age = pd.read_csv('Transaction_data_with_age1.csv')
salary_age = pd.read_csv('age_salary_synthetic_data.csv')

# Extract unique customer–age pairs to avoid redundant salary assignments
unique_customers = transaction_with_age[['CustomerID', 'Customer_age']].drop_duplicates()

# Group synthetic salary data by exact age for targeted sampling
grouped_synth = salary_age.groupby('Age')

# Function to assign a synthetic salary based on the customer's age
# - If the exact age exists in the synthetic dataset, sample one salary at random
# - Otherwise, assign the median salary from the synthetic dataset
def assign_salary_from_synthetic_data(age):
    if age in grouped_synth.groups:
        return grouped_synth.get_group(age).sample(1).iloc[0]['Salary']
    else:
        return salary_age['Salary'].median

# Apply salary assignment to each unique customer
unique_customers['Synthetic Salary'] = unique_customers['Customer_age'].apply(assign_salary_from_synthetic_data)

# Merge synthetic salary back into the full transaction dataset
transaction_with_age_salary = transaction_with_age.merge(
    unique_customers[['CustomerID', 'Synthetic Salary']],
    on='CustomerID',
    how='left'
)

# Export the enriched transaction dataset with synthetic salary
transaction_with_age_salary.to_csv('transaction_with_age_salary.csv', index=False)