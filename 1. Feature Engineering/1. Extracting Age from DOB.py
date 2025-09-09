import pandas as pd
from datetime import datetime

# Function to standardise two-digit year formats and handle placeholder dates
def fix_two_digit_year(date_str):
    if not isinstance(date_str, str):
        return date_str
    if date_str.strip() == '1/1/1800':
        return pd.NaT
    parts = date_str.split('/')
    if len(parts) == 3 and len(parts[2]) == 2:
        year = int(parts[2])
        year += 1900 if year > 25 else 2000
        return f"{parts[0]}/{parts[1]}/{year}"
    return date_str

# Load raw transaction data
raw_transaction_data = pd.read_csv("bank_transactions.csv")

# Apply date correction to CustomerDOB and ensure consistent datetime format
working_transaction_data['CustomerDOB'] = working_transaction_data['CustomerDOB'].apply(fix_two_digit_year)
working_transaction_data['CustomerDOB'] = pd.to_datetime(working_transaction_data['CustomerDOB'], errors='coerce', dayfirst=True)

# For customers with multiple DOB entries, retain the earliest valid date
earliest_dob = working_transaction_data.groupby('CustomerID')['CustomerDOB'].min()
working_transaction_data['CustomerDOB'] = working_transaction_data['CustomerID'].map(earliest_dob)

# Remove invalid DOB entries and ensure TransactionDate is in datetime format
working_transaction_data['CustomerDOB'] = pd.to_datetime(working_transaction_data['CustomerDOB'], dayfirst=True)
working_transaction_data = working_transaction_data.dropna(subset=['CustomerDOB'])
working_transaction_data['TransactionDate'] = pd.to_datetime(working_transaction_data['TransactionDate'], dayfirst=True)

# Derive customer age in whole years at the time of each transaction
working_transaction_data['Customer_age'] = (working_transaction_data['TransactionDate'] - working_transaction_data['CustomerDOB']).dt.days // 365

working_transaction_data.to_csv('Transaction_data_with_age1.csv', index = False)