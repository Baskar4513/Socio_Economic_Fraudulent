import pandas as pd
import numpy as np

df = pd.read_csv('Transaction_age_agegroup_salary_lables.csv')

df['CustGender'] = df['CustGender'].map({'M':1, 'F':0})
df['TransactionTime'] = df['TransactionTime'].astype(str).str.zfill(6)
df['TransactionDateTime'] = pd.to_datetime(
                            df['TransactionDate'] + ' '
                            + df['TransactionTime'].str[:2] + ':'
                            + df['TransactionTime'].str[2:4] + ':'
                            + df['TransactionTime'].str[4:6]
)
df['Transaction_Hour'] = df['TransactionDateTime'].dt.hour
df['Transaction_Min'] = df['TransactionDateTime'].dt.minute
df['Transaction_Sec'] = df['TransactionDateTime'].dt.second
df['Transaction_Day'] =  df['TransactionDateTime'].dt.dayofweek
df['IsWeekend'] =  df['Transaction_Day'].apply(lambda x: 1 if x >= 5 else 0)

df['IsNightTransaction'] = df['Transaction_Hour'].apply(lambda x: 1 if (x > 22 or x < 6) else 0)
df['IsEveningTransaction'] = df['Transaction_Hour'].apply(lambda x:1 if (x > 15 or x<22) else 0)

df['Transaction_Amount_Balance_Ratio'] = df['TransactionAmount (INR)']/ (df['CustAccountBalance']+1)
df['Txn_Amount_Salary_Ratio'] = df['TransactionAmount (INR)']/ (df['Synthetic Salary'] + 1)

df = pd.get_dummies(df, columns = ['Age_Group'], drop_first = False, dtype = int)

df.columns = df.columns.str.replace(r"[<>+]","", regex = True)
df.columns = df.columns.str.replace("-","_", regex = False)

df.to_csv('Final_Transactions.csv', index = False)

