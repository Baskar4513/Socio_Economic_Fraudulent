import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from pyod.models.knn import KNN
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Dense
from xgboost import XGBRegressor
import os
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib_venn import venn3

# Load the final transaction dataset
df = pd.read_csv('Final_Transactions.csv')

# -------------------------------------------------------------------------
# Isolation Forest anomaly detection at multiple contamination thresholds
# -------------------------------------------------------------------------
anomaly_results = []
for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()
    x = group_data[['CustAccountBalance','CustGender','TransactionAmount (INR)',
                    'Synthetic Salary', 'Customer_age','Transaction_Hour',
                    'Transaction_Minute','Transaction_Second','Is_Weekend']].fillna(0)
    if x.empty:
        continue
    clf = IsolationForest(contamination=0.01, random_state=42)
    clf.fit(x)
    group_data['Anomaly_Score'] = clf.decision_function(x)
    group_data['Anomaly_Label'] = clf.predict(x)
    anomaly_results.append(group_data)
isolation_agegroup_transaction = pd.concat(anomaly_results)

# Repeat for contamination = 0.05
anomaly_results_5percent = []
for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()
    x = group_data[['CustAccountBalance','CustGender','TransactionAmount (INR)',
                    'Synthetic Salary', 'Customer_age','Transaction_Hour',
                    'Transaction_Minute','Transaction_Second','Is_Weekend']].fillna(0)
    if x.empty:
        continue
    clf = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    clf.fit(x)
    group_data['Anomaly_Score'] = clf.decision_function(x)
    group_data['Anomaly_Label'] = clf.predict(x)
    anomaly_results_5percent.append(group_data)
isolation_agegroup_transaction_5percent = pd.concat(anomaly_results_5percent)

# Repeat for contamination = 0.08
anomaly_results_8percent = []
for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()
    x = group_data[['CustAccountBalance','CustGender','TransactionAmount (INR)',
                    'Synthetic Salary', 'Customer_age','Transaction_Hour',
                    'Transaction_Minute','Transaction_Second','Is_Weekend']].fillna(0)
    if x.empty:
        continue
    clf = IsolationForest(contamination=0.08, random_state=42, n_jobs=-1)
    clf.fit(x)
    group_data['Anomaly_Score'] = clf.decision_function(x)
    group_data['Anomaly_Label'] = clf.predict(x)
    anomaly_results_8percent.append(group_data)
isolation_agegroup_transaction_8percent = pd.concat(anomaly_results_8percent)

# Extract anomaly sets for overlap analysis
iso_1 = isolation_agegroup_transaction[['TransactionID', 'Anomaly_Label']]
iso_5 = isolation_agegroup_transaction_5percent[['TransactionID', 'Anomaly_Label']]
iso_8 = isolation_agegroup_transaction_8percent[['TransactionID', 'Anomaly_Label']]
anoms_1 = set(iso_1.loc[iso_1['Anomaly_Label'] == -1, 'TransactionID'])
anoms_5 = set(iso_5.loc[iso_5['Anomaly_Label'] == -1, 'TransactionID'])
anoms_8 = set(iso_8.loc[iso_8['Anomaly_Label'] == -1, 'TransactionID'])
overlap_1_5 = anoms_1 & anoms_5
overlap_1_8 = anoms_1 & anoms_8

# -------------------------------------------------------------------------
# k-NN anomaly detection at multiple contamination thresholds
# -------------------------------------------------------------------------
def run_knn_by_group(df, contamination):
    knn_anomaly_results = []
    for group in df['Age_Group'].unique():
        group_data = df[df['Age_Group'] == group].copy()
        x = group_data[['CustAccountBalance','CustGender','TransactionAmount (INR)',
                        'Synthetic Salary', 'Customer_age','Transaction_Hour',
                        'Transaction_Minute','Transaction_Second','Is_Weekend']].fillna(0)
        if x.empty:
            continue
        knn = KNN(contamination=contamination)
        knn.fit(x)
        group_data['KNN_Score'] = knn.decision_scores_
        group_data['KNN_Label'] = knn.labels_
        knn_anomaly_results.append(group_data)
    return pd.concat(knn_anomaly_results)

knn_anomalies_df = run_knn_by_group(df, contamination=0.01)
knn_anomalies_5_df = run_knn_by_group(df, contamination=0.05)
knn_anomalies_8_df = run_knn_by_group(df, contamination=0.08)

knn_anoms_1 = set(knn_anomalies_df.loc[knn_anomalies_df['KNN_Label'] == 1, 'TransactionID'])
knn_anoms_5 = set(knn_anomalies_5_df.loc[knn_anomalies_5_df['KNN_Label'] == 1, 'TransactionID'])
knn_anoms_8 = set(knn_anomalies_8_df.loc[knn_anomalies_8_df['KNN_Label'] == 1, 'TransactionID'])

# -------------------------------------------------------------------------
# Autoencoder-based anomaly detection (99th percentile threshold)
# -------------------------------------------------------------------------
ae_anomaly_results = []
for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()
    x = group_data[['CustAccountBalance','CustGender','TransactionAmount (INR)',
                    'Synthetic Salary', 'Customer_age','Transaction_Hour',
                    'Transaction_Minute','Transaction_Second','Is_Weekend']].fillna(0)
    if x.empty:
        continue
    scaler = MinMaxScaler()
    X_Scaled = scaler.fit_transform(x)
    input_dim = X_Scaled.shape[1]
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(8, activation='relu')(input_layer)
    encoded = Dense(4, activation='relu')(encoded)
    encoded = Dense(2, activation='relu')(encoded)
    decoded = Dense(4, activation='relu')(encoded)
    decoded = Dense(8, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='sigmoid')(decoded)
    autoencoder = Model(inputs=input_layer, outputs=decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(X_Scaled, X_Scaled, epochs=50, batch_size=32, verbose=0)
    X_Pred = autoencoder.predict(X_Scaled)
    mse = ((X_Scaled - X_Pred) ** 2).mean(axis=1)
    group_data['AE_Score'] = mse
    threshold = np.percentile(mse, 99)
    group_data['AE_Label'] = (mse > threshold).astype(int)
    ae_anomaly_results.append(group_data)
ae_anomalies_df = pd.concat(ae_anomaly_results)

# -------------------------------------------------------------------------
# Ensemble voting across Isolation Forest, k-NN, and Autoencoder
# -------------------------------------------------------------------------
iso_df = isolation_agegroup_transaction[['TransactionID', 'Anomaly_Label']]
knn_df = knn_anomalies_df[['TransactionID', 'KNN_Label']]
ae_df = ae_anomalies_df[['TransactionID', 'AE_Label']]

transaction_anomalies = iso_df.merge(knn_df, on='TransactionID', how='inner') \
                              .merge(ae_df, on='TransactionID', how='inner')
transaction_anomalies['Isolation_Flag'] = (transaction_anomalies['Anomaly_Label'] == -1).astype(int)
transaction_anomalies['KNN_Flag'] = (transaction_anomalies['KNN_Label'] == 1).astype(int)
transaction_anomalies['AE_Flag'] = (transaction_anomalies['AE_Label'] == 1).astype(int)
transaction_anomalies['Anomaly_Votes'] = transaction_anomalies[['Isolation_Flag', 'KNN_Flag', 'AE_Flag']].sum(axis=1)
transaction_anomalies['Anomaly_Votes_1'] = (transaction_anomalies['Anomaly_Votes'] >= 2).astype(int)

# Save high-confidence anomalies (≥2 votes)
age_group_transaction_anomalies_high_rated = transaction_anomalies[transaction_anomalies['Anomaly_Votes'] >= 2]
age_group_transaction_anomalies_high_rated = age_group_transaction_anomalies_high_rated.sort_values(by='Anomaly_Votes', ascending=True)
age_group_transaction_anomalies_high_rated.to_csv('age_group_transaction_anomalies_high_rated.csv', index=False)

# -------------------------------------------------------------------------
# XGBoost regression residual analysis for transaction amount anomalies
# -------------------------------------------------------------------------
xg_boost_anomalies = []

for group in df['Age_Group'].unique():
    group_data = df[df['Age_Group'] == group].copy()
    if group_data.empty:
        continue

    # Features exclude transaction amount (target variable)
    x = group_data[['CustAccountBalance','CustGender', 'Synthetic Salary',
                    'Customer_age','Transaction_Hour','Transaction_Minute',
                    'Transaction_Second','Is_Weekend']].fillna(0)
    y = group_data['TransactionAmount (INR)'].fillna(0)

    # Train regression model to predict transaction amount
    model = XGBRegressor(random_state=42, n_jobs=-1)
    model.fit(x, y)

    # Calculate absolute residuals
    y_pred = model.predict(x)
    residuals = np.abs(y - y_pred)

    # Flag anomalies above the 99th percentile residual
    threshold = np.percentile(residuals, 99)
    group_data['Txn_Residuals'] = residuals
    group_data['Txn_Anomaly_Label'] = (residuals > threshold).astype(int)

    xg_boost_anomalies.append(group_data)

# Combine all XGBoost results
xg_boost_df = pd.concat(xg_boost_anomalies)

# -------------------------------------------------------------------------
# Merge XGBoost anomalies with ensemble anomalies for combined voting
# -------------------------------------------------------------------------
xg_df = xg_boost_df[['TransactionID', 'Txn_Anomaly_Label']]

overall_txn_anomalies = xg_df.merge(transaction_anomalies, on='TransactionID', how='inner')
overall_txn_anomalies['Overall_Votes'] = overall_txn_anomalies[['Anomaly_Votes_1', 'Txn_Anomaly_Label']].sum(axis=1)

# Filter for high-confidence anomalies (more than one vote)
overall_txn_anomalies_highvotes = overall_txn_anomalies[overall_txn_anomalies['Overall_Votes'] > 1]

# -------------------------------------------------------------------------
# Save outputs for further analysis
# -------------------------------------------------------------------------
overall_txn_anomalies.to_csv('Overall_Txn_Anomalies_with_votes.csv', index=False)
overall_txn_anomalies_highvotes.to_csv('overall_txn_anomalies_highvotes.csv', index=False)
overall_txn_anomalies.to_csv('transaction_with_salary_age_age_group.csv', index=False)