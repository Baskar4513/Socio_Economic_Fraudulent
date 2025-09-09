import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.metrics import AUC, Precision, Recall
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.utils import class_weight

# -------------------------------------------------------------------------
# Define features and target variable
# -------------------------------------------------------------------------
features = [
    'CustGender', 'CustAccountBalance', 'TransactionAmount (INR)',
    'Customer_age', 'Synthetic Salary', 'Transaction_Hour',
    'Transaction_Min', 'Transaction_Sec', 'Transaction_Day', 'IsWeekend',
    'Age_Group_24', 'Age_Group_24_34', 'Age_Group_35_44',
    'Age_Group_45_54', 'Age_Group_55'
]
X = df[features]
y = df['Anomaly_Lables']

# -------------------------------------------------------------------------
# Data preprocessing: handle missing values and scale selected features
# -------------------------------------------------------------------------
X = X.fillna(0)
scaler = StandardScaler()
X[['CustAccountBalance', 'TransactionAmount (INR)', 'Synthetic Salary']] = \
    scaler.fit_transform(X[['CustAccountBalance', 'TransactionAmount (INR)', 'Synthetic Salary']])

# -------------------------------------------------------------------------
# Train–validation split with stratification to preserve class distribution
# -------------------------------------------------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Replace infinite values and re‑fill missing values
X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)

# -------------------------------------------------------------------------
# Compute class weights to address class imbalance
# -------------------------------------------------------------------------
class_weights_array = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights_array))

# -------------------------------------------------------------------------
# Define ANN architecture
# -------------------------------------------------------------------------
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

# -------------------------------------------------------------------------
# Compile model with binary classification settings
# -------------------------------------------------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.001751567),
    loss='binary_crossentropy',
    metrics=['accuracy', AUC(), Precision(), Recall()]
)

# -------------------------------------------------------------------------
# Train model with class weights to balance learning
# -------------------------------------------------------------------------
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_data=(X_val, y_val),
    class_weight=class_weights
)

# -------------------------------------------------------------------------
# Evaluate model performance on validation set
# -------------------------------------------------------------------------
results = model.evaluate(X_val, y_val)
metrics_dict = {
    "Loss": results[0],
    "Accuracy": results[1],
    "AUC": results[2],
    "Precision": results[3],
    "Recall": results[4]
}

# -------------------------------------------------------------------------
# Generate predictions and save to CSV
# -------------------------------------------------------------------------
y_pred_prob = model.predict(X_val)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
pd.DataFrame(y_pred, columns=["Prediction"]).to_csv("ann_predict1.csv", index=False)

# -------------------------------------------------------------------------
# Create confusion matrix DataFrame for analysis
# -------------------------------------------------------------------------
cm = confusion_matrix(y_val, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=['Actual: 0 (Normal)', 'Actual: 1 (Fraud)'],
    columns=['Predicted: 0 (Normal)', 'Predicted: 1 (Fraud)']
)