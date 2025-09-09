import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import AUC, Precision, Recall
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from keras_tuner.tuners import RandomSearch

# -------------------------------------------------------------------------
# PREPROCESS DATA
# -------------------------------------------------------------------------
df = pd.read_csv('Transaction_age_agegroup_salary_lables.csv')

# Encode gender as binary
df['CustGender'] = df['CustGender'].map({'M': 1, 'F': 0})

# Process transaction time into structured datetime components
df['TransactionTime'] = df['TransactionTime'].astype(str).str.zfill(6)
df['TransactionDateTime'] = pd.to_datetime(
    df['TransactionDate'] + ' ' +
    df['TransactionTime'].str[:2] + ':' +
    df['TransactionTime'].str[2:4] + ':' +
    df['TransactionTime'].str[4:6]
)
df['Transaction_Hour'] = df['TransactionDateTime'].dt.hour
df['Transaction_Min'] = df['TransactionDateTime'].dt.minute
df['Transaction_Sec'] = df['TransactionDateTime'].dt.second
df['Transaction_Day'] = df['TransactionDateTime'].dt.dayofweek
df['IsWeekend'] = (df['Transaction_Day'] >= 5).astype(int)

# One-hot encode age group and clean column names
df = pd.get_dummies(df, columns=['Age_Group'], drop_first=False, dtype=int)
df.columns = df.columns.str.replace(r"[<>+]", "", regex=True).str.replace("-", "_", regex=True)

# Select features and target
features = [
    'CustGender', 'CustAccountBalance', 'TransactionAmount (INR)',
    'Transaction_Hour', 'Transaction_Min', 'Transaction_Sec',
    'Transaction_Day', 'IsWeekend'
]
X = df[features].copy()
y = df['Anomaly_Lables']

# Fill missing values
X = X.fillna(0)

# Scale selected numeric features
scaler = StandardScaler()
X[['CustAccountBalance', 'TransactionAmount (INR)']] = scaler.fit_transform(
    X[['CustAccountBalance', 'TransactionAmount (INR)']]
)

# Train–validation split with stratification
X_train, X_val, y_train, y_val = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# Compute class weights to address imbalance
classes = np.unique(y_train)
class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, class_weights))

# -------------------------------------------------------------------------
# MODEL BUILDER FUNCTION FOR KERAS TUNER
# -------------------------------------------------------------------------
def build_model(hp):
    """
    Build a feed-forward ANN model with hyperparameters for:
    - Units per layer
    - Dropout rates
    - Learning rate
    """
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))
    model.add(Dense(
        units=hp.Int('units1', min_value=64, max_value=256, step=64),
        activation='relu'
    ))
    model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))
    model.add(Dense(
        units=hp.Int('units2', min_value=32, max_value=128, step=32),
        activation='relu'
    ))
    model.add(Dropout(hp.Float('dropout2', 0.1, 0.5, step=0.1)))
    model.add(Dense(
        units=hp.Int('units3', min_value=16, max_value=64, step=16),
        activation='relu'
    ))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(
        optimizer=Adam(learning_rate=hp.Float('lr', 1e-4, 1e-2, sampling='log')),
        loss='binary_crossentropy',
        metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
    )
    return model

# -------------------------------------------------------------------------
# INITIALISE RANDOM SEARCH TUNER
# -------------------------------------------------------------------------
tuner = RandomSearch(
    build_model,
    objective='val_recall',
    max_trials=100,
    executions_per_trial=1,
    directory='tuner_results',
    project_name='ann_hyperparam_tuning_v8'
)

# -------------------------------------------------------------------------
# RUN HYPERPARAMETER SEARCH
# -------------------------------------------------------------------------
tuner.search(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=64,
    class_weight=class_weight_dict,
    verbose=1
)

# -------------------------------------------------------------------------
# EVALUATE ALL TRIALS AND SAVE METRICS
# -------------------------------------------------------------------------
all_metrics = []

for trial_id, trial in tuner.oracle.trials.items():
    # Rebuild model with the same hyperparameters
    hp = trial.hyperparameters
    model = build_model(hp)

    # Retrain model
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=64,
        class_weight=class_weight_dict,
        verbose=0
    )

    # Predictions and evaluation
    y_pred_prob = model.predict(X_val, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    cm = confusion_matrix(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    # Save predictions
    pd.DataFrame({
        "y_true": y_val,
        "y_pred": y_pred,
        "y_pred_prob": y_pred_prob.flatten()
    }).to_csv(f"predictions_{trial_id}.csv", index=False)

    # Save confusion matrix
    pd.DataFrame(cm, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"]) \
        .to_csv(f"confusion_matrix_{trial_id}.csv")

    # Save metrics summary
    with open(f"metrics_summary_{trial_id}.txt", "w") as f:
        f.write(f"Trial {trial_id}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write("Confusion Matrix:\n")
        f.write(pd.DataFrame(cm, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"]).to_string())

    # Append to global results
    all_metrics.append({
        "trial_id": trial_id,
        "f1_score": f1,
        "confusion_matrix": cm.tolist()
    })

# Save consolidated metrics for all trials
pd.DataFrame(all_metrics).to_csv("all_trials_metrics.csv", index=False)

# -------------------------------------------------------------------------
# SAVE BEST HYPERPARAMETERS
# -------------------------------------------------------------------------
best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
pd.DataFrame([best_hp.values]).to_csv("best_hyperparameters.csv", index=False)