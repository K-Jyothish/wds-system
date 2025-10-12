# train_baseline.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from preprocess import load_and_preprocess  # ✅ updated import
import joblib
import os

# 1) Load preprocessed windows
X_train, X_test, y_train, y_test, scaler = load_and_preprocess("data/combined_3_4.csv", window_size=60)

# 2) Flatten windows for classical ML
n_samples, W, n_features = X_train.shape
X_train_flat = X_train.reshape((n_samples, W * n_features))
X_test_flat = X_test.reshape((X_test.shape[0], W * n_features))

# 3) Train a Random Forest with class balancing
clf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train_flat, y_train)

# 4) Predict & evaluate
y_pred = clf.predict(X_test_flat)
y_prob = clf.predict_proba(X_test_flat)[:, 1]

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

# 5) Save model + scaler in models/
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/rf_baseline.pkl")
print("✅ RandomForest model saved as models/rf_baseline.pkl")

joblib.dump(scaler, "models/scaler.pkl")  # same scaler as used in LSTM
print("✅ Scaler saved as models/scaler.pkl")
