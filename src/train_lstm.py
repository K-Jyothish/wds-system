# train_lstm.py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from preprocess import load_and_preprocess  # ✅ updated import
import joblib
import os

# 1) Load preprocessed data
X_train, X_test, y_train, y_test, scaler = load_and_preprocess("data/combined_3_4.csv", window_size=60)

# 2) Build LSTM model
model = models.Sequential([
    layers.Input(shape=(X_train.shape[1], X_train.shape[2])),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.3),
    layers.LSTM(32),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['Precision','Recall'])

print(model.summary())

# 3) Train with class weights (attacks matter more)
class_weight = {0: 1, 1: 10}  # give attacks ~10x more importance

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    class_weight=class_weight,
    verbose=1
)

# 4) Evaluate
y_prob = model.predict(X_test).ravel()
y_pred = (y_prob > 0.5).astype(int)

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

# 5) Save trained model and scaler into models/
os.makedirs("models", exist_ok=True)
model.save("models/lstm_ids_model.h5")
print("✅ Model saved as models/lstm_ids_model.h5")

joblib.dump(scaler, "models/scaler.pkl")
print("✅ Scaler saved as models/scaler.pkl")


# === Plot training vs validation loss and metrics ===
import matplotlib.pyplot as plt
from datetime import datetime
import os

# Create folder for saving plots
os.makedirs("plots", exist_ok=True)

# Create timestamp for filenames
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# === Plot 1: Loss Curve ===
plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('LSTM Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Save the plot
loss_path = f"plots/loss_curve_{timestamp}.png"
plt.savefig(loss_path, dpi=300, bbox_inches='tight')
print(f"✅ Saved training/validation loss curve at: {loss_path}")

# === Plot 2: Precision & Recall ===
plt.figure(figsize=(10,5))
plt.plot(history.history['Precision'], label='Training Precision')
plt.plot(history.history['Recall'], label='Training Recall')
plt.plot(history.history['val_Precision'], label='Validation Precision')
plt.plot(history.history['val_Recall'], label='Validation Recall')
plt.title('Precision and Recall Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.grid(True)

# Save the plot
pr_path = f"plots/precision_recall_{timestamp}.png"
plt.savefig(pr_path, dpi=300, bbox_inches='tight')
print(f"✅ Saved precision/recall curve at: {pr_path}")

plt.show()
