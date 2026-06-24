"""
Training script for Parkinson's Keystroke Model
"""

import pandas as pd
import numpy as np
import os
import joblib

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# === File Paths ===
MODEL_FILENAME  = "parkinsons_keystroke_model.joblib"
SCALER_FILENAME = "parkinsons_keystroke_scaler.joblib"
DATA_FILE       = "final.csv"

# === Feature Columns MUST match dataset ===
FEATURE_COLUMNS = [
    "mean_hold_time",
    "std_hold_time",
    "mean_flight_time",
    "std_flight_time",
    "typing_speed_wpm",
    "typing_accuracy"
]

TARGET_COLUMN = "label_parkinsons"

print("\n[OK] Setup complete - Constants and feature list defined!")

# === Load dataset & verify ===
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"[ERROR] Data file '{DATA_FILE}' not found! Upload it first.")

df = pd.read_csv(DATA_FILE)

# Strip accidental whitespace in column names
df.columns = df.columns.str.strip()

print(f"\n[OK] Loaded dataset: {DATA_FILE}")
print(f"  Rows: {df.shape[0]}")
print(f"  Columns: {df.shape[1]}")

# Verify required columns
missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
if missing:
    raise ValueError(f"[ERROR] Missing required columns: {missing}")

print("\n[OK] All required feature columns found:")
for c in FEATURE_COLUMNS:
    print(" -", c)
print("\n[OK] Target column:", TARGET_COLUMN)

# === Train Model ===
print("\n===== BLOCK-2: Training Model =====\n")

# Extract X and y
X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Logistic Regression
model = LogisticRegression(
    random_state=42,
    max_iter=2000,        # ensure convergence
    class_weight="balanced"   # IMPORTANT → prevents bias
)

model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Eval
acc = accuracy_score(y_test, y_pred)
print(f"[OK] Model trained successfully.")
print(f"Test Accuracy: {acc * 100:.2f}%\n")

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred), "\n")

# Detailed classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save model + scaler
joblib.dump(model, MODEL_FILENAME)
joblib.dump(scaler, SCALER_FILENAME)

print(f"[OK] Model saved -> {MODEL_FILENAME}")
print(f"[OK] Scaler saved -> {SCALER_FILENAME}")
print("\n===== TRAINING COMPLETE =====\n")

