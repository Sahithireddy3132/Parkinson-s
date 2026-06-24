"""
Prediction script for Parkinson's Keystroke Model
"""

import joblib
import numpy as np
import json
import os

# File paths
MODEL_FILENAME = "parkinsons_keystroke_model.joblib"
SCALER_FILENAME = "parkinsons_keystroke_scaler.joblib"

print("=" * 60)
print("Parkinson's Keystroke Prediction System")
print("=" * 60)

# Check if model files exist
if not os.path.exists(MODEL_FILENAME):
    print(f"[ERROR] Model file not found: {MODEL_FILENAME}")
    print("Please run train_model.py first to train the model.")
    exit(1)

if not os.path.exists(SCALER_FILENAME):
    print(f"[ERROR] Scaler file not found: {SCALER_FILENAME}")
    print("Please run train_model.py first to train the model.")
    exit(1)

# Load model and scaler
print("\n[OK] Loading model and scaler...")
model = joblib.load(MODEL_FILENAME)
scaler = joblib.load(SCALER_FILENAME)
print("[OK] Model and scaler loaded successfully!\n")

# Try to load computed metrics if available
metrics_file = "computed_metrics.json"
if os.path.exists("computed_calculator.py"):
    # Check if computed_calculator.py is actually JSON
    try:
        with open("computed_calculator.py", "r") as f:
            content = f.read().strip()
            if content.startswith("{"):
                metrics = json.loads(content)
                print("[OK] Found metrics in computed_calculator.py")
                print("\nUsing metrics for prediction:")
                for k, v in metrics.items():
                    print(f"  {k}: {v:.3f}")
            else:
                raise ValueError("Not JSON")
    except:
        print("[INFO] computed_calculator.py is not JSON, skipping...")
        metrics = None
else:
    metrics = None

if not metrics and os.path.exists(metrics_file):
    with open(metrics_file, "r") as f:
        metrics = json.load(f)
    print(f"[OK] Loaded metrics from {metrics_file}")

# If we have metrics, make a prediction
if metrics:
    print("\n" + "=" * 60)
    print("Making Prediction...")
    print("=" * 60)
    
    # Arrange metrics in the same order used during training
    features = [
        metrics["mean_hold_time"],
        metrics["std_hold_time"],
        metrics["mean_flight_time"],
        metrics["std_flight_time"],
        metrics["typing_accuracy"],
        metrics["typing_speed_wpm"]
    ]
    
    # Convert to NumPy array (1 sample, 6 features)
    X = np.array([features])
    
    # Scale the data using the same scaler as training
    X_scaled = scaler.transform(X)
    
    # Make prediction
    prediction = model.predict(X_scaled)[0]
    
    # Get probabilities
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_scaled)[0]
    else:
        probabilities = None
    
    # Display result
    print("\nPrediction Result:")
    if prediction == 1:
        print("WARNING: Model indicates possible Parkinson's symptoms.")
    else:
        print("OK: Model indicates no Parkinson's detected.")
    
    if probabilities is not None:
        print(f"Confidence -> No Parkinson's: {probabilities[0]*100:.2f}%, Parkinson's: {probabilities[1]*100:.2f}%")
    print("=" * 60)
else:
    print("\n[INFO] No metrics file found. To make predictions:")
    print("  1. Use metrics_calculator.py to calculate metrics from keystroke data")
    print("  2. Or provide a computed_metrics.json file with the required metrics")
    print("\nRequired metrics:")
    print("  - mean_hold_time")
    print("  - std_hold_time")
    print("  - mean_flight_time")
    print("  - std_flight_time")
    print("  - typing_accuracy")
    print("  - typing_speed_wpm")

