"""
Flask Backend API for Parkinson's Disease Prediction
"""
from datetime import datetime
from flask import Flask, request, jsonify, session
from flask_cors import CORS
import joblib
import numpy as np
import json
import os
import hashlib
import threading
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError
from bson import ObjectId
from bson.errors import InvalidId
from metrics_calculator import calculate_typing_metrics
from calibration_layer import get_final_prediction

def calculate_risk_category(probability_parkinsons):
    """
    Calculate risk category based on probability percentage
    0-15% → Low
    15-35% → Early
    35-60% → Moderate
    >60% → High
    """
    prob = probability_parkinsons  # Already in percentage (0-100)
    if prob < 15:
        return "Low"
    elif prob < 35:
        return "Early"
    elif prob < 60:
        return "Moderate"
    else:
        return "High"

def get_recommended_action(risk_category):
    """
    Return the recommended clinical action summary based on risk category.
    """
    actions = {
        "Low":      "Preventive lifestyle",
        "Early":    "Structured exercise + neurological evaluation",
        "Moderate": "Clinical monitoring + physiotherapy",
        "High":     "Neurologist + medication review + rehab"
    }
    return actions.get(risk_category, "Consult a neurologist")


RECOMMENDATION_STEPS = {
    "Low": [
        "Maintain an active lifestyle with at least 30 minutes of daily exercise.",
        "Schedule an annual neurological check-up as a preventive measure.",
        "Adopt a brain-healthy diet rich in antioxidants (e.g. leafy greens, berries, omega-3).",
        "Practice mindfulness or meditation to support cognitive health."
    ],
    "Early": [
        "Begin structured aerobic exercise at least 3 times per week (walking, swimming, cycling).",
        "Schedule a neurological evaluation with a specialist within the next 4 weeks.",
        "Start tracking motor symptoms in a daily diary (tremor, stiffness, handwriting).",
        "Consider an occupational therapy assessment to address early functional changes."
    ],
    "Moderate": [
        "Enrol in a formal physiotherapy programme focused on balance and gait training.",
        "Attend clinical monitoring appointments at least once a month.",
        "Maintain a detailed symptom diary and share it with your neurologist at each visit.",
        "Connect with a Parkinson's patient support group for emotional and practical support."
    ],
    "High": [
        "Consult a neurologist urgently — do not delay specialist evaluation.",
        "Request a full medication review; current prescriptions may need adjustment.",
        "Enrol in a structured rehabilitation programme (physical, speech, and occupational therapy).",
        "Arrange caregiver coordination and communicate care needs with close family."
    ]
}


def get_personalized_recommendations(risk_category, context=None):
    """
    Build a structured recommendation object with base steps and context-aware alerts.

    context dict keys (all optional):
      stress_level    : int 1–5
      anger_level     : int 1–5
      fatigue         : int 1–5
      medication_taken: str "Yes" | "No"
    """
    if context is None:
        context = {}

    action_summary = get_recommended_action(risk_category)
    steps = RECOMMENDATION_STEPS.get(risk_category, RECOMMENDATION_STEPS["Low"])

    alerts = []

    # --- Context rule: High anger AND high stress → combined danger alert (check this first)
    stress  = context.get('stress_level')  or 0
    anger   = context.get('anger_level')   or 0
    fatigue = context.get('fatigue')       or 0
    medication = context.get('medication_taken') or ''

    if stress > 3 and anger > 3:
        alerts.append({
            'type': 'danger',
            'icon': '⚠️',
            'title': 'Stress & Anger Intervention Required',
            'message': (
                f'High stress (level {stress}) combined with high anger (level {anger}) detected. '
                'Strongly recommend a stress management intervention such as cognitive behavioural '
                'therapy (CBT), guided relaxation, or counselling before the next assessment.'
            )
        })
    elif stress > 3:
        alerts.append({
            'type': 'warning',
            'icon': '⚡',
            'title': 'Elevated Stress Detected',
            'message': (
                f'Your stress level ({stress}/5) is above the threshold. '
                'Short-term risk sensitivity is increased — results may reflect stress-related '
                'motor changes rather than disease progression. Consider breathing exercises, '
                'yoga, or a short break before re-testing.'
            )
        })

    # --- Context rule: Medication not taken → danger adherence warning
    if medication.strip().lower() == 'no':
        alerts.append({
            'type': 'danger',
            'icon': '💊',
            'title': 'Medication Adherence Warning',
            'message': (
                'You reported not taking medication before this assessment. '
                'Missing a dose can significantly affect motor control and keystroke patterns, '
                'potentially elevating your risk score. Please consult your neurologist about '
                'consistent medication adherence.'
            )
        })

    # --- Context rule: High fatigue → info caution
    if fatigue > 3:
        alerts.append({
            'type': 'info',
            'icon': '😴',
            'title': 'High Fatigue Noted',
            'message': (
                f'Fatigue level {fatigue}/5 reported. High fatigue can reduce typing accuracy '
                'and speed, which may affect assessment reliability. '
                'Consider repeating the test after adequate rest.'
            )
        })

    return {
        'risk_category':  risk_category,
        'action_summary': action_summary,
        'steps':          steps,
        'alerts':         alerts
    }

app = Flask(__name__, static_folder='static', static_url_path='')
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this in production!
CORS(app, supports_credentials=True)  # Enable CORS for frontend with credentials

# File paths
MODEL_FILENAME = "parkinsons_keystroke_model.joblib"
SCALER_FILENAME = "parkinsons_keystroke_scaler.joblib"
STAGE1_XGB_MODEL_FILENAME = "stage1_xgb_model.joblib"
STAGE2_XGB_MODEL_FILENAME = "stage2_xgb_model.joblib"

# Global variables for models and scaler
model = None
scaler = None
stage1_xgb_model = None
stage2_xgb_model = None
_model_lock = threading.Lock()  # Lock for thread-safe model loading
_model_loading = False  # Flag to track if model is being loaded

# Database setup
MONGODB_URI = os.environ.get('MONGODB_URI', 'mongodb://localhost:27017/')
DATABASE_NAME = 'parkinson_db'

# MongoDB client and database
client = None
db = None

def init_db():
    """Initialize the database and create indexes"""
    global client, db
    try:
        client = MongoClient(MONGODB_URI)
        db = client[DATABASE_NAME]
        
        # Create indexes for users collection
        db.users.create_index("username", unique=True)
        db.users.create_index("email", unique=True)
        
        # Create indexes for registrations collection
        db.registrations.create_index("user_id")
        db.registrations.create_index([("user_id", 1), ("registered_at", -1)])
        
        # Create indexes for predictions collection
        db.predictions.create_index("user_id")
        db.predictions.create_index([("user_id", 1), ("predicted_at", -1)])
        
        # Create indexes for test_metrics collection
        db.test_metrics.create_index("user_id")
        db.test_metrics.create_index([("user_id", 1), ("tested_at", -1)])
        
        # Create indexes for assessments collection (longitudinal tracking)
        db.assessments.create_index("user_id")
        db.assessments.create_index([("user_id", 1), ("timestamp", -1)])
        
        print(f"[OK] Database initialized: MongoDB at {MONGODB_URI}, Database: {DATABASE_NAME}")
    except Exception as e:
        print(f"[ERROR] Failed to connect to MongoDB: {e}")
        raise

def get_db():
    """Get database instance"""
    global db
    if db is None:
        init_db()
    return db

def objectid_to_str(obj):
    """Convert ObjectId to string in a dictionary"""
    if isinstance(obj, dict):
        return {k: objectid_to_str(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [objectid_to_str(item) for item in obj]
    elif isinstance(obj, ObjectId):
        return str(obj)
    else:
        return obj

def load_model():
    """Load all trained models and scaler (lazy loading, thread-safe)"""
    global model, scaler, stage1_xgb_model, stage2_xgb_model, _model_loading
    
    # If all models are already loaded, return immediately
    if model is not None and scaler is not None:
        return model, scaler
    
    # Use lock to prevent multiple threads from loading simultaneously
    with _model_lock:
        # Double-check after acquiring lock
        if model is not None and scaler is not None:
            return model, scaler
        
        # Check if another thread is already loading
        if _model_loading:
            # Wait a bit and check again
            import time
            timeout = 30  # 30 seconds timeout
            start_time = time.time()
            while _model_loading and (time.time() - start_time) < timeout:
                time.sleep(0.1)
            if model is not None and scaler is not None:
                return model, scaler
            if _model_loading:
                raise RuntimeError("Model loading timeout - another thread is still loading the model")
        
        try:
            _model_loading = True
            print("[INFO] Loading models and scaler...")
            
            # Check if required files exist
            if not os.path.exists(MODEL_FILENAME):
                raise FileNotFoundError(f"Model file not found: {MODEL_FILENAME}")
            if not os.path.exists(SCALER_FILENAME):
                raise FileNotFoundError(f"Scaler file not found: {SCALER_FILENAME}")
            
            # Load main model and scaler
            print("[INFO] Loading main model file...")
            model = joblib.load(MODEL_FILENAME)
            print("[INFO] Loading scaler file...")
            scaler = joblib.load(SCALER_FILENAME)
            
            # Load stage1 XGBoost model if available
            if os.path.exists(STAGE1_XGB_MODEL_FILENAME):
                try:
                    print("[INFO] Loading stage1 XGBoost model...")
                    # Check if xgboost is available
                    try:
                        import xgboost
                    except ImportError:
                        print("[WARNING] XGBoost library not installed. Skipping XGBoost models.")
                        print("[INFO] Install with: pip install xgboost")
                        stage1_xgb_model = None
                    else:
                        stage1_xgb_model = joblib.load(STAGE1_XGB_MODEL_FILENAME)
                        print("[OK] Stage1 XGBoost model loaded!")
                except Exception as e:
                    print(f"[WARNING] Failed to load stage1 XGBoost model: {e}")
                    stage1_xgb_model = None
            else:
                print("[WARNING] Stage1 XGBoost model not found, skipping...")
            
            # Load stage2 XGBoost model if available
            if os.path.exists(STAGE2_XGB_MODEL_FILENAME):
                try:
                    print("[INFO] Loading stage2 XGBoost model...")
                    # Check if xgboost is available (already checked above, but check again for safety)
                    try:
                        import xgboost
                    except ImportError:
                        print("[WARNING] XGBoost library not installed. Skipping XGBoost models.")
                        stage2_xgb_model = None
                    else:
                        stage2_xgb_model = joblib.load(STAGE2_XGB_MODEL_FILENAME)
                        print("[OK] Stage2 XGBoost model loaded!")
                except Exception as e:
                    print(f"[WARNING] Failed to load stage2 XGBoost model: {e}")
                    stage2_xgb_model = None
            else:
                print("[WARNING] Stage2 XGBoost model not found, skipping...")
            
            print("[OK] All models and scaler loaded successfully!")
            
            return model, scaler
        except Exception as e:
            print(f"[ERROR] Failed to load models: {e}")
            model = None
            scaler = None
            stage1_xgb_model = None
            stage2_xgb_model = None
            raise
        finally:
            _model_loading = False

@app.route('/')
def index():
    """Serve the frontend"""
    return app.send_static_file('index.html')

@app.route('/app.js')
def app_js():
    """Serve the JavaScript file"""
    return app.send_static_file('app.js')

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        load_model()
        models_status = {
            'main_model': model is not None,
            'scaler': scaler is not None,
            'stage1_xgb_model': stage1_xgb_model is not None,
            'stage2_xgb_model': stage2_xgb_model is not None
        }
        return jsonify({
            'status': 'healthy',
            'model_loaded': True,
            'models_status': models_status,
            'ensemble_available': stage1_xgb_model is not None and stage2_xgb_model is not None
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'model_loaded': False,
            'error': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict Parkinson's disease from typing metrics"""
    try:
        # Load model
        model, scaler = load_model()
        
        data = request.json
        
        # Check if keystroke data is provided (need to calculate metrics)
        if 'keystrokes' in data and 'reference_text' in data:
            # Validate and prepare keystroke data
            keystrokes_list = data['keystrokes']
            if not isinstance(keystrokes_list, list):
                return jsonify({
                    'error': 'keystrokes must be a list'
                }), 400
            
            # Filter out invalid keystrokes (must be dicts with required fields)
            valid_keystrokes = []
            for k in keystrokes_list:
                if isinstance(k, dict) and 'key' in k and 'press_time' in k and 'release_time' in k:
                    if isinstance(k.get('key'), str) and len(k['key']) == 1:  # Only single char keys
                        valid_keystrokes.append(k)
            
            if len(valid_keystrokes) == 0:
                return jsonify({
                    'error': 'No valid keystrokes found. Please ensure keystrokes are valid objects with key, press_time, and release_time.'
                }), 400
            
            # Wrap keystrokes in the expected format
            keystroke_data = {
                'keystrokes': valid_keystrokes
            }
            reference_text = data['reference_text']
            
            metrics = calculate_typing_metrics(
                keystroke_data, 
                reference_text, 
                output_path=None  # Don't save to file
            )
        elif 'metrics' in data:
            # Use provided metrics directly
            metrics = data['metrics']
        else:
            return jsonify({
                'error': 'Either keystrokes+reference_text or metrics must be provided'
            }), 400
        
        # Extract features in the correct order
        features = [
            metrics.get('mean_hold_time', 0),
            metrics.get('std_hold_time', 0),
            metrics.get('mean_flight_time', 0),
            metrics.get('std_flight_time', 0),
            metrics.get('typing_accuracy', 0),
            metrics.get('typing_speed_wpm', 0)
        ]
        
        # Convert to numpy array
        X = np.array([features])
        
        # Scale the data
        X_scaled = scaler.transform(X)
        
        # Get predictions from all available models
        predictions = []
        probabilities_list = []
        
        # Main model prediction
        main_prediction = model.predict(X_scaled)[0]
        predictions.append(main_prediction)
        
        if hasattr(model, 'predict_proba'):
            main_probs = model.predict_proba(X_scaled)[0]
            main_prob_parkinsons = float(main_probs[1])
        else:
            main_prob_parkinsons = 1.0 if main_prediction == 1 else 0.0
        probabilities_list.append(main_prob_parkinsons)
        
        # Stage1 XGBoost model prediction (if available)
        stage1_prob_parkinsons = None
        if stage1_xgb_model is not None:
            try:
                # XGBoost models might not need scaling, try both
                stage1_pred = stage1_xgb_model.predict(X)[0]
                predictions.append(stage1_pred)
                
                if hasattr(stage1_xgb_model, 'predict_proba'):
                    stage1_probs = stage1_xgb_model.predict_proba(X)[0]
                    stage1_prob_parkinsons = float(stage1_probs[1])
                else:
                    stage1_prob_parkinsons = 1.0 if stage1_pred == 1 else 0.0
                probabilities_list.append(stage1_prob_parkinsons)
            except Exception as e:
                print(f"[WARNING] Stage1 XGBoost prediction failed: {e}")
        
        # Stage2 XGBoost model prediction (if available)
        stage2_prob_parkinsons = None
        if stage2_xgb_model is not None:
            try:
                # XGBoost models might not need scaling, try both
                stage2_pred = stage2_xgb_model.predict(X)[0]
                predictions.append(stage2_pred)
                
                if hasattr(stage2_xgb_model, 'predict_proba'):
                    stage2_probs = stage2_xgb_model.predict_proba(X)[0]
                    stage2_prob_parkinsons = float(stage2_probs[1])
                else:
                    stage2_prob_parkinsons = 1.0 if stage2_pred == 1 else 0.0
                probabilities_list.append(stage2_prob_parkinsons)
            except Exception as e:
                print(f"[WARNING] Stage2 XGBoost prediction failed: {e}")
        
        # Ensemble: Weighted average of probabilities
        # Main model gets 40%, stage1 gets 30%, stage2 gets 30%
        if len(probabilities_list) == 1:
            # Only main model available
            ensemble_prob_parkinsons = probabilities_list[0]
            model_prediction = main_prediction
        elif len(probabilities_list) == 2:
            # Main + stage1
            ensemble_prob_parkinsons = 0.5 * probabilities_list[0] + 0.5 * probabilities_list[1]
            model_prediction = 1 if ensemble_prob_parkinsons >= 0.5 else 0
        else:
            # All three models available
            ensemble_prob_parkinsons = 0.4 * probabilities_list[0] + 0.3 * probabilities_list[1] + 0.3 * probabilities_list[2]
            model_prediction = 1 if ensemble_prob_parkinsons >= 0.5 else 0
        
        # Medication context for calibration
        med_context = data.get('medication_taken', 'No')
        is_medicated = True if med_context == 'Yes' else False

        # Apply calibration layer
        calibrated_result = get_final_prediction(
            metrics, 
            model_prediction, 
            ensemble_prob_parkinsons,
            medication_taken=is_medicated
        )
        
        # Prepare final result
        final_prediction = calibrated_result['prediction']
        prob_control = calibrated_result['probability_control']
        prob_parkinsons = calibrated_result['probability_parkinsons']
        confidence = calibrated_result['confidence']
        
        # Calculate risk category, recommended action, and personalised recommendations
        risk_category = calculate_risk_category(prob_parkinsons)
        recommended_action = get_recommended_action(risk_category)

        # Build context dict from optional request fields
        context = {
            'stress_level':    data.get('stress_level'),
            'anger_level':     data.get('anger_level'),
            'fatigue':         data.get('fatigue'),
            'medication_taken': data.get('medication_taken')
        }
        recommendations = get_personalized_recommendations(risk_category, context)

        result = {
            'prediction': final_prediction,
            'prediction_label': 'Parkinson\'s Disease' if final_prediction == 1 else 'Control (Normal)',
            'probability_control': round(prob_control, 1),
            'probability_parkinsons': round(prob_parkinsons, 1),
            'risk_category': risk_category,
            'recommended_action': recommended_action,
            'recommendations': recommendations,
            'confidence': confidence,
            'metrics': metrics,
            'calibration_applied': True,
            'medication_adjusted': calibrated_result.get('medication_adjusted', False),
            'adjustment_label': calibrated_result.get('adjustment_label', 'Unadjusted'),
            'model_probability_parkinsons': round(calibrated_result['model_probability_parkinsons'], 1),
            'calibrated_probability_parkinsons': round(calibrated_result['calibrated_probability_parkinsons'], 1),
            'xai_report': calibrated_result.get('xai_report'),
            'ensemble_used': len(probabilities_list) > 1,
            'models_count': len(probabilities_list)
        }
        
        # Add individual model probabilities if available
        if stage1_prob_parkinsons is not None:
            result['stage1_probability_parkinsons'] = round(stage1_prob_parkinsons * 100, 1)
        if stage2_prob_parkinsons is not None:
            result['stage2_probability_parkinsons'] = round(stage2_prob_parkinsons * 100, 1)
        
        # Save metrics and prediction to database
        user_id = session.get('user_id')
        database = get_db()
        
        # Save test metrics for every test (authenticated or not)
        try:
            user_object_id = None
            if user_id:
                # Convert user_id string to ObjectId if valid
                if isinstance(user_id, str) and not user_id.isdigit():
                    try:
                        user_object_id = ObjectId(user_id)
                    except (InvalidId, TypeError, ValueError):
                        pass  # user_object_id remains None
            
            # Store test metrics
            test_metrics_doc = {
                'mean_hold_time': metrics.get('mean_hold_time', 0),
                'std_hold_time': metrics.get('std_hold_time', 0),
                'mean_flight_time': metrics.get('mean_flight_time', 0),
                'std_flight_time': metrics.get('std_flight_time', 0),
                'typing_speed_wpm': metrics.get('typing_speed_wpm', 0),
                'typing_accuracy': metrics.get('typing_accuracy', 0),
                'tested_at': datetime.utcnow()
            }
            
            # Add user_id if authenticated
            if user_object_id:
                test_metrics_doc['user_id'] = user_object_id
            
            database.test_metrics.insert_one(test_metrics_doc)
            
        except Exception as e:
            print(f"[WARNING] Failed to save test metrics: {e}")
            # Continue even if save fails - prediction is still returned
        
        # Save prediction to database (if user is authenticated)
        if user_id:
            try:
                # Convert user_id string to ObjectId
                if isinstance(user_id, str) and not user_id.isdigit():
                    try:
                        user_object_id = ObjectId(user_id)
                        
                        # Get additional context data from request (if provided)
                        medication_taken = data.get('medication_taken', None)  # Yes/No
                        stress_level = data.get('stress_level', None)  # 1-5
                        anger_level = data.get('anger_level', None)  # 1-5
                        fatigue = data.get('fatigue', None)  # Optional
                        
                        # Store prediction (keep existing for backward compatibility)
                        prediction_doc = {
                            'user_id': user_object_id,
                            'prediction': final_prediction,
                            'prediction_label': result['prediction_label'],
                            'probability_control': result['probability_control'],
                            'probability_parkinsons': result['probability_parkinsons'],
                            'confidence': confidence,
                            'medication_adjusted': result.get('medication_adjusted', False),
                            'adjustment_label': result.get('adjustment_label', 'Unadjusted'),
                            'predicted_at': datetime.utcnow()
                        }
                        
                        database.predictions.insert_one(prediction_doc)
                        
                        # Store comprehensive assessment (longitudinal tracking)
                        assessment_doc = {
                            'user_id': user_object_id,
                            'timestamp': datetime.utcnow(),
                            'model_probability_score': round(prob_parkinsons, 2),
                            'risk_category': risk_category,
                            'prediction': final_prediction,
                            'prediction_label': result['prediction_label'],
                            'probability_control': result['probability_control'],
                            'probability_parkinsons': result['probability_parkinsons'],
                            'confidence': confidence,
                            # Typing biomarker metrics
                            'mean_hold_time': metrics.get('mean_hold_time', 0),
                            'std_hold_time': metrics.get('std_hold_time', 0),
                            'mean_flight_time': metrics.get('mean_flight_time', 0),
                            'std_flight_time': metrics.get('std_flight_time', 0),
                            'typing_speed_wpm': metrics.get('typing_speed_wpm', 0),
                            'typing_accuracy': metrics.get('typing_accuracy', 0),
                            # Contextual factors
                            'medication_taken': medication_taken,
                            'medication_adjusted': result.get('medication_adjusted', False),
                            'adjustment_label': result.get('adjustment_label', 'Unadjusted'),
                            'stress_level': stress_level,
                            'anger_level': anger_level,
                            'fatigue': fatigue
                        }
                        
                        database.assessments.insert_one(assessment_doc)
                        
                        # Keep only the last 2 predictions per user (for backward compatibility)
                        # Get all predictions for this user, sorted by date descending
                        all_predictions = database.predictions.find(
                            {'user_id': user_object_id}
                        ).sort('predicted_at', -1)
                        
                        # Delete all predictions after the 2nd one
                        prediction_ids = [p['_id'] for p in all_predictions]
                        if len(prediction_ids) > 2:
                            ids_to_delete = prediction_ids[2:]
                            database.predictions.delete_many({'_id': {'$in': ids_to_delete}})
                            
                    except (InvalidId, TypeError, ValueError):
                        pass  # Skip saving if user_id is invalid
            except Exception as e:
                print(f"[WARNING] Failed to save prediction: {e}")
                # Continue even if save fails - prediction is still returned
        
        return jsonify(result), 200
        
    except Exception as e:
        import traceback
        print(f"Error in predict endpoint: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/calculate-metrics', methods=['POST'])
def calculate_metrics_endpoint():
    """Calculate typing metrics from keystroke data"""
    try:
        data = request.json
        
        if 'keystrokes' not in data or 'reference_text' not in data:
            return jsonify({
                'error': 'keystrokes and reference_text must be provided'
            }), 400
        
        # Wrap keystrokes in the expected format
        keystroke_data = {
            'keystrokes': data['keystrokes']
        }
        
        metrics = calculate_typing_metrics(
            keystroke_data,
            data['reference_text'],
            output_path=None
        )
        
        # Save test metrics to database (if user is authenticated)
        user_id = session.get('user_id')
        if user_id:
            try:
                database = get_db()
                
                # Convert user_id string to ObjectId if valid
                if isinstance(user_id, str) and not user_id.isdigit():
                    try:
                        user_object_id = ObjectId(user_id)
                        
                        # Store test metrics
                        test_metrics_doc = {
                            'user_id': user_object_id,
                            'mean_hold_time': metrics.get('mean_hold_time', 0),
                            'std_hold_time': metrics.get('std_hold_time', 0),
                            'mean_flight_time': metrics.get('mean_flight_time', 0),
                            'std_flight_time': metrics.get('std_flight_time', 0),
                            'typing_speed_wpm': metrics.get('typing_speed_wpm', 0),
                            'typing_accuracy': metrics.get('typing_accuracy', 0),
                            'tested_at': datetime.utcnow()
                        }
                        
                        database.test_metrics.insert_one(test_metrics_doc)
                        
                    except (InvalidId, TypeError, ValueError):
                        pass  # Skip saving if user_id is invalid
            except Exception as e:
                print(f"[WARNING] Failed to save test metrics: {e}")
                # Continue even if save fails - metrics are still returned
        
        return jsonify({
            'metrics': metrics
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/registrations', methods=['GET'])
def get_registrations():
    """Get registrations for the logged-in user only"""
    try:
        # Check if user is authenticated
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        database = get_db()
        
        # Convert user_id string to ObjectId
        try:
            # Ensure user_id is a string
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            # Check if this looks like an old SQLite integer ID
            if user_id.isdigit() and len(user_id) < 10:
                session.clear()
                return jsonify({
                    'error': 'Session expired. Please logout and login again.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Get registrations for the logged-in user, sorted by registered_at descending
        registrations_cursor = database.registrations.find(
            {'user_id': user_object_id}
        ).sort('registered_at', -1)
        
        registrations = []
        for reg in registrations_cursor:
            reg_dict = {
                'id': str(reg['_id']),
                'name': reg['name'],
                'age': reg['age'],
                'place': reg['place'],
                'occupation': reg['occupation'],
                'registered_at': reg['registered_at'].isoformat() if isinstance(reg['registered_at'], datetime) else str(reg['registered_at'])
            }
            registrations.append(reg_dict)
        
        return jsonify({
            'success': True,
            'count': len(registrations),
            'registrations': registrations
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/my-profile', methods=['GET'])
def get_my_profile():
    """Get current user's profile information"""
    try:
        # Check if user is authenticated
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        database = get_db()
        
        # Convert user_id string to ObjectId
        try:
            # Ensure user_id is a string
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            # Check if this looks like an old SQLite integer ID
            if user_id.isdigit() and len(user_id) < 10:
                session.clear()
                return jsonify({
                    'error': 'Session expired. Please logout and login again.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Get user info
        user = database.users.find_one({'_id': user_object_id})
        
        if not user:
            return jsonify({
                'error': 'User not found'
            }), 404
        
        # Get user's registration count
        reg_count = database.registrations.count_documents({'user_id': user_object_id})
        
        return jsonify({
            'success': True,
            'user': {
                'id': str(user['_id']),
                'username': user['username'],
                'email': user['email'],
                'created_at': user['created_at'].isoformat() if isinstance(user['created_at'], datetime) else str(user['created_at']),
                'registration_count': reg_count
            }
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

def hash_password(password):
    """Hash a password using SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

@app.route('/api/signup', methods=['POST'])
def signup():
    """Create a new user account"""
    try:
        data = request.json
        
        # Validate required fields
        if 'username' not in data or not data['username']:
            return jsonify({'error': 'Username is required'}), 400
        if 'email' not in data or not data['email']:
            return jsonify({'error': 'Email is required'}), 400
        if 'password' not in data or not data['password']:
            return jsonify({'error': 'Password is required'}), 400
        
        username = data['username'].strip()
        email = data['email'].strip()
        password = data['password']
        
        # Validate password length
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        
        # Hash password
        hashed_password = hash_password(password)
        
        # Store user in database
        database = get_db()
        
        # Check if username or email already exists
        existing_user = database.users.find_one({
            '$or': [
                {'username': username},
                {'email': email}
            ]
        })
        
        if existing_user:
            if existing_user.get('username') == username:
                return jsonify({'error': 'Username already exists'}), 400
            elif existing_user.get('email') == email:
                return jsonify({'error': 'Email already exists'}), 400
        
        try:
            user_doc = {
                'username': username,
                'email': email,
                'password': hashed_password,
                'created_at': datetime.utcnow()
            }
            
            result = database.users.insert_one(user_doc)
            user_id = str(result.inserted_id)
            
            # Set session
            session['user_id'] = user_id
            session['username'] = username
            
            user_data = {
                'id': user_id,
                'username': username,
                'email': email
            }
            
            print(f"[SIGNUP] New user created: ID={user_id}, Username={username}, Email={email}")
            
            return jsonify({
                'success': True,
                'message': 'Account created successfully',
                'user': user_data
            }), 200
            
        except DuplicateKeyError as e:
            # Fallback error handling (shouldn't reach here due to pre-check)
            return jsonify({'error': 'User already exists'}), 400
            
    except Exception as e:
        import traceback
        print(f"Error in signup endpoint: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/login', methods=['POST'])
def login():
    """Login user"""
    try:
        data = request.json
        
        # Validate required fields
        if 'username' not in data or not data['username']:
            return jsonify({'error': 'Username is required'}), 400
        if 'password' not in data or not data['password']:
            return jsonify({'error': 'Password is required'}), 400
        
        username = data['username'].strip()
        password = data['password']
        hashed_password = hash_password(password)
        
        # Check user credentials
        database = get_db()
        user = database.users.find_one({
            'username': username,
            'password': hashed_password
        })
        
        if user:
            # Set session
            user_id = str(user['_id'])
            session['user_id'] = user_id
            session['username'] = user['username']
            
            user_data = {
                'id': user_id,
                'username': user['username'],
                'email': user['email']
            }
            
            print(f"[LOGIN] User logged in: ID={user_id}, Username={username}")
            
            return jsonify({
                'success': True,
                'message': 'Login successful',
                'user': user_data
            }), 200
        else:
            return jsonify({'error': 'Invalid username or password'}), 401
            
    except Exception as e:
        import traceback
        print(f"Error in login endpoint: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/logout', methods=['POST'])
def logout():
    """Logout user"""
    session.clear()
    return jsonify({
        'success': True,
        'message': 'Logged out successfully'
    }), 200

@app.route('/api/my-predictions', methods=['GET'])
def get_my_predictions():
    """Get last 2 predictions for the logged-in user"""
    try:
        # Check if user is authenticated
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        database = get_db()
        
        # Convert user_id string to ObjectId
        try:
            # Ensure user_id is a string
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            # Check if this looks like an old SQLite integer ID
            if user_id.isdigit() and len(user_id) < 10:
                session.clear()
                return jsonify({
                    'error': 'Session expired. Please logout and login again.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Get last 2 predictions for the user, sorted by predicted_at descending
        predictions_cursor = database.predictions.find(
            {'user_id': user_object_id}
        ).sort('predicted_at', -1).limit(2)
        
        predictions = []
        for pred in predictions_cursor:
            pred_dict = {
                'id': str(pred['_id']),
                'prediction': pred['prediction'],
                'prediction_label': pred['prediction_label'],
                'probability_control': pred['probability_control'],
                'probability_parkinsons': pred['probability_parkinsons'],
                'confidence': pred['confidence'],
                'predicted_at': pred['predicted_at'].isoformat() if isinstance(pred['predicted_at'], datetime) else str(pred['predicted_at'])
            }
            predictions.append(pred_dict)
        
        return jsonify({
            'success': True,
            'count': len(predictions),
            'predictions': predictions
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/my-assessments', methods=['GET'])
def get_my_assessments():
    """Get all assessment history for the logged-in user (longitudinal tracking)"""
    try:
        # Check if user is authenticated
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        database = get_db()
        if database is None:
            return jsonify({'error': 'Database connection failed'}), 500
        
        # Convert user_id string to ObjectId
        try:
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            if user_id.isdigit() and len(user_id) < 10:
                session.clear()
                return jsonify({
                    'error': 'Session expired. Please logout and login again.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Get all assessments for the user, sorted by timestamp descending
        assessments_cursor = database.assessments.find(
            {'user_id': user_object_id}
        ).sort('timestamp', -1)
        
        assessments = []
        for assessment in assessments_cursor:
            assessment_dict = {
                'id': str(assessment['_id']),
                'timestamp': assessment['timestamp'].isoformat() if isinstance(assessment['timestamp'], datetime) else str(assessment['timestamp']),
                'model_probability_score': assessment.get('model_probability_score', 0),
                'risk_category': assessment.get('risk_category', 'Unknown'),
                'prediction': assessment.get('prediction', 0),
                'prediction_label': assessment.get('prediction_label', 'Unknown'),
                'probability_control': assessment.get('probability_control', 0),
                'probability_parkinsons': assessment.get('probability_parkinsons', 0),
                'confidence': assessment.get('confidence', 'Unknown'),
                # Typing biomarker metrics
                'mean_hold_time': assessment.get('mean_hold_time', 0),
                'std_hold_time': assessment.get('std_hold_time', 0),
                'mean_flight_time': assessment.get('mean_flight_time', 0),
                'std_flight_time': assessment.get('std_flight_time', 0),
                'typing_speed_wpm': assessment.get('typing_speed_wpm', 0),
                'typing_accuracy': assessment.get('typing_accuracy', 0),
                # Contextual factors
                'medication_taken': assessment.get('medication_taken'),
                'stress_level': assessment.get('stress_level'),
                'anger_level': assessment.get('anger_level'),
                'fatigue': assessment.get('fatigue')
            }
            assessments.append(assessment_dict)
        
        return jsonify({
            'success': True,
            'count': len(assessments),
            'assessments': assessments
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/multi-risk', methods=['GET'])
def get_multi_risk():
    """Calculate multi-condition risk scores for the dashboard"""
    try:
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'error': 'Please login first'}), 401
            
        database = get_db()
        if database is None:
            return jsonify({'error': 'Database connection failed'}), 500
            
        try:
            user_object_id = ObjectId(user_id)
        except:
            return jsonify({'error': 'Invalid session'}), 401
            
        # Fetch last 5 assessments for longitudinal analysis
        assessments = list(database.assessments.find(
            {'user_id': user_object_id}
        ).sort('timestamp', -1).limit(5))
        
        if not assessments:
            return jsonify({
                'success': True,
                'status': 'no_data',
                'message': 'Complete an assessment to see your dashboard'
            }), 200
            
        latest = assessments[0]
        
        # 1. Parkinson's Risk (Existing Logic)
        pd_risk = latest.get('model_probability_score', 0)
        
        # 2. Essential Tremor (ET)
        # Based on "High-frequency tremor-like fluctuations" (STDs relative to means)
        mean_ht = latest.get('mean_hold_time', 0) or 0
        std_ht = latest.get('std_hold_time', 0)
        mean_ft = latest.get('mean_flight_time', 0) or 0
        std_ft = latest.get('std_flight_time', 0)
        
        # Avoid division by zero
        ht_var_ratio = std_ht / mean_ht if mean_ht > 0 else 0
        ft_var_ratio = std_ft / mean_ft if mean_ft > 0 else 0
        
        # Heuristic: Variability starts indicating tremor-like noise
        # Dampened sensitivity: scaled by 0.4 instead of raw boosting
        # We also incorporate a base correlation with the main PD model (30% weight)
        tremor_score = (ht_var_ratio * 40) + (ft_var_ratio * 40)
        et_risk_raw = (pd_risk * 0.3) + (tremor_score * 0.7)
        et_risk = float(np.clip(et_risk_raw, 0, 100))
        
        # 3. Cognitive Decline (CD)
        # Based on "Delayed responses + Longitudinal variability"
        delay_factor = (mean_ht / 300.0) * 50  # Slower baseline reference (300ms)
        
        long_var_factor = 0
        if len(assessments) >= 3:
            speeds = [a.get('typing_speed_wpm', 0) for a in assessments]
            speed_std = np.std(speeds)
            speed_mean = np.mean(speeds)
            
            if speed_mean > 0:
                cv = speed_std / speed_mean
                # Cap variability contribution to avoid 100% saturation from short tests
                long_var_factor = min(40, cv * 50) 
            
        # Weighted mix: 30% PD risk, 70% Cognitive features
        cd_score = delay_factor + long_var_factor
        cd_risk_raw = (pd_risk * 0.3) + (cd_score * 0.7)
        
        cd_risk = float(np.clip(cd_risk_raw, 0, 100))
        
        return jsonify({
            'success': True,
            'status': 'data_available',
            'risks': {
                'parkinsons': float(np.round(pd_risk, 1)),
                'essential_tremor': float(np.round(et_risk, 1)),
                'cognitive_decline': float(np.round(cd_risk, 1))
            },
            'trends': {
                'parkinsons': 'increasing' if pd_risk > 50 else 'stable',
                'essential_tremor': 'increasing' if et_risk > 40 else 'stable',
                'cognitive_decline': 'increasing' if cd_risk > 40 else 'stable'
            }
        }), 200
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/future-risk', methods=['GET'])
def get_future_risk():
    """Predict future Parkinson's risk based on historical trend"""
    try:
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({'error': 'Please login first'}), 401
        
        database = get_db()
        
        # Convert user_id string to ObjectId
        try:
            if not isinstance(user_id, str):
                user_id = str(user_id)
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            return jsonify({'error': 'Invalid session'}), 401
        
        # Get assessments sorted by timestamp ASCENDING for trend analysis
        assessments_cursor = database.assessments.find(
            {'user_id': user_object_id}
        ).sort('timestamp', 1)
        
        assessments = list(assessments_cursor)
        
        if len(assessments) < 3:
            return jsonify({
                'success': False,
                'error': 'Insufficient data for projection. Please perform at least 3 clinical sessions over different days.',
                'code': 'insufficient_data'
            }), 200

        # Prepare X (days since first assessment) and Y (probability score)
        first_date = assessments[0]['timestamp']
        x_days = []
        y_scores = []
        
        for a in assessments:
            ts = a['timestamp']
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace('Z', '+00:00'))
            
            delta = ts - first_date
            x_days.append(delta.total_seconds() / (24 * 3600)) # in days
            y_scores.append(a.get('model_probability_score', 0))

        # Perform Linear Regression (y = mx + c)
        # polyfit returns [m, c] for degree 1
        m, c = np.polyfit(x_days, y_scores, 1)
        
        # Current status (today)
        days_from_start_to_today = (datetime.utcnow() - first_date).total_seconds() / (24 * 3600)
        
        # Projections
        projections = {}
        trajectory = []
        
        # Specific projection points for dashboard cards
        for label, delta_days in [('3m', 90), ('6m', 180), ('1y', 365)]:
            target_days = days_from_start_to_today + delta_days
            pred_y = m * target_days + c
            # Using np.round to satisfy linter type checking
            projections[label] = float(np.round(max(0.0, min(100.0, float(pred_y))), 1))

        # Weekly trajectory for the line chart (52 weeks)
        for week in range(0, 53):
            delta_days = week * 7
            target_days = days_from_start_to_today + delta_days
            val = m * target_days + c
            trajectory.append({
                'week': week,
                'risk': float(np.round(max(0.0, min(100.0, float(val))), 1))
            })

        trend = "increasing" if m > 0.01 else "decreasing" if m < -0.01 else "stable"

        # --- FIX: Check for sufficient longitudinal data span ---
        # If assessments cover less than 7 days, force a stable trend
        # to prevent short-term fluctuations from projecting 100% or 0% risk.
        time_span_days = x_days[-1] - x_days[0]
        # --- FIX: Check for sufficient longitudinal data span ---
        # If assessments cover less than 7 days, force a conservative constrained trend
        # to prevent short-term fluctuations from projecting 100% or 0% risk,
        # while still showing some progression direction.
        time_span_days = x_days[-1] - x_days[0]
        if time_span_days < 7:
            # Determine direction from raw slope
            direction = 1.0 if m > 0 else -1.0
            
            # Allow max 20% change per year (conservative estimate)
            # 20% per 365 days = ~0.055% per day
            annual_cap = 20.0
            max_daily_slope = annual_cap / 365.0
            
            # Use the smaller of the raw slope or the cap (magnitude)
            # If raw m is 1500, we clamp to 0.055
            # If raw m is 0.01 (very flat), we keep it
            
            # Since short term data usually produce huge slopes, we inevitably clamp.
            m_safe = direction * min(abs(m), max_daily_slope)
            
            # Recalculate c (intercept) based on the new slope passing through the MEAN point
            # y_bar = m * x_bar + c  =>  c = y_bar - m * x_bar
            x_bar = sum(x_days) / len(x_days)
            y_bar = sum(y_scores) / len(y_scores)
            c = y_bar - m_safe * x_bar
            
            m = m_safe  # Update the main slope variable
            trend = "increasing" if m > 0.001 else "decreasing" if m < -0.001 else "stable"
            
            # Recalculate projections with safe slope
            projections = {}
            trajectory = []
            
            # Specific projection points
            for label, delta_days in [('3m', 90), ('6m', 180), ('1y', 365)]:
                target_days = days_from_start_to_today + delta_days
                pred_y = m * target_days + c
                projections[label] = float(np.round(max(0.0, min(100.0, float(pred_y))), 1))

            # Weekly trajectory
            for week in range(0, 53):
                delta_days = week * 7
                target_days = days_from_start_to_today + delta_days
                val = m * target_days + c
                trajectory.append({
                    'week': week,
                    'risk': float(np.round(max(0.0, min(100.0, float(val))), 1))
                })
                
            return jsonify({
                'success': True,
                'forecast': projections,
                'trajectory': trajectory,
                'trend': trend,
                'slope': float(m),
                'trend_message': f'Short-term data detected. Showing projected plausible trend (capped at {annual_cap}%/year).',
                'note': 'At least 7 days of data required for accurate patient-specific forecasting.'
            }), 200
        # --------------------------------------------------------
        # --------------------------------------------------------

    except Exception as e:
        import traceback
        print(f"[ERROR] Future risk calculation failed: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/api/assessment-stats', methods=['GET'])
def get_assessment_stats():
    """Get aggregated statistics for trend visualization"""
    try:
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        database = get_db()
        
        try:
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            if user_id.isdigit() and len(user_id) < 10:
                session.clear()
                return jsonify({
                    'error': 'Session expired. Please logout and login again.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError):
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Get all assessments sorted by timestamp ascending (for trend analysis)
        assessments_cursor = database.assessments.find(
            {'user_id': user_object_id}
        ).sort('timestamp', 1)
        
        assessments = list(assessments_cursor)
        
        if len(assessments) == 0:
            return jsonify({
                'success': True,
                'count': 0,
                'trends': [],
                'stats': {}
            }), 200
        
        # Prepare trend data
        trends = []
        typing_speeds = []
        mean_hold_times = []
        variabilities = []
        
        for assessment in assessments:
            timestamp = assessment['timestamp'].isoformat() if isinstance(assessment['timestamp'], datetime) else str(assessment['timestamp'])
            prob = assessment.get('model_probability_score', 0)
            typing_speed = assessment.get('typing_speed_wpm', 0)
            mean_hold = assessment.get('mean_hold_time', 0)
            std_hold = assessment.get('std_hold_time', 0)
            
            trends.append({
                'date': timestamp,
                'risk_probability': prob,
                'risk_category': assessment.get('risk_category', 'Unknown')
            })
            
            typing_speeds.append(typing_speed)
            mean_hold_times.append(mean_hold)
            variabilities.append(std_hold)
        
        # Calculate neuromotor stability index
        # Lower variability and consistent speed = higher stability
        if len(typing_speeds) > 1:
            speed_std = np.std(typing_speeds) if len(typing_speeds) > 0 else 0
            hold_std = np.std(mean_hold_times) if len(mean_hold_times) > 0 else 0
            variability_std = np.std(variabilities) if len(variabilities) > 0 else 0
            
            # Normalize to 0-100 scale (lower is better, so invert)
            avg_speed = np.mean(typing_speeds) if len(typing_speeds) > 0 else 0
            stability_score = max(0, 100 - (speed_std * 2 + hold_std * 0.5 + variability_std * 0.5))
        else:
            stability_score = 50  # Default for single assessment
        
        stats = {
            'total_assessments': len(assessments),
            'avg_risk_probability': round(np.mean([t['risk_probability'] for t in trends]), 2) if trends else 0,
            'avg_typing_speed': round(np.mean(typing_speeds), 2) if typing_speeds else 0,
            'avg_mean_hold_time': round(np.mean(mean_hold_times), 2) if mean_hold_times else 0,
            'neuromotor_stability_index': round(stability_score, 2)
        }
        
        return jsonify({
            'success': True,
            'count': len(assessments),
            'trends': trends,
            'stats': stats
        }), 200
        
    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/check-auth', methods=['GET'])
def check_auth():
    """Check if user is authenticated"""
    if 'user_id' in session:
        return jsonify({
            'authenticated': True,
            'user_id': session['user_id'],
            'username': session.get('username')
        }), 200
    else:
        return jsonify({
            'authenticated': False
        }), 200

@app.route('/api/register', methods=['POST'])
def register():
    """Register a new user"""
    try:
        data = request.json
        
        # Validate required fields
        required_fields = ['name', 'age', 'place', 'occupation']
        for field in required_fields:
            if field not in data or not data[field]:
                return jsonify({
                    'error': f'{field} is required'
                }), 400
        
        # Validate age
        try:
            age = int(data['age'])
            if age < 1 or age > 120:
                return jsonify({
                    'error': 'Age must be between 1 and 120'
                }), 400
        except (ValueError, TypeError):
            return jsonify({
                'error': 'Age must be a valid number'
            }), 400
        
        # Check if user is authenticated
        user_id = session.get('user_id')
        if not user_id:
            return jsonify({
                'error': 'Please login first'
            }), 401
        
        # Convert user_id string to ObjectId
        try:
            # Ensure user_id is a string
            if not isinstance(user_id, str):
                user_id = str(user_id)
            
            # Check if this looks like an old SQLite integer ID
            # ObjectIds are 24-character hex strings, integers are much shorter
            if user_id.isdigit() and len(user_id) < 10:
                # This is likely an old SQLite ID - user needs to re-login
                session.clear()  # Clear the invalid session
                return jsonify({
                    'error': 'Session expired. Please logout and login again to continue with MongoDB.'
                }), 401
            
            user_object_id = ObjectId(user_id)
        except (InvalidId, TypeError, ValueError) as e:
            # If conversion fails, clear the session and ask user to re-login
            session.clear()
            return jsonify({
                'error': 'Invalid session. Please logout and login again.'
            }), 401
        
        # Store registration data in database
        database = get_db()
        
        registration_doc = {
            'user_id': user_object_id,
            'name': data['name'].strip(),
            'age': age,
            'place': data['place'].strip(),
            'occupation': data['occupation'].strip(),
            'registered_at': datetime.utcnow()
        }
        
        result = database.registrations.insert_one(registration_doc)
        registration_id = result.inserted_id
        
        # Fetch the created record
        user_record = database.registrations.find_one({'_id': registration_id})
        
        registration_data = {
            'id': str(user_record['_id']),
            'name': user_record['name'],
            'age': user_record['age'],
            'place': user_record['place'],
            'occupation': user_record['occupation'],
            'registered_at': user_record['registered_at'].isoformat() if isinstance(user_record['registered_at'], datetime) else str(user_record['registered_at'])
        }
        
        print(f"[REGISTRATION] User ID={user_id} registered: Registration ID={registration_data['id']}, Name={registration_data['name']}, Age={registration_data['age']}, Place={registration_data['place']}, Occupation={registration_data['occupation']}")
        
        return jsonify({
            'success': True,
            'message': 'Registration successful',
            'user': registration_data
        }), 200
        
    except Exception as e:
        import traceback
        print(f"Error in register endpoint: {e}")
        print(traceback.format_exc())
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("Parkinson's Disease Prediction API Server")
    print("=" * 60)
    
    # Initialize database
    try:
        init_db()
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize MongoDB: {e}")
        print("Make sure MongoDB is running and accessible!\n")
        exit(1)
    
    # Model will be loaded on first request (lazy loading)
    # This prevents blocking during startup
    print("\n[INFO] Model will be loaded on first request")
    print("[OK] Server starting on http://localhost:5000")
    print("[OK] Open your browser to http://localhost:5000\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

