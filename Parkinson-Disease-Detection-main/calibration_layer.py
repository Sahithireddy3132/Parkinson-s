"""
Calibration Layer for Parkinson's Disease Prediction
Adjusts model predictions based on training data distributions and thresholds
"""

import numpy as np
import pandas as pd

# Training data statistics (from final.csv analysis)
CONTROL_STATS = {
    'mean_hold_time': {'mean': 104.91, 'std': 9.90, 'min': 80, 'max': 130},
    'std_hold_time': {'mean': 25.53, 'std': 4.76, 'min': 15, 'max': 35},
    'mean_flight_time': {'mean': 200, 'std': 80, 'min': 100, 'max': 400},  # Estimated
    'std_flight_time': {'mean': 80, 'std': 40, 'min': 20, 'max': 200},  # Estimated
    'typing_speed_wpm': {'mean': 60.05, 'std': 4.73, 'min': 47, 'max': 70},
    'typing_accuracy': {'mean': 95.80, 'std': 2.71, 'min': 90, 'max': 100}
}

PARKINSONS_STATS = {
    'mean_hold_time': {'mean': 209.75, 'std': 29.77, 'min': 150, 'max': 300},
    'std_hold_time': {'mean': 59.82, 'std': 13.41, 'min': 40, 'max': 90},
    'mean_flight_time': {'mean': 450, 'std': 150, 'min': 200, 'max': 800},  # Estimated
    'std_flight_time': {'mean': 180, 'std': 50, 'min': 100, 'max': 250},  # Estimated
    'typing_speed_wpm': {'mean': 29.57, 'std': 4.77, 'min': 20, 'max': 40},
    'typing_accuracy': {'mean': 74.96, 'std': 6.56, 'min': 60, 'max': 85}
}

def calculate_feature_score(value, control_stats, parkinsons_stats, higher_is_parkinsons=True):
    """
    Calculate a score (0-1) indicating how close the value is to Parkinson's vs Control
    0 = Very close to Control, 1 = Very close to Parkinson's
    """
    control_mean = control_stats['mean']
    control_std = control_stats['std']
    parkinsons_mean = parkinsons_stats['mean']
    parkinsons_std = parkinsons_stats['std']
    
    # Calculate z-scores
    z_control = abs((value - control_mean) / control_std) if control_std > 0 else 0
    z_parkinsons = abs((value - parkinsons_mean) / parkinsons_std) if parkinsons_std > 0 else 0
    
    # If value is between the two means, interpolate
    if control_mean <= value <= parkinsons_mean or parkinsons_mean <= value <= control_mean:
        # Linear interpolation between control and parkinsons
        if higher_is_parkinsons:
            if value <= control_mean:
                return 0.0
            elif value >= parkinsons_mean:
                return 1.0
            else:
                return (value - control_mean) / (parkinsons_mean - control_mean)
        else:
            # For features where lower is parkinsons (like speed, accuracy)
            if value >= control_mean:
                return 0.0
            elif value <= parkinsons_mean:
                return 1.0
            else:
                return (control_mean - value) / (control_mean - parkinsons_mean)
    else:
        # Value is outside the range, use z-scores
        if z_control < z_parkinsons:
            return 0.0
        else:
            return 1.0

def calibrate_prediction(metrics, model_probability_parkinsons, medication_taken=False):
    """
    Calibrate the model prediction using metric-based analysis
    
    Args:
        metrics: Dictionary of typing biomarkers
        model_probability_parkinsons: Probability from ML model (0-1)
        medication_taken: Whether the user took medication (bool)
        
    Returns:
        calibrated_prob_parkinsons: Calibrated probability (0-1)
        confidence: Confidence level string
        calibration_factor: How much adjustment was applied
        feature_scores: Individual biomarker scores
    """
    # Calculate feature scores for each metric
    feature_scores = {}
    
    # Mean hold time (higher = more parkinsons)
    feature_scores['mean_hold_time'] = calculate_feature_score(
        metrics['mean_hold_time'],
        CONTROL_STATS['mean_hold_time'],
        PARKINSONS_STATS['mean_hold_time'],
        higher_is_parkinsons=True
    )
    
    # Std hold time (higher = more parkinsons)
    feature_scores['std_hold_time'] = calculate_feature_score(
        metrics['std_hold_time'],
        CONTROL_STATS['std_hold_time'],
        PARKINSONS_STATS['std_hold_time'],
        higher_is_parkinsons=True
    )
    
    # Mean flight time (higher = more parkinsons)
    feature_scores['mean_flight_time'] = calculate_feature_score(
        metrics['mean_flight_time'],
        CONTROL_STATS['mean_flight_time'],
        PARKINSONS_STATS['mean_flight_time'],
        higher_is_parkinsons=True
    )
    
    # Std flight time (higher = more parkinsons)
    feature_scores['std_flight_time'] = calculate_feature_score(
        metrics['std_flight_time'],
        CONTROL_STATS['std_flight_time'],
        PARKINSONS_STATS['std_flight_time'],
        higher_is_parkinsons=True
    )
    
    # Typing speed (lower = more parkinsons)
    feature_scores['typing_speed_wpm'] = calculate_feature_score(
        metrics['typing_speed_wpm'],
        CONTROL_STATS['typing_speed_wpm'],
        PARKINSONS_STATS['typing_speed_wpm'],
        higher_is_parkinsons=False
    )
    
    # Typing accuracy (lower = more parkinsons)
    feature_scores['typing_accuracy'] = calculate_feature_score(
        metrics['typing_accuracy'],
        CONTROL_STATS['typing_accuracy'],
        PARKINSONS_STATS['typing_accuracy'],
        higher_is_parkinsons=False
    )
    
    # Weighted average of feature scores
    # Give more weight to accuracy and speed (more reliable indicators)
    weights = {
        'mean_hold_time': 0.15,
        'std_hold_time': 0.15,
        'mean_flight_time': 0.15,
        'std_flight_time': 0.15,
        'typing_speed_wpm': 0.20,
        'typing_accuracy': 0.20
    }
    
    # MEDICATION ADJUSTMENT: 
    # If medication is taken, motor variability (STDs) is suppressed.
    # We increase the weight of variability to make the signal more sensitive.
    if medication_taken:
        # Increase variability weights
        weights['std_hold_time'] = 0.25
        weights['std_flight_time'] = 0.25
        # Decrease others to rebalance
        weights['mean_hold_time'] = 0.10
        weights['mean_flight_time'] = 0.10
        weights['typing_speed_wpm'] = 0.15
        weights['typing_accuracy'] = 0.15
        
        # SPEED NORMALIZATION:
        # If medication is taken, speed is artificially boosted.
        # We normalize the speed score by increasing it slightly (making it more "Parkinsonian")
        # if it's already in a suspicious range.
        speed_score = feature_scores.get('typing_speed_wpm', 0)
        if speed_score > 0.4:
            feature_scores['typing_speed_wpm'] = min(1.0, speed_score * 1.25)

    metric_based_score = sum(feature_scores[k] * weights[k] for k in feature_scores.keys())
    
    # Combine model prediction with metric-based score
    # Use weighted average: 60% model, 40% metric-based analysis
    model_weight = 0.6
    metric_weight = 0.4
    
    calibrated_prob = (model_probability_parkinsons * model_weight + 
                       metric_based_score * metric_weight)
    
    # Apply conservative threshold - require strong evidence for Parkinson's
    # If metrics clearly suggest control (score < 0.3), heavily bias towards control
    if metric_based_score < 0.3:
        # Strong control indicators - reduce parkinsons probability significantly
        calibrated_prob = calibrated_prob * 0.3
    
    # If metrics are in middle range (0.3-0.7), be more conservative
    elif metric_based_score < 0.7:
        # Moderate indicators - reduce parkinsons probability moderately
        calibrated_prob = calibrated_prob * 0.7
    
    # Ensure calibrated probability is between 0 and 1
    calibrated_prob = max(0.0, min(1.0, calibrated_prob))
    
    # Calculate calibration factor (how much we adjusted)
    calibration_factor = calibrated_prob - model_probability_parkinsons
    
    # Determine confidence
    if abs(calibration_factor) > 0.2:
        confidence = "Medium"  # Significant calibration applied
    elif abs(calibration_factor) > 0.1:
        confidence = "High"
    else:
        confidence = "Very High"  # Little calibration needed
    
    return calibrated_prob, confidence, calibration_factor, feature_scores, weights

def calculate_xai_insights(feature_scores, weights, medication_taken, calibrated_prob):
    """
    Generate explainable AI insights based on feature scores and weights
    """
    # 1. Calculate weighted influence for each feature
    influences = []
    total_raw_score = sum(feature_scores[k] * weights[k] for k in feature_scores.keys()) or 0.001
    
    label_map = {
        'mean_hold_time': 'Hold Time (Avg)',
        'std_hold_time': 'Hold Variability',
        'mean_flight_time': 'Flight Time (Avg)',
        'std_flight_time': 'Flight Variability',
        'typing_speed_wpm': 'Typing Speed',
        'typing_accuracy': 'Typing Accuracy'
    }

    for feature, score in feature_scores.items():
        weight = weights.get(feature, 0)
        # Contribution relative to the total weighted score
        contribution = (score * weight) / total_raw_score
        influences.append({
            'key': feature,
            'label': label_map.get(feature, feature),
            'score': float(score),
            'contribution_pct': float(round(contribution * 100, 1))
        })

    # Sort by contribution descending
    influences.sort(key=lambda x: x['contribution_pct'], reverse=True)
    
    # Get top 3 features safely
    top_features = []
    for i in range(min(3, len(influences))):
        top_features.append(influences[i])

    # 2. Generate natural language summary
    summary_parts = []
    if calibrated_prob > 0.7:
        summary_base = "Risk significantly increased primarily due to "
    elif calibrated_prob > 0.4:
        summary_base = "Moderate risk indicators detected in "
    else:
        summary_base = "Low risk profile; performance driven by "

    # Map features to clinical descriptors
    descriptors = {
        'mean_hold_time': "prolonged key hold times",
        'std_hold_time': "increased finger-hold variability",
        'mean_flight_time': "delayed flight-time transitions",
        'std_flight_time': "unstable flight-time patterns",
        'typing_speed_wpm': "reduced motor speed",
        'typing_accuracy': "declining coordination (accuracy)"
    }

    top_reasons = []
    for f in top_features:
        f_score = float(f['score'])
        if f_score > 0.3: # Only mention if it's contributing meaningful "risk"
            f_key = str(f['key'])
            reason = descriptors.get(f_key, str(f['label']))
            top_reasons.append(reason)

    if not top_reasons:
        summary_text = "Bio-motor markers are within expected baseline ranges."
    else:
        if len(top_reasons) > 1:
            main_reasons = []
            for j in range(len(top_reasons) - 1):
                main_reasons.append(str(top_reasons[j]))
            last_reason = str(top_reasons[-1])
            reasons_str = ", ".join(main_reasons) + " and " + last_reason
        else:
            reasons_str = str(top_reasons[0])
        summary_text = str(summary_base) + reasons_str + "."

    # 3. Context Influence
    context_influence = []
    if medication_taken:
        context_influence.append({
            'factor': 'Medication',
            'effect': 'Normalization applied (Sensitivity increased)',
            'impact': 'Increased visibility of subtle motor signals'
        })
    
    return {
        'top_features': top_features,
        'summary': summary_text,
        'context_influence': context_influence,
        'all_influences': influences
    }

def get_final_prediction(metrics, model_prediction, model_prob_parkinsons, medication_taken=False):
    """
    Get the final calibrated prediction
    """
    calibrated_prob, confidence, calibration_factor, feature_scores, weights = calibrate_prediction(
        metrics, model_prob_parkinsons, medication_taken=medication_taken
    )
    
    # Calculate XAI insights
    xai_report = calculate_xai_insights(feature_scores, weights, medication_taken, calibrated_prob)
    
    # Final prediction (threshold at 0.5 after calibration)
    final_prediction = 1 if calibrated_prob >= 0.5 else 0
    
    return {
        'prediction': final_prediction,
        'probability_control': (1 - calibrated_prob) * 100,
        'probability_parkinsons': calibrated_prob * 100,
        'confidence': confidence,
        'calibration_factor': calibration_factor,
        'feature_scores': feature_scores,
        'model_probability_parkinsons': model_prob_parkinsons * 100,
        'calibrated_probability_parkinsons': calibrated_prob * 100,
        'medication_adjusted': medication_taken,
        'adjustment_label': "Medication Adjusted" if medication_taken else "Unadjusted (Baseline)",
        'xai_report': xai_report
    }

