
import numpy as np
from datetime import datetime, timedelta

def test_prediction():
    # Simulate 3 assessments in a short timeframe (e.g., 5 minutes apart)
    # with increasing risk scores: 20%, 25%, 30%
    now = datetime.utcnow()
    assessments = [
        {'timestamp': now - timedelta(minutes=10), 'model_probability_score': 20.0},
        {'timestamp': now - timedelta(minutes=5), 'model_probability_score': 25.0},
        {'timestamp': now, 'model_probability_score': 30.0}
    ]
    
    print(f"Assessments: {[a['model_probability_score'] for a in assessments]}")
    print(f"Time span: {(assessments[-1]['timestamp'] - assessments[0]['timestamp']).total_seconds() / 60} minutes")

    # Prepare X (days since first assessment) and Y (probability score)
    first_date = assessments[0]['timestamp']
    x_days = []
    y_scores = []
    
    for a in assessments:
        delta = a['timestamp'] - first_date
        x_days.append(delta.total_seconds() / (24 * 3600)) # in days
        y_scores.append(a.get('model_probability_score', 0))

    # Perform Linear Regression (y = mx + c)
    m, c = np.polyfit(x_days, y_scores, 1)
    
    # Current status (today)
    days_from_start_to_today = (datetime.utcnow() - first_date).total_seconds() / (24 * 3600)
    
    print(f"Slope (m): {m} per day")
    print(f"Intercept (c): {c}")

    # --- FIX LOGIC SIMULATION ---
    time_span_days = x_days[-1] - x_days[0]
    print(f"Time Span (Days): {time_span_days}")
    
    if time_span_days < 7:
        print(">>> Triggering Short-Term Data Logic (Span < 7 days)")
        # Determine direction from raw slope
        direction = 1.0 if m > 0 else -1.0
        
        # Allow max 20% change per year (conservative estimate)
        annual_cap = 20.0
        max_daily_slope = annual_cap / 365.0
        
        # Clamp slope
        m_safe = direction * min(abs(m), max_daily_slope)
        
        # Recalculate c
        x_bar = sum(x_days) / len(x_days)
        y_bar = sum(y_scores) / len(y_scores)
        c = y_bar - m_safe * x_bar
        
        m = m_safe
        trend = "increasing" if m > 0.001 else "decreasing" if m < -0.001 else "stable"
        print(f"   -> Slope clamped to {m_safe:.4f}/day (max {max_daily_slope:.4f})")
    else:
        trend = "increasing" if m > 0.01 else "decreasing" if m < -0.01 else "stable"
    # -----------------------------

    # Projections
    projections = {}
    
    # Specific projection points for dashboard cards
    for label, delta_days in [('3m', 90), ('6m', 180), ('1y', 365)]:
        target_days = days_from_start_to_today + delta_days
        pred_y = m * target_days + c
        # Using np.round to satisfy linter type checking
        projections[label] = float(np.round(max(0.0, min(100.0, float(pred_y))), 1))
        print(f"{label} Projection (Day {target_days:.2f}): Raw {pred_y:.2f}% -> Capped {projections[label]}%")

    return projections

if __name__ == "__main__":
    test_prediction()
