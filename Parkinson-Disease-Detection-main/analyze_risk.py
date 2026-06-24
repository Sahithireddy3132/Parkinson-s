import os
import sys
import numpy as np
from datetime import datetime, timedelta
from app import app, init_db, get_db
from bson import ObjectId

# Redirect stdout to a file
sys.stdout = open('analysis_output.txt', 'w', encoding='utf-8')

def analyze_user_risks():
    with app.app_context():
        init_db()
        db = get_db()
        
        # Find a user with assessments
        # We'll look for the user with the MOST assessments to ensure good data
        print("Finding user with most assessments...")
        
        pipeline = [
            {"$group": {"_id": "$user_id", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 1}
        ]
        
        agg = list(db.assessments.aggregate(pipeline))
        
        if not agg:
            print("No assessments found in the database.")
            return

        user_id = agg[0]['_id']
        count = agg[0]['count']
        
        user = db.users.find_one({"_id": user_id})
        username = user['username'] if user else "Unknown"
        
        print(f"\nAnalyzing data for user: {username} (ID: {user_id})")
        print(f"Total Assessments: {count}")
        
        # Fetch assessments
        assessments = list(db.assessments.find({"user_id": user_id}).sort("timestamp", 1))
        
        if not assessments:
            print("Error: Assessments not found (details missing).")
            return
            
        # --- 1. Current Metrics (Latest Assessment) ---
        latest = assessments[-1]
        print("\n" + "="*50)
        print("LATEST KEYSTROKE METRICS")
        print("="*50)
        print(f"Date: {latest.get('timestamp')}")
        print(f"Typing Speed:     {latest.get('typing_speed_wpm', 0):.1f} WPM")
        print(f"Typing Accuracy:  {latest.get('typing_accuracy', 0):.1f} %")
        print(f"Mean Hold Time:   {latest.get('mean_hold_time', 0):.1f} ms")
        print(f"Mean Flight Time: {latest.get('mean_flight_time', 0):.1f} ms")
        
        # --- 2. Multi-Condition Risk Dashboard ---
        print("\n" + "="*50)
        print("MULTI-CONDITION RISK DASHBOARD")
        print("="*50)
        
        # Logic copied/adapted from app.py get_multi_risk
        
        # 1. Parkinson's Risk (Existing Logic)
        pd_risk = latest.get('model_probability_score', 0)
        
        # 2. Essential Tremor (ET)
        # Based on "High-frequency tremor-like fluctuations" (STDs relative to means)
        mean_ht = latest.get('mean_hold_time', 0) or 0
        std_ht = latest.get('std_hold_time', 0)
        mean_ft = latest.get('mean_flight_time', 0) or 0
        std_ft = latest.get('std_flight_time', 0)
         
        print("\n--- DEBUG: ET Risk Factors ---")
        print(f"Mean Hold Time (mean_ht): {mean_ht}")
        print(f"Std Hold Time (std_ht): {std_ht}")
        print(f"Mean Flight Time (mean_ft): {mean_ft}")
        print(f"Std Flight Time (std_ft): {std_ft}")

        # Avoid division by zero
        ht_var_ratio = std_ht / mean_ht if mean_ht > 0 else 0
        ft_var_ratio = std_ft / mean_ft if mean_ft > 0 else 0
            
        print(f"HT Var Ratio: {ht_var_ratio:.4f}")
        print(f"FT Var Ratio: {ft_var_ratio:.4f}")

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
        
        print("\n--- DEBUG: CD Risk Factors ---")
        print(f"Delay Factor (mean_ht / 300 * 50): {delay_factor:.2f}")
        
        if len(assessments) >= 3:
            speeds = [a.get('typing_speed_wpm', 0) for a in assessments]
            speed_std = np.std(speeds)
            speed_mean = np.mean(speeds)
            
            if speed_mean > 0:
                cv = speed_std / speed_mean
                # Cap variability contribution to avoid 100% saturation from short tests
                long_var_factor = min(40, cv * 50) 
            
            print(f"Speeds List (last 10): {speeds[-10:]}")
            print(f"Speed Mean: {speed_mean:.2f}")
            print(f"Speed Std: {speed_std:.2f}")
            print(f"Long Var Factor: {long_var_factor:.2f}")
            
        # Weighted mix: 30% PD risk, 70% Cognitive features
        cd_score = delay_factor + long_var_factor
        cd_risk_raw = (pd_risk * 0.3) + (cd_score * 0.7)
        
        cd_risk = float(np.clip(cd_risk_raw, 0, 100))
        
        print(f"Parkinson's Disease Risk: {pd_risk:.1f}%")
        print(f"Essential Tremor Risk:    {et_risk:.1f}%")
        print(f"Cognitive Decline Risk:   {cd_risk:.1f}%")
        
        # --- 3. Predictive Forecasting Layer ---
        print("\n" + "="*50)
        print("PREDICTIVE FORECASTING LAYER")
        print("="*50)
        
        if len(assessments) < 3:
            print("Insufficient data for forecasting (need at least 3 assessments).")
            return

        # Prepare Data
        first_date = assessments[0]['timestamp']
        # Handle string timestamps if necessary (though pymongo usually returns datetime)
        if isinstance(first_date, str):
             first_date = datetime.fromisoformat(first_date.replace('Z', '+00:00'))

        x_days = []
        y_scores = []
        
        for a in assessments:
            ts = a['timestamp']
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace('Z', '+00:00'))
            
            delta = ts - first_date
            x_days.append(delta.total_seconds() / (24 * 3600))
            y_scores.append(a.get('model_probability_score', 0))
            
        # Linear Regression
        m, c = np.polyfit(x_days, y_scores, 1)
        
        # Current status
        current_date_fake = datetime.utcnow() # In real app uses current time
        # For consistency with the app, let's use the real current time
        days_from_start_to_today = (datetime.utcnow() - first_date).total_seconds() / (24 * 3600)

         # Check for sufficient longitudinal data span (logic from app.py)
        time_span_days = x_days[-1] - x_days[0]
        trend_note = ""
        
        if time_span_days < 7:
            trend_note = "(Note: Short-term data detected. Capping trend slope.)"
            direction = 1.0 if m > 0 else -1.0
            annual_cap = 20.0
            max_daily_slope = annual_cap / 365.0
            m_safe = direction * min(abs(m), max_daily_slope)
            
            # Recalc intercept
            x_bar = sum(x_days) / len(x_days)
            y_bar = sum(y_scores) / len(y_scores)
            c = y_bar - m_safe * x_bar
            m = m_safe

        trend = "increasing" if m > 0.001 else "decreasing" if m < -0.001 else "stable"
        
        print(f"Trend: {trend.upper()} {trend_note}")
        print(f"Slope: {m:.5f} risk points/day")
        
        print("\nProjections:")
        for label, delta_days in [('3 Months', 90), ('6 Months', 180), ('1 Year', 365)]:
            target_days = days_from_start_to_today + delta_days
            pred_y = m * target_days + c
            pred_val = float(np.round(max(0.0, min(100.0, float(pred_y))), 1))
            print(f"  - {label}: {pred_val}% Risk")

if __name__ == "__main__":
    analyze_user_risks()
