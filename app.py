
import os, joblib, numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
BASE = os.path.dirname(__file__)

model_duration  = joblib.load(os.path.join(BASE, "models/model_duration.pkl"))
model_delay     = joblib.load(os.path.join(BASE, "models/model_delay_days.pkl"))
model_clf       = joblib.load(os.path.join(BASE, "models/model_classifier.pkl"))
le              = joblib.load(os.path.join(BASE, "models/state_encoder.pkl"))
threshold       = joblib.load(os.path.join(BASE, "models/classifier_threshold.pkl"))

CARGO_COMPLEXITY = {
    "Electronics": 1.3, "Machinery": 1.4, "Chemicals": 1.5,
    "Perishables": 1.6, "Clothing": 1.0, "General": 1.0
}

def build_features(data):
    from datetime import datetime
    dt = datetime.fromisoformat(data["departure_datetime"])
    cargo_mult = CARGO_COMPLEXITY.get(data["cargo_type"], 1.0)
    features = np.array([[
        int(data["num_items"]),
        float(data["total_value"]) * cargo_mult,
        float(data["shipping_cost"]),
        int(data["num_suppliers"]),
        dt.hour, dt.weekday(), dt.month,
        1 if dt.weekday() >= 5 else 0,
        1 if dt.month in [11, 12] else 0,
        float(data["processing_time_hours"]),
        float(data["promised_days"]),
        15, 100
    ]])
    return features

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        X = build_features(data)
        duration   = float(model_duration.predict(X)[0])
        delay_days = float(model_delay.predict(X)[0])
        delay_prob = float(model_clf.predict_proba(X)[0][1])
        is_delayed = delay_prob >= threshold

        if delay_prob < 0.35:   risk = "Low"
        elif delay_prob < 0.60: risk = "Medium"
        else:                   risk = "High"

        if is_delayed:
            verdict = (f"This shipment is likely to be delayed by approximately "
                      f"{abs(delay_days):.1f} days. Risk level is {risk}. "
                      f"Consider notifying the recipient and reviewing customs documentation.")
        elif delay_days < 0:
            verdict = (f"This shipment is expected to arrive approximately "
                      f"{abs(delay_days):.1f} days ahead of schedule. Risk level is {risk}.")
        else:
            verdict = (f"This shipment is expected to arrive on time. "
                      f"Risk level is {risk}. No immediate action required.")

        return jsonify({
            "duration_days": round(duration, 1),
            "delay_days":    round(delay_days, 1),
            "delay_prob":    round(delay_prob * 100, 1),
            "risk":          risk,
            "verdict":       verdict,
            "is_delayed":    bool(is_delayed),
            "model":         "XGBoost + LSTM-Hybrid"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
