
import os, joblib, numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load models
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

    cargo_mult  = CARGO_COMPLEXITY.get(data["cargo_type"], 1.0)
    num_items   = int(data["num_items"])
    total_price = float(data["total_value"])
    freight     = float(data["shipping_cost"])
    suppliers   = int(data["num_suppliers"])
    proc_hours  = float(data["processing_time_hours"])
    est_window  = float(data["promised_days"])

    # Encode state (use median if unknown)
    try:
        state_enc = int(le.transform(["SP"])[0])
    except:
        state_enc = 15

    features = np.array([[
        num_items,
        total_price * cargo_mult,
        freight,
        suppliers,
        dt.hour,
        dt.weekday(),
        dt.month,
        1 if dt.weekday() >= 5 else 0,
        1 if dt.month in [11, 12] else 0,
        proc_hours,
        est_window,
        state_enc,
        100  # zip prefix placeholder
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
        duration     = float(model_duration.predict(X)[0])
        delay_days   = float(model_delay.predict(X)[0])
        delay_prob   = float(model_clf.predict_proba(X)[0][1])
        is_delayed   = delay_prob >= threshold

        if delay_prob < 0.35:
            risk = "Low"
        elif delay_prob < 0.60:
            risk = "Medium"
        else:
            risk = "High"

        if is_delayed:
            verdict = (f"This shipment is likely to be delayed by approximately "
                      f"{abs(delay_days):.1f} days. Risk level is {risk}.")
        else:
            if delay_days < 0:
                verdict = (f"This shipment is expected to arrive approximately "
                          f"{abs(delay_days):.1f} days early. Risk level is {risk}.")
            else:
                verdict = f"This shipment is expected to arrive on time. Risk level is {risk}."

        return jsonify({
            "duration_days": round(duration, 1),
            "delay_days":    round(delay_days, 1),
            "delay_prob":    round(delay_prob * 100, 1),
            "risk":          risk,
            "verdict":       verdict,
            "is_delayed":    bool(is_delayed)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
