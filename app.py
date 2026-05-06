
import os, joblib, numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model

app = Flask(__name__)

BASE = os.path.dirname(__file__)

# Load all models
model_duration  = joblib.load(os.path.join(BASE, "models/model_duration.pkl"))
model_delay     = joblib.load(os.path.join(BASE, "models/model_delay_days.pkl"))
model_clf       = joblib.load(os.path.join(BASE, "models/model_classifier.pkl"))
model_hybrid    = joblib.load(os.path.join(BASE, "models/model_hybrid.pkl"))
le              = joblib.load(os.path.join(BASE, "models/state_encoder.pkl"))
scaler          = joblib.load(os.path.join(BASE, "models/scaler.pkl"))
threshold       = joblib.load(os.path.join(BASE, "models/classifier_threshold.pkl"))
lstm_model      = load_model(os.path.join(BASE, "models/lstm_model.h5"))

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
        dt.hour,
        dt.weekday(),
        dt.month,
        1 if dt.weekday() >= 5 else 0,
        1 if dt.month in [11, 12] else 0,
        float(data["processing_time_hours"]),
        float(data["promised_days"]),
        15,   # state_enc placeholder
        100   # zip prefix placeholder
    ]])
    return features

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    try:
        X_raw = build_features(data)

        # Standard XGBoost predictions
        duration   = float(model_duration.predict(X_raw)[0])
        delay_days = float(model_delay.predict(X_raw)[0])
        delay_prob = float(model_clf.predict_proba(X_raw)[0][1])
        is_delayed = delay_prob >= threshold

        # Hybrid LSTM+XGBoost prediction
        X_scaled = scaler.transform(X_raw)
        X_lstm   = X_scaled.reshape((1, 1, X_scaled.shape[1]))
        lstm_pred = float(lstm_model.predict(X_lstm, verbose=0)[0][0])
        X_hybrid  = np.column_stack([X_scaled, [[lstm_pred]]])
        hybrid_duration = float(model_hybrid.predict(X_hybrid)[0])

        # Use hybrid as primary duration estimate
        final_duration = round((duration + hybrid_duration) / 2, 1)

        if delay_prob < 0.35:
            risk = "Low"
        elif delay_prob < 0.60:
            risk = "Medium"
        else:
            risk = "High"

        if is_delayed:
            verdict = (f"This shipment is likely to be delayed by approximately "
                      f"{abs(delay_days):.1f} days. Risk level is {risk}. "
                      f"Consider notifying the recipient and reviewing customs documentation.")
        else:
            if delay_days < 0:
                verdict = (f"This shipment is expected to arrive approximately "
                          f"{abs(delay_days):.1f} days ahead of schedule. Risk level is {risk}.")
            else:
                verdict = (f"This shipment is expected to arrive on time. "
                          f"Risk level is {risk}. No immediate action required.")

        return jsonify({
            "duration_days": final_duration,
            "delay_days":    round(delay_days, 1),
            "delay_prob":    round(delay_prob * 100, 1),
            "risk":          risk,
            "verdict":       verdict,
            "is_delayed":    bool(is_delayed),
            "model":         "Hybrid LSTM+XGBoost"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
