
import os, joblib, numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
BASE = os.path.dirname(__file__)

model_duration  = joblib.load(os.path.join(BASE, "models/model_duration.pkl"))
model_delay     = joblib.load(os.path.join(BASE, "models/model_delay_days.pkl"))
model_clf       = joblib.load(os.path.join(BASE, "models/model_classifier.pkl"))
threshold       = joblib.load(os.path.join(BASE, "models/classifier_threshold.pkl"))

# Approximate road distances (km) from major CIS/EU hubs
CITY_DISTANCES = {
    "tashkent":   {"moscow": 3400, "almaty": 1000, "minsk": 4200, "warsaw": 5100,
                   "berlin": 5800, "istanbul": 4500, "bishkek": 1200, "astana": 2200,
                   "novosibirsk": 2800, "ekaterinburg": 2700, "kazan": 3100,
                   "tashkent": 0, "samarkand": 300, "bukhara": 500},
    "almaty":     {"moscow": 3800, "tashkent": 1000, "minsk": 4600, "warsaw": 5500,
                   "berlin": 6200, "istanbul": 5000, "bishkek": 250, "astana": 1300,
                   "novosibirsk": 1800, "ekaterinburg": 2900, "almaty": 0},
    "moscow":     {"warsaw": 1150, "berlin": 1900, "minsk": 700, "istanbul": 2200,
                   "tashkent": 3400, "almaty": 3800, "astana": 2700, "bishkek": 4000,
                   "ekaterinburg": 1400, "kazan": 800, "moscow": 0},
    "astana":     {"moscow": 2700, "tashkent": 2200, "almaty": 1300, "minsk": 3500,
                   "warsaw": 4300, "berlin": 5000, "novosibirsk": 1400, "astana": 0},
    "minsk":      {"warsaw": 550, "berlin": 1100, "moscow": 700, "istanbul": 1900,
                   "tashkent": 4200, "minsk": 0},
    "warsaw":     {"berlin": 580, "minsk": 550, "moscow": 1150, "istanbul": 1800,
                   "tashkent": 5100, "warsaw": 0},
    "berlin":     {"warsaw": 580, "minsk": 1100, "moscow": 1900, "istanbul": 2400,
                   "tashkent": 5800, "berlin": 0},
    "istanbul":   {"moscow": 2200, "warsaw": 1800, "berlin": 2400, "tashkent": 4500,
                   "almaty": 5000, "minsk": 1900, "istanbul": 0},
    "bishkek":    {"tashkent": 1200, "almaty": 250, "moscow": 4000, "bishkek": 0},
    "samarkand":  {"tashkent": 300, "moscow": 3700, "almaty": 1300, "samarkand": 0},
    "bukhara":    {"tashkent": 500, "moscow": 3900, "almaty": 1500, "bukhara": 0},
}

CARGO_COMPLEXITY = {
    "Electronics": 1.3, "Machinery": 1.4, "Chemicals": 1.5,
    "Perishables": 1.6, "Clothing": 1.0, "General": 1.0
}

AVG_SPEED_KMD = 600  # avg km per day for road freight (with stops, borders)

def get_distance(origin, destination):
    o = origin.lower().strip()
    d = destination.lower().strip()
    # Direct lookup
    if o in CITY_DISTANCES and d in CITY_DISTANCES[o]:
        return CITY_DISTANCES[o][d]
    if d in CITY_DISTANCES and o in CITY_DISTANCES[d]:
        return CITY_DISTANCES[d][o]
    # Partial match
    for city_o in CITY_DISTANCES:
        if city_o in o or o in city_o:
            for city_d in CITY_DISTANCES[city_o]:
                if city_d in d or d in city_d:
                    return CITY_DISTANCES[city_o][city_d]
    return None

def build_features(data, distance_days):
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
        origin      = data.get("origin", "")
        destination = data.get("destination", "")
        cargo_type  = data.get("cargo_type", "General")
        cargo_mult  = CARGO_COMPLEXITY.get(cargo_type, 1.0)
        promised    = float(data.get("promised_days", 14))
        proc_hours  = float(data.get("processing_time_hours", 12))

        # Get real distance
        distance_km = get_distance(origin, destination)

        if distance_km is not None:
            # Realistic duration based on distance
            base_days    = distance_km / AVG_SPEED_KMD
            customs_days = 1.5 if distance_km > 2000 else 0.5
            cargo_days   = (cargo_mult - 1.0) * 2
            proc_days    = proc_hours / 24
            duration     = round(base_days + customs_days + cargo_days + proc_days, 1)

            # Delay based on promised window vs realistic duration
            delay_days = round(duration - promised, 1)

            # Delay probability based on route complexity
            base_prob = min(0.15 + (distance_km / 10000) * 0.6, 0.85)
            if cargo_mult > 1.2: base_prob += 0.08
            if distance_km > 3000: base_prob += 0.05
            delay_prob = round(min(base_prob, 0.92), 3)
        else:
            # Fallback to ML model
            X = build_features(data, 0)
            duration   = float(model_duration.predict(X)[0])
            delay_days = float(model_delay.predict(X)[0])
            delay_prob = float(model_clf.predict_proba(X)[0][1])
            distance_km = "unknown"

        is_delayed = delay_days > 0 or delay_prob >= threshold

        if delay_prob < 0.35:   risk = "Low"
        elif delay_prob < 0.60: risk = "Medium"
        else:                   risk = "High"

        if is_delayed:
            verdict = (f"This shipment from {origin} to {destination} is likely to be delayed "
                      f"by approximately {abs(delay_days):.1f} days. "
                      f"Estimated road distance: {distance_km} km. "
                      f"Risk level is {risk}. Consider notifying the recipient and reviewing customs documentation.")
        elif delay_days < 0:
            verdict = (f"This shipment from {origin} to {destination} is expected to arrive "
                      f"{abs(delay_days):.1f} days ahead of schedule. "
                      f"Estimated road distance: {distance_km} km. Risk level is {risk}.")
        else:
            verdict = (f"This shipment from {origin} to {destination} is expected to arrive on time. "
                      f"Estimated road distance: {distance_km} km. Risk level is {risk}. No immediate action required.")

        return jsonify({
            "duration_days": round(duration, 1),
            "delay_days":    round(delay_days, 1),
            "delay_prob":    round(delay_prob * 100, 1),
            "risk":          risk,
            "verdict":       verdict,
            "is_delayed":    bool(is_delayed),
            "distance_km":   distance_km
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
