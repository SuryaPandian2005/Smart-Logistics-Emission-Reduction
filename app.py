from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle

app = Flask(__name__)

# Load model
with open("carbon_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load dataset for reference
df = pd.read_csv("carbon_emission_dataset.csv")
df_encoded = pd.get_dummies(df, columns=['fuel_type', 'traffic_level', 'road_type'])
feature_columns = df_encoded.drop(columns=['emission_g_per_km']).columns.tolist()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        current_location = request.form.get("current_location")
        destination = request.form.get("destination")
        vehicle_type = request.form.get("vehicle_type")
        fuel_type = request.form.get("fuel_type")
        traffic_level = request.form.get("traffic_level")
        road_type = request.form.get("road_type")
        distance_km = float(request.form.get("distance_km"))
        load_tons = float(request.form.get("load_tons", 0))

        # Vehicle base specs
        vehicle_eff = {"Car": 15, "Bike": 40, "Truck": 5}
        engine_size = {"Car": 1500, "Bike": 150, "Truck": 4000}

        input_data = {
            "distance_km": [distance_km],
            "vehicle_weight_tons": [load_tons],
            "fuel_efficiency_kmpl": [vehicle_eff.get(vehicle_type, 10)],
            "engine_size_cc": [engine_size.get(vehicle_type, 1000)],
            "fuel_type": [fuel_type],
            "traffic_level": [traffic_level],
            "road_type": [road_type],
        }

        df_input = pd.DataFrame(input_data)
        df_input_encoded = pd.get_dummies(df_input)
        df_input_encoded = df_input_encoded.reindex(columns=feature_columns, fill_value=0)

        # Predict
        normal_emission = model.predict(df_input_encoded)[0]
        optimized_emission = normal_emission * 0.85
        saving = normal_emission - optimized_emission
        saving_percent = (saving / normal_emission) * 100

        routes = [
            "Main Highway Route",
            "Eco Corridor Route",
            "Suburban Low-Traffic Route",
        ]

        return jsonify({
            "current_location": current_location,
            "destination": destination,
            "vehicle_type": vehicle_type,
            "normal_emission": round(normal_emission, 2),
            "optimized_emission": round(optimized_emission, 2),
            "saving": round(saving, 2),
            "saving_percent": round(saving_percent, 2),
            "routes": routes,
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
