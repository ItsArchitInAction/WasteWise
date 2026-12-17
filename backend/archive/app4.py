from flask import Flask, request, jsonify
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -------------------------------
# Improved Training Data
# [meals, guests, foodType, difference]
# difference = meals - guests
# -------------------------------
X = np.array([
    [100, 90, 1, 10],
    [100, 100, 1, 0],
    [100, 110, 1, -10],
    [150, 130, 2, 20],
    [150, 150, 2, 0],
    [150, 170, 2, -20],
    [200, 160, 3, 40],
    [200, 200, 3, 0],
    [200, 220, 3, -20],
    [120, 110, 1, 10],
    [180, 150, 2, 30],
    [180, 180, 2, 0],
    [180, 200, 2, -20]
])

# Waste in kg (realistic pattern)
y = np.array([
    5, 1, 0,
    8, 2, 0,
    15, 3, 0,
    3, 10, 2, 0
])

# -------------------------------
# Better Model (Random Forest)
# -------------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)


# -------------------------------
# Prediction API
# -------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        meals = float(data['meals'])
        guests = float(data['guests'])
        food_type = float(data['foodType'])

        # Feature engineering
        difference = meals - guests

        input_data = np.array([[meals, guests, food_type, difference]])

        prediction = model.predict(input_data)
        prediction_value = float(prediction[0])

        # -------------------------------
        # Business Logic Fixes
        # -------------------------------

        # Rule 1: No negative waste
        prediction_value = max(0, prediction_value)

        # Rule 2: If guests >= meals → no waste
        if guests >= meals:
            prediction_value = 0

        return jsonify({
            "predicted_waste": round(prediction_value, 4)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


# -------------------------------
# Run Server
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)