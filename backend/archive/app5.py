from flask import Flask, request, jsonify
import random
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


X = []
y = []
# -------------------------------
# Improved Training Data
# [meals, guests, foodType, difference]
# difference = meals - guests
# -------------------------------
for _ in range(200):
    meals = random.randint(100, 300)
    guests = random.randint(80, 320)
    food_type = random.randint(1, 3)

    difference = meals - guests

    waste = max(0, difference * 0.1 + food_type * 2 + random.uniform(-1, 1))

    X.append([meals, guests, food_type, difference])
    y.append(waste)

X = np.array(X)
y = np.array(y)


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
        if guests >= meals or guests< 0:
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