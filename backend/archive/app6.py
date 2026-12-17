from flask import Flask, request, jsonify
import random
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -------------------------------
# Generate Better Training Data
# Features: [meals, guests, foodType, difference, ratio]
# -------------------------------
X = []
y = []

random.seed(42)  # for consistent results

for _ in range(300):
    meals = random.randint(50, 300)
    guests = random.randint(30, 320)
    food_type = random.randint(1, 3)

    difference = meals - guests
    ratio = difference / meals if meals > 0 else 0

    # Improved waste logic (scale-aware)
    waste = (difference * 0.05) + (ratio * 20) + (food_type * 1.5)

    # Add slight randomness
    waste += random.uniform(-0.5, 0.5)

    # No negative waste
    waste = max(0, waste)

    # If guests > meals → no waste
    if guests > meals:
        waste = 0

    X.append([meals, guests, food_type, difference, ratio])
    y.append(waste)

X = np.array(X)
y = np.array(y)

# -------------------------------
# Model
# -------------------------------
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=6,
    random_state=42
)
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
        ratio = difference / meals if meals > 0 else 0

        input_data = np.array([[meals, guests, food_type, difference, ratio]])

        prediction = model.predict(input_data)
        prediction_value = float(prediction[0])

        # -------------------------------
        # Business Logic Fixes
        # -------------------------------
        prediction_value = max(0, prediction_value)

        if guests > meals:
            prediction_value = 0
        elif abs(meals - guests) <= 2:
            prediction_value = min(prediction_value, 1)

        return jsonify({
            "predicted_waste": float(f"{prediction_value:.4f}")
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