from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model.pkl"

# Sample training data
X = np.array([
    [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2]
])

y = np.array([5, 8, 15, 3, 10])

# Load or Train Model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

# -------------------
# Prediction API
# -------------------
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    meals = float(data['meals'])
    guests = float(data['guests'])
    food_type = float(data['foodType'])

    input_data = np.array([[meals, guests, food_type]])
    prediction = model.predict(input_data)

    return jsonify({
        "predicted_waste": round(float(prediction[0]), 2)
    })

# -------------------
# Accuracy API
# -------------------
@app.route('/accuracy', methods=['GET'])
def accuracy():
    predictions = model.predict(X)
    score = r2_score(y, predictions)

    return jsonify({
        "r2_score": round(score, 4)
    })

if __name__ == '__main__':
    app.run(debug=True)