from flask import Flask, request, jsonify
import numpy as np
from sklearn.linear_model import LinearRegression
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allow frontend requests

# Sample training data:
# [meals, guests, foodType]
X = np.array([
    [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
     [100, 90, 1],
    [150, 130, 2],
    [200, 160, 3],
    [120, 110, 1],
    [180, 150, 2],
])

# Waste in kg
y = np.array([5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10,5, 8, 15, 3, 10])

model = LinearRegression()
model.fit(X, y)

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



if __name__ == '__main__':
    app.run(debug=True)