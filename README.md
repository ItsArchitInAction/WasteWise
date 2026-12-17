# WasteWise - Smart Food Waste Prediction

A web app that predicts expected food waste (in kg) from the number of meals prepared, the number of guests, and the food type. Built as an Engineering Product Design project.

## How it works

1. The user enters meals prepared, number of guests, and food type (Vegetarian / Mixed / Non-Vegetarian) on the Predict page.
2. The frontend sends the values as JSON to the Flask API (`POST /predict`).
3. The backend builds the feature vector, including two engineered features (the difference between meals and guests, and the ratio of that difference to meals), and runs a Random Forest Regressor.
4. The predicted waste in kg is returned and shown on the page.

## Tech stack

- **Frontend:** HTML, CSS, JavaScript, Tailwind (CDN)
- **Backend:** Python, Flask, Flask-CORS
- **ML:** scikit-learn (Random Forest Regressor), NumPy

## Project structure

```
WasteWise/
├── README.md
├── requirements.txt
├── backend/
│   ├── app.py          # Final Flask API + model (version used by the frontend)
│   └── archive/        # Earlier versions (app1-app7, temp.py, model.pkl) showing how the project evolved
└── frontend/
    ├── index.html      # Landing page
    ├── index2.html     # Prediction page
    └── style.css
```

## Run locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the backend:
   ```bash
   cd backend
   python app.py
   ```
   The API runs at `http://127.0.0.1:5000`.
3. Open `frontend/index.html` in a browser and click **Try Prediction** (or open `frontend/index2.html` directly).

## API

**POST** `/predict`

Request body:
```json
{ "meals": 150, "guests": 120, "foodType": 2 }
```
`foodType`: 1 = Vegetarian, 2 = Mixed, 3 = Non-Vegetarian

Response:
```json
{ "predicted_waste": 7.1234 }
```

## Model details

- **Features:** meals, guests, food type, difference (meals - guests), ratio (difference / meals)
- **Model:** `RandomForestRegressor` (150 trees, max depth 6, fixed random seed)
- **Post-processing rules:** waste is never negative, and if guests exceed meals the prediction is 0.

## Project evolution

The `backend/archive/` folder keeps earlier iterations:

- `temp.py`, `app1-app3`: Linear Regression prototypes with small hand-written data (app2 adds model saving with joblib and an R² accuracy endpoint).
- `app4`: switched to Random Forest and added the meals-guests difference feature and business rules.
- `app5-app7`: moved to generated training data and added the ratio feature. `app6.py` became the final `app.py`. Note that `app7.py` has a mismatch between training and prediction features and is kept only for history.

## Limitations

- The model is trained on **synthetic data** generated from an assumed formula, not on real canteen or event records. It demonstrates the full pipeline but its predictions should not be treated as real-world estimates.
- Food type is encoded as 1, 2, 3.
- The API URL in `index2.html` is set to `http://127.0.0.1:5000`, so the backend must run locally.

## Future improvements

- Train on real data and evaluate with a train/test split (MAE, R²)
- One-hot encode food type
- Input validation and error handling on the frontend
- Deploy the backend and frontend
