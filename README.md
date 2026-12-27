# Used Car Price Predictor

A beginner machine-learning project that estimates the selling price of a used car. It includes a trained scikit-learn model and a Streamlit web interface.

> **Project note:** This is an academic/learning project. The supplied CSV contains only 25 records, so its predictions should not be treated as reliable market valuations.

## Demo features

- Predict an estimated selling price in ₹ lakhs.
- Enter year, current showroom price, kilometres driven, fuel type, seller type, transmission, and previous-owner count.
- Uses a Linear Regression model trained with scikit-learn.
- Streamlit interface for interactive predictions.

## Tech stack

- Python
- Pandas
- NumPy
- scikit-learn
- Streamlit

## Repository files

| File | Purpose |
|---|---|
| `app.py` | Streamlit prediction interface |
| `car_price_predictor.py` | Model training and evaluation |
| `car_data.csv` | Dataset used for training |
| `car_price_model.pkl` | Serialized trained model |
| `requirements.txt` | Python dependencies |

## Run locally

### 1. Clone this repository

```bash
git clone https://github.com/Ashugujjar3/Car_Price_Predictor.git
cd Car_Price_Predictor
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the web app

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Retrain the model

To train the model again using the CSV:

```bash
python car_price_predictor.py
```

This script evaluates the model on a held-out test split and saves `car_price_model.pkl`.

## Model inputs

The model uses:

- Year
- Present showroom price
- Kilometres driven
- Fuel type
- Seller type
- Transmission
- Previous-owner code
- Derived car age

The app maps First owner to `0` and Second owner to `1`, matching the values in the supplied CSV. Other owner categories are not exposed because they are not represented in this dataset.

## Limitations

- The dataset contains only 25 records; model performance may not generalize.
- The model is a simple Linear Regression baseline.
- Predictions depend on the quality and range of the training data.
- A larger, more representative dataset and cross-validation are needed before making real-world claims about accuracy.

## Future improvements

- Collect a larger and more representative dataset.
- Add cross-validation and compare multiple regression models.
- Add error analysis and visualizations.
- Deploy the Streamlit app after validating the model.

## Author

**Ashu** — [GitHub](https://github.com/Ashugujjar3)
