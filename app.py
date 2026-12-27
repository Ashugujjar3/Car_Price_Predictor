from datetime import date
from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


# Keep the model file beside this app.py file.
MODEL_PATH = Path(__file__).with_name("car_price_model.pkl")


@st.cache_resource
def load_model():
    """Load the already-trained scikit-learn model once per app session."""
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

st.title("🚗 Used Car Price Predictor")
st.write(
    "Estimate a used car's selling price using the project's trained "
    "Linear Regression model."
)
st.caption("Academic portfolio project — predictions are estimates, not market quotes.")

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Keep `car_price_model.pkl` in the same folder "
        "as `app.py`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

# These are the values actually represented in the supplied training CSV.
with st.form("prediction_form"):
    st.subheader("Car details")

    col1, col2 = st.columns(2)
    with col1:
        year = st.number_input(
            "Year of purchase",
            min_value=2000,
            max_value=date.today().year,
            value=2017,
            step=1,
        )
        present_price = st.number_input(
            "Present showroom price (₹ lakhs)",
            min_value=0.1,
            max_value=500.0,
            value=8.0,
            step=0.1,
        )
        km_driven = st.number_input(
            "Kilometres driven",
            min_value=0,
            max_value=1_000_000,
            value=30_000,
            step=1_000,
        )

    with col2:
        fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
        seller = st.selectbox("Seller type", ["Dealer", "Individual"])
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        owner_label = st.selectbox(
            "Previous owners",
            ["First owner", "Second owner"],
            help=(
                "The supplied training dataset contains owner codes 0 and 1 only. "
                "Third-owner predictions are not offered because that case is "
                "not represented in this dataset."
            ),
        )

    submitted = st.form_submit_button("Predict selling price", type="primary")

if submitted:
    # The training script uses 0 for first owner and 1 for second owner.
    owner_code = 0 if owner_label == "First owner" else 1

    input_data = pd.DataFrame(
        {
            "Year": [int(year)],
            "Present_Price": [float(present_price)],
            "Kms_Driven": [int(km_driven)],
            "Fuel_Type": [fuel],
            "Seller_Type": [seller],
            "Transmission": [transmission],
            "Owner": [owner_code],
        }
    )

    # Match the feature engineering used in car_price_predictor.py.
    input_data["Car_Age"] = date.today().year - input_data["Year"]
    input_data = pd.get_dummies(input_data, drop_first=True)

    # Preserve the exact feature order and names used when the model was trained.
    model_columns = getattr(model, "feature_names_in_", None)
    if model_columns is None:
        st.error(
            "This model file does not contain feature names. "
            "Please retrain the model with the current training script."
        )
        st.stop()

    input_data = input_data.reindex(columns=model_columns, fill_value=0)

    try:
        prediction = float(model.predict(input_data)[0])
        if prediction < 0:
            st.warning(
                f"The model returned a negative estimate (₹{prediction:.2f} lakhs). "
                "This input may be outside the training data range."
            )
        else:
            st.success(f"Estimated selling price: ₹{prediction:.2f} lakhs")
        st.caption(
            "The model was trained on a small dataset. Treat this result as a "
            "learning demonstration, not a guaranteed valuation."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
