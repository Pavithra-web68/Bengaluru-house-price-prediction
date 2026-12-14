
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.joblib"


# --------------------------------------------------
# 2. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Bengaluru House Price Prediction",
    page_icon="🏠",
    layout="centered",
)


# --------------------------------------------------
# 3. Load the trained machine learning model
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# 4. Application heading
# --------------------------------------------------

st.title("🏠 Bengaluru House Price Prediction")

st.write(
    "Estimate the price of a house in Bengaluru "
    "using a Machine Learning model."
)

st.caption(
    "Enter the property details below to get an estimated price."
)


# --------------------------------------------------
# 5. Load model bundle
# --------------------------------------------------

try:
    bundle = load_model()

except Exception as error:
    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()


if bundle is None:
    st.error(
        "Trained model not found. "
        "Please run train_house_price_model.py first."
    )
    st.stop()


model = bundle["model"]
locations = bundle["locations"]
area_types = bundle["area_types"]


# --------------------------------------------------
# 6. User input section
# --------------------------------------------------

st.subheader("Enter House Details")

with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:

        location = st.selectbox(
            "Location",
            locations,
        )

        bhk = st.number_input(
            "Bedrooms (BHK)",
            min_value=1,
            max_value=20,
            value=2,
            step=1,
        )

    with col2:

        area_type = st.selectbox(
            "Area Type",
            area_types,
        )

        bath = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=20,
            value=2,
            step=1,
        )

    total_sqft = st.number_input(
        "Total Area (Square Feet)",
        min_value=100,
        max_value=100000,
        value=1200,
        step=50,
    )

    predict_button = st.button(
        "Predict House Price",
        use_container_width=True,
        type="primary",
    )


# --------------------------------------------------
# 7. Prediction section
# --------------------------------------------------

if predict_button:

    input_data = pd.DataFrame([{
        "location": location,
        "area_type": area_type,
        "total_sqft": float(total_sqft),
        "bath": float(bath),
        "bhk": float(bhk),
    }])

    try:

        predicted_price = float(
            model.predict(input_data)[0]
        )

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            label="Estimated House Price",
            value=f"₹{predicted_price:,.2f} Lakhs",
        )

        st.success("Prediction generated successfully!")

        st.caption(
            "Note: This is an educational machine learning "
            "estimate, not a guaranteed market price."
        )

    except Exception as error:

        st.error("Something went wrong while predicting.")

        st.exception(error)


# --------------------------------------------------
# 8. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Built using Python, Pandas, Scikit-learn, "
    "Random Forest Regression and Streamlit."
)
