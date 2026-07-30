import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Multi-Model ML Application", page_icon="🤖", layout="wide"
)

st.title("🤖 Multi-Model Machine Learning Web App")
st.write(
    "Choose a problem type, select an algorithm, input parameter values, and receive real-time predictions."
)

# ---------------------------------------------------------------------
# Sidebar Controls: Problem Type & Algorithm Selection
# ---------------------------------------------------------------------
st.sidebar.header("1. Select Problem Type")
problem_type = st.sidebar.radio(
    "Choose Problem Type", ["Classification (Wine)", "Regression (Housing)"]
)

# ---------------------------------------------------------------------
# TASK 1: CLASSIFICATION
# ---------------------------------------------------------------------
if problem_type == "Classification (Wine)":
    st.header("🍷 Wine Quality Classification")

    st.sidebar.header("2. Select Algorithm")
    model_choice = st.sidebar.selectbox(
        "Choose Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "Support Vector Machine (SVM)",
            "K-Nearest Neighbors (KNN)",
            "Naive Bayes",
        ],
    )

    # Load Model & Feature Artifacts
    try:
        scaler = joblib.load("wine_scaler.joblib")
        feature_cols = joblib.load("wine_feature_columns.joblib")
        model = joblib.load("best_classification_model.joblib")
    except Exception as e:
        st.error(
            f"Error loading classification model files. Please verify `.joblib` files exist in the same directory! Details: {e}"
        )
        st.stop()

    st.subheader("Enter Input Feature Values:")

    # Generate input inputs across 3 visual columns
    input_data = {}
    cols = st.columns(3)
    for idx, feature in enumerate(feature_cols):
        col = cols[idx % 3]
        default_val = 700.0 if "proline" in feature.lower() else 10.0
        input_data[feature] = col.number_input(
            label=feature, value=default_val, key=f"clf_{feature}"
        )

    # Prediction Action
    if st.button("Predict Wine Class"):
        input_df = pd.DataFrame([input_data])

        # Apply feature scaling
        if model_choice != "Decision Tree":
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]
        else:
            prediction = model.predict(input_df)[0]

        st.success(f"🎯 **Predicted Wine Class:** Class {prediction}")

# ---------------------------------------------------------------------
# TASK 2: REGRESSION
# ---------------------------------------------------------------------
else:
    st.header("🏠 California Housing Value Regression")

    st.sidebar.header("2. Select Algorithm")
    model_choice = st.sidebar.selectbox(
        "Choose Model",
        [
            "K-Nearest Neighbors (KNN)",
            "Linear Regression",
            "Decision Tree Regressor",
            "Support Vector Regressor (SVR)",
        ],
    )

    # Load Model & Feature Artifacts
    try:
        preprocessor = joblib.load("housing_preprocessor.joblib")
        feature_cols = joblib.load("housing_feature_columns.joblib")
        model = joblib.load("best_regression_model.joblib")
    except Exception as e:
        st.error(
            f"Error loading regression model files. Please verify `.joblib` files exist in the same directory! Details: {e}"
        )
        st.stop()

    st.subheader("Enter Input Feature Values:")

    cols = st.columns(3)

    longitude = cols[0].number_input(
        "Longitude", value=-122.23, key="reg_longitude"
    )
    latitude = cols[1].number_input(
        "Latitude", value=37.88, key="reg_latitude"
    )
    housing_median_age = cols[2].number_input(
        "Housing Median Age", value=41.0, key="reg_age"
    )

    total_rooms = cols[0].number_input(
        "Total Rooms", value=880.0, key="reg_rooms"
    )
    total_bedrooms = cols[1].number_input(
        "Total Bedrooms", value=129.0, key="reg_bedrooms"
    )
    population = cols[2].number_input(
        "Population", value=322.0, key="reg_population"
    )

    households = cols[0].number_input(
        "Households", value=126.0, key="reg_households"
    )
    median_income = cols[1].number_input(
        "Median Income (in $10,000s)", value=8.32, key="reg_income"
    )
    ocean_proximity = cols[2].selectbox(
        "Ocean Proximity",
        ["NEAR BAY", "<1H OCEAN", "INLAND", "NEAR OCEAN", "ISLAND"],
        key="reg_ocean",
    )

    # Prediction Action
    if st.button("Predict Median House Value"):
        input_df = pd.DataFrame(
            [
                {
                    "longitude": longitude,
                    "latitude": latitude,
                    "housing_median_age": housing_median_age,
                    "total_rooms": total_rooms,
                    "total_bedrooms": total_bedrooms,
                    "population": population,
                    "households": households,
                    "median_income": median_income,
                    "ocean_proximity": ocean_proximity,
                }
            ]
        )

        # Run full pipeline preprocessing and model inference
        input_prep = preprocessor.transform(input_df)
        prediction = model.predict(input_prep)[0]

        st.success(f"💰 **Predicted Median House Value:** ${prediction:,.2f}")