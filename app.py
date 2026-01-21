# app.py
import streamlit as st
import joblib
import pandas as pd

# 1. Load the saved model
try:
    model = joblib.load('model/house_price_model.pkl')
except FileNotFoundError:
    st.error("Model file not found. Please run 'model_development.py' first.")
    st.stop()

# 2. App Title and Description
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Prediction System")
st.markdown("Enter the details of the house below to get an estimated market value.")
st.divider()

# 3. User Input Fields
# We use columns to make the layout look professional
col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider(
        "Overall Quality (1-10)", 
        min_value=1, max_value=10, value=5,
        help="Rates the overall material and finish of the house."
    )
    
    gr_liv_area = st.number_input(
        "Living Area (sq ft)", 
        min_value=300, max_value=10000, value=1500,
        help="Above grade (ground) living area square feet."
    )
    
    garage_cars = st.selectbox(
        "Garage Capacity (Cars)", 
        options=[0, 1, 2, 3, 4], index=1
    )

with col2:
    year_built = st.number_input(
        "Year Built", 
        min_value=1800, max_value=2025, value=2000
    )
    
    total_bsmt_sf = st.number_input(
        "Basement Area (sq ft)", 
        min_value=0, max_value=6000, value=800
    )
    
    full_bath = st.slider(
        "Full Bathrooms", 
        min_value=0, max_value=4, value=2
    )

# 4. Prediction Logic
st.divider()

if st.button("Predict Price", type="primary"):
    # Create a DataFrame matching the feature names used in training
    input_data = pd.DataFrame({
        'OverallQual': [overall_qual],
        'GrLivArea': [gr_liv_area],
        'TotalBsmtSF': [total_bsmt_sf],
        'GarageCars': [garage_cars],
        'FullBath': [full_bath],
        'YearBuilt': [year_built]
    })

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Display result
    st.success(f"🏡 Estimated House Price: **${prediction:,.2f}**")