import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model

# ---  Load Model and Scaler ---
# We use @st.cache_resource to load them only once (makes app faster)
@st.cache_resource
def load_artifacts():
    model = load_model('energy_model.keras')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Error loading model/scaler. Make sure 'energy_model.keras' and 'scaler.pkl' are in the same folder! Error: {e}")
    st.stop()

# ---  Build the UI ---
st.title(" Building Energy Efficiency Predictor")
st.markdown("Adjust the building parameters below to predict the **Heating Load**.")

# Input Form
with st.form("user_inputs"):
    c1, c2 = st.columns(2)
    
    with c1:
        # Note: ranges based on your dataset min/max
        rel_compactness = st.slider("Relative Compactness", 0.6, 1.0, 0.75)
        wall_area = st.number_input("Wall Area (m²)", 200.0, 450.0, 300.0)
        roof_area = st.number_input("Roof Area (m²)", 100.0, 250.0, 150.0)
        overall_height = st.selectbox("Overall Height", [3.5, 7.0])
        
    with c2:
        orientation = st.selectbox("Orientation", [2, 3, 4, 5], format_func=lambda x: f"Direction {x}")
        glazing_area = st.selectbox("Glazing Area", [0.0, 0.1, 0.25, 0.4])
        glazing_dist = st.selectbox("Glazing Dist", [0, 1, 2, 3, 4, 5])

    # Submit Button
    submit = st.form_submit_button("Predict Heating Load")

# ---  Prediction Logic ---
if submit:
    # A. Create a DataFrame from inputs (Must match X_train columns exactly!)
    # Columns: ['Relative_Compactness', 'Wall_Area', 'Roof_Area', 'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution']
    input_data = pd.DataFrame([[
        rel_compactness, wall_area, roof_area, overall_height, 
        orientation, glazing_area, glazing_dist
    ]], columns=['Relative_Compactness', 'Wall_Area', 'Roof_Area', 
                 'Overall_Height', 'Orientation', 'Glazing_Area', 
                 'Glazing_Area_Distribution'])

    # B. Scale the Input (Crucial Step!)
    scaled_input = scaler.transform(input_data)

    # C. Predict
    prediction = model.predict(scaled_input)
    
    # D. Show Result
    # Since your model output is scaled (0-1), we display the score.
    # If you want real units, you'd need to inverse_transform, but here we show the raw score.
    st.success(f" Predicted Heating Load Score: **{prediction[0][0]:.4f}**")
    
    # Interpretation
    if prediction[0][0] < 0.2:
        st.info("Result: This is a highly **Energy Efficient** design!")
    elif prediction[0][0] > 0.6:
        st.warning("Result: This is an **Inefficient** design!!! Consider increasing compactness.")
