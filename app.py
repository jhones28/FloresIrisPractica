
import streamlit as st
import numpy as np
import joblib
import os

# Load the models from the current working directory
try:
    best_knn_model = joblib.load('best_knn_model.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
except FileNotFoundError:
    st.error("❌ Error: Model files not found. Please ensure 'best_knn_model.joblib' and 'label_encoder.joblib' are in the current directory and the previous cells ran successfully.")
    st.stop()

# --- Page Configuration ---
st.set_page_config(
    page_title="Iris Species Predictor 🌸",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Header Section ---
st.title("🌸 Iris Species Prediction App")
st.markdown('''
Welcome to the Iris Species Predictor!
Use the sliders on the sidebar to input the measurements of an Iris flower,
and our K-Nearest Neighbors (KNN) model will predict its species.
''')
st.markdown("--- ")

# --- Sidebar for Inputs ---
st.sidebar.header("🔬 Flower Measurements Input")
st.sidebar.markdown("Adjust the sliders below to provide the dimensions of the Iris flower.")

sepal_length = st.sidebar.slider("🌿 Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1, help="Length of the sepal in centimeters.")
sepal_width = st.sidebar.slider("🌿 Sepal Width (cm)", 0.0, 5.0, 3.5, 0.1, help="Width of the sepal in centimeters.")
petal_length = st.sidebar.slider("🌸 Petal Length (cm)", 0.0, 10.0, 1.4, 0.1, help="Length of the petal in centimeters.")
petal_width = st.sidebar.slider("🌸 Petal Width (cm)", 0.0, 5.0, 0.2, 0.1, help="Width of the petal in centimeters.")

st.sidebar.markdown("--- ")
st.sidebar.info("The model was trained on the classic Iris dataset.")


# --- Display Input Values (Main Area) ---
st.subheader("📊 Your Input Measurements")
col1, col2 = st.columns(2)
with col1:
    st.write(f"**Sepal Length:** {sepal_length} cm")
    st.write(f"**Sepal Width:** {sepal_width} cm")
with col2:
    st.write(f"**Petal Length:** {petal_length} cm")
    st.write(f"**Petal Width:** {petal_width} cm")

st.markdown("--- ")

# --- Prediction Button and Logic ---
input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

if st.button("✨ Predict Iris Species", use_container_width=True, type="primary"):
    if best_knn_model is not None and label_encoder is not None:
        with st.spinner('Predicting...'):
            predicted_species_encoded = best_knn_model.predict(input_features)
            predicted_species = label_encoder.inverse_transform(predicted_species_encoded)
            st.success(f"### ✅ Predicted Species: **{predicted_species[0].capitalize()}**")
            st.balloons() # Visual feedback for successful prediction
    else:
        st.error("❌ Model or Label Encoder not loaded. Please check if the model files are present and correctly loaded.")

st.markdown("--- ")
st.caption("Powered by Streamlit | Developed with ❤️")
