import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- MUST BE THE VERY FIRST STREAMLIT COMMAND ---
st.set_page_config(page_title="AgriAI: Smart Farming", layout="wide")

# --- 1. LOAD THE TRAINED AI MODEL ---
@st.cache_resource
def load_model():
    model_path = 'models/agronomy_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        st.error("Model not found! Please run 'python train_model.py' first.")
        return None

model = load_model()

# --- 2. MOCK MARKET DATA ---
market_projections = {
    'Rice': {'current': 3200, 'predicted': 3450, 'trend': '+7.8%', 'status': 'good'},
    'Chickpea': {'current': 5500, 'predicted': 5300, 'trend': '-3.6%', 'status': 'bad'},
    'Sugarcane': {'current': 350, 'predicted': 390, 'trend': '+11.4%', 'status': 'good'},
    'Mustard': {'current': 5100, 'predicted': 5800, 'trend': '+13.7%', 'status': 'good'}
}

# --- 3. FRONTEND DASHBOARD ---
st.title("🌱 AgriAI: Crop & Market Recommender")
st.markdown("Bridge the gap between soil health and market wealth.")
st.divider()

if model is not None:
    # Sidebar inputs
    with st.sidebar:
        st.header("Farm Parameters")
        district = st.selectbox("Select District", ["Mathura", "Agra", "Aligarh", "Hathras", "Other"])
        st.subheader("Soil Nutrients (kg/ha)")
        N = st.slider("Nitrogen (N)", 0, 140, 85)
        P = st.slider("Phosphorus (P)", 0, 140, 50)
        K = st.slider("Potassium (K)", 0, 140, 45)
        
        st.subheader("Environment")
        temp = st.number_input("Average Temp (°C)", value=22.0)
        humidity = st.number_input("Humidity (%)", value=80.0)
        ph = st.number_input("Soil pH", value=6.5)
        rainfall = st.number_input("Rainfall (mm)", value=200.0)
        
        analyze_button = st.button("Analyze Data", type="primary", use_container_width=True)

    # Main area logic
    if analyze_button:
        # Prepare data for prediction
        input_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], 
                                   columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
        
        # Get AI predictions
        probabilities = model.predict_proba(input_data)[0]
        top_indices = np.argsort(probabilities)[::-1][:2] # Top 2 crops
        classes = model.classes_
        
        st.subheader(f"Optimal Strategy for {district} Region")
        
        # Display Results
        col1, col2 = st.columns(2)
        
        for i, col in enumerate([col1, col2]):
            crop_name = classes[top_indices[i]]
            match_score = probabilities[top_indices[i]] * 100
            market_data = market_projections.get(crop_name, {'predicted': 'N/A', 'trend': 'N/A', 'status': 'neutral'})
            
            with col:
                st.info(f"### Option {i+1}: {crop_name}")
                st.write(f"**Biological Match:** {match_score:.1f}%")
                st.metric(label="Expected Harvest Price (per Qtl)", 
                          value=f"₹{market_data['predicted']}", 
                          delta=market_data['trend'])
                
                if market_data['status'] == 'good':
                    st.success("High market demand projected. Excellent choice.")
                elif market_data['status'] == 'bad':
                    st.warning("Prices projected to drop. Proceed with caution.")
    else:
        st.write("👈 Adjust your soil and weather parameters in the sidebar and click **Analyze Data**.")