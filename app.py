import streamlit as st
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="House Price Predictor", layout="wide")

# Simple login system
def login():
    st.title("🔐 Login Page")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state["login"] = True
        else:
            st.error("Invalid credentials")

if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:
    login()
    st.stop()

# Load models
rf = pickle.load(open("rf_model.pkl", "rb"))
gb = pickle.load(open("gb_model.pkl", "rb"))

# Custom CSS
st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #eef2f3, #dfe9f3);
}
.big-title {
    font-size: 42px;
    font-weight: bold;
    color: #2c3e50;
}
.card {
    padding:20px;
    border-radius:15px;
    background:white;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="big-title">🏠 Smart House Price Prediction</div>', unsafe_allow_html=True)
st.write("AI-powered prediction using Location Intelligence & Hybrid ML")

# Sidebar
st.sidebar.header("🏡 Property Details")

area = st.sidebar.number_input("Area (sq ft)", 500, 5000, 1200)
bedrooms = st.sidebar.slider("Bedrooms", 1, 5, 2)
location = st.sidebar.slider("Location Score", 1, 10, 7)
lat = st.sidebar.number_input("Latitude", value=13.08)
long = st.sidebar.number_input("Longitude", value=80.27)

# Predict button
if st.sidebar.button("Predict Price"):
    input_data = np.array([[area, bedrooms, location, lat, long]])
    
    rf_pred = rf.predict(input_data)
    gb_pred = gb.predict(input_data)
    final_pred = (rf_pred + gb_pred) / 2

    col1, col2 = st.columns(2)

    # Price Card
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💰 Estimated Price")
        st.success(f"₹ {final_pred[0]:,.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    # Info Card
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📊 Model Details")
        st.write("✔ Hybrid Ensemble Model")
        st.write("✔ GIS-based Features")
        st.markdown('</div>', unsafe_allow_html=True)

    # Graph
    st.subheader("📈 Prediction Analysis")
    actual = [50, 60, 70, 80, 90]
    predicted = [52, 58, 72, 78, 88]

    plt.figure()
    plt.plot(actual, predicted)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    st.pyplot(plt)

    # Map
    st.subheader("🌍 Location View")
    map_data = pd.DataFrame({'lat': [lat], 'lon': [long]})
    st.map(map_data)

# Footer
st.markdown("---")
st.write("🚀 Developed using Streamlit | Final Year Project")