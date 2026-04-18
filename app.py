import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# -------------------------------
# Load Model & Scaler
# -------------------------------
model = pickle.load(open("fraud_model.pkl", "rb"))

try:
    scaler = pickle.load(open("scaler.pkl", "rb"))
except:
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit([[0,0],[1,1]])

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.title("💳 Fraud Detection Input")
st.sidebar.markdown("Enter transaction details below:")

time = st.sidebar.number_input(
    "⏱ Transaction Time",
    min_value=0.0,
    help="Time elapsed since first transaction (in seconds). Helps detect unusual timing patterns."
)

amount = st.sidebar.number_input(
    "💰 Transaction Amount",
    min_value=0.0,
    help="Transaction value. Unusual or high amounts may indicate fraud."
)

st.sidebar.markdown("### 🔍 Advanced Features (Anonymized)")

v1 = st.sidebar.number_input(
    "V1",
    value=0.0,
    help="Anonymized feature capturing hidden transaction pattern (PCA-transformed)."
)

v2 = st.sidebar.number_input(
    "V2",
    value=0.0,
    help="Represents relationships between transaction attributes."
)

v3 = st.sidebar.number_input(
    "V3",
    value=0.0,
    help="Useful for distinguishing fraud patterns."
)

v4 = st.sidebar.number_input(
    "V4",
    value=0.0,
    help="Encodes behavioral characteristics."
)

v5 = st.sidebar.number_input(
    "V5",
    value=0.0,
    help="Captures transaction trends."
)

v6 = st.sidebar.number_input(
    "V6",
    value=0.0,
    help="Additional hidden financial signals."
)

# -------------------------------
# Main Title
# -------------------------------
st.title("💳 Credit Card Fraud Detection Dashboard")
st.markdown("Detect fraudulent transactions using Machine Learning")

# -------------------------------
# Feature Explanation
# -------------------------------
st.markdown("## ℹ️ About Input Features")
st.info("""
- **Time**: Time since first transaction  
- **Amount**: Transaction value  
- **V1–V6**: PCA-transformed anonymized features representing hidden transaction patterns  
""")

# -------------------------------
# Prediction Section
# -------------------------------
if st.sidebar.button("🔍 Predict"):

    data = np.array([[time, amount, v1, v2, v3, v4, v5, v6]])

    # Scale Time & Amount
    data[:, 0:2] = scaler.transform(data[:, 0:2])

    prediction = model.predict(data)
    probability = model.predict_proba(data)

    fraud_prob = probability[0][1]

    col1, col2 = st.columns(2)

    # Result
    with col1:
        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("🚨 Fraud Transaction Detected")
        else:
            st.success("✅ Normal Transaction")

        st.metric("Fraud Probability", f"{fraud_prob:.2f}")

    # Gauge Chart
    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fraud_prob,
            title={'text': "Fraud Risk Score"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "red"},
                'steps': [
                    {'range': [0, 0.3], 'color': "green"},
                    {'range': [0.3, 0.7], 'color': "yellow"},
                    {'range': [0.7, 1], 'color': "red"},
                ],
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# Sample Visualization Section
# -------------------------------
st.markdown("---")
st.subheader("📊 Sample Transaction Insights")

# Dummy dataset for visualization
sample_data = pd.DataFrame({
    "Amount": np.random.uniform(1, 1000, 200),
    "Time": np.random.uniform(0, 100000, 200),
    "Class": np.random.choice([0, 1], 200, p=[0.95, 0.05])
})

col1, col2 = st.columns(2)

# Pie Chart
with col1:
    fig1 = px.pie(sample_data, names="Class", title="Fraud vs Normal Distribution")
    st.plotly_chart(fig1, use_container_width=True)

# Histogram
with col2:
    fig2 = px.histogram(sample_data, x="Amount", nbins=40, title="Transaction Amount Distribution")
    st.plotly_chart(fig2, use_container_width=True)

# Scatter Plot
st.subheader("📈 Transaction Pattern")
fig3 = px.scatter(sample_data, x="Time", y="Amount", color="Class",
                  title="Time vs Amount Pattern")
st.plotly_chart(fig3, use_container_width=True)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("Developed with ❤️ using Machine Learning & Streamlit")
