
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="TCS Q4 Revenue Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 TCS 4th Quarter Revenue Prediction")
st.subheader("Machine Learning using Linear Regression")

st.write(
    "This application predicts TCS quarterly revenue "
    "using historical financial data."
)

# Historical TCS revenue dataset (₹ Crores)
data = {
    "Year": [
        2024, 2024, 2024, 2024,
        2025, 2025, 2025, 2025,
        2026, 2026, 2026, 2026,
        2027, 2027
    ],
    "Quarter": [
        1, 2, 3, 4,
        1, 2, 3, 4,
        1, 2, 3, 4,
        1, 2
    ],
    "Revenue": [
        59381, 59692, 60583, 61237,
        62613, 64259, 63973, 64479,
        63437, 65799, 67087, 70698,
        72275, 73188
    ]
}

df = pd.DataFrame(data)

# Display dataset
st.header("1. Historical TCS Dataset")

st.dataframe(df, use_container_width=True)

# Prepare features
X = df[["Year", "Quarter"]]
y = df["Revenue"]

# Train machine learning model
model = LinearRegression()
model.fit(X, y)

# Predict Q4 FY2027
future_data = pd.DataFrame({
    "Year": [2027],
    "Quarter": [4]
})

prediction = model.predict(future_data)[0]

# Display model performance
train_score = model.score(X, y)

st.header("2. Prediction Results")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Predicted Q4 FY2027 Revenue",
        f"₹ {prediction:,.2f} Crores"
    )

with col2:
    st.metric(
        "Training R² Score",
        f"{train_score:.2%}"
    )

st.success(
    f"Predicted TCS Q4 FY2027 Revenue: "
    f"₹ {prediction:,.2f} Crores"
)

# Historical and predicted chart
st.header("3. Revenue Visualization")

chart_df = df.copy()

predicted_row = pd.DataFrame({
    "Year": [2027],
    "Quarter": [4],
    "Revenue": [prediction]
})

chart_df = pd.concat(
    [chart_df, predicted_row],
    ignore_index=True
)

chart_df["Period"] = (
    chart_df["Year"].astype(str)
    + " Q"
    + chart_df["Quarter"].astype(str)
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    chart_df["Period"],
    chart_df["Revenue"],
    marker="o",
    label="Revenue"
)

ax.axvline(
    x=len(df) - 0.5,
    linestyle="--",
    label="Prediction starts"
)

ax.set_title("TCS Quarterly Revenue and Q4 Prediction")
ax.set_xlabel("Financial Quarter")
ax.set_ylabel("Revenue (₹ Crores)")
ax.tick_params(axis="x", rotation=45)
ax.legend()
ax.grid(True)

plt.tight_layout()

st.pyplot(fig)

# Prediction details
st.header("4. Prediction Details")

st.write("Company: Tata Consultancy Services")
st.write("Financial Year: 2026-27")
st.write("Quarter: Q4")
st.write("Algorithm: Linear Regression")
st.write("Target Variable: Revenue")
st.write("Unit: ₹ Crores")

# Download dataset
st.header("5. Download Dataset")

csv = df.to_csv(index=False)

st.download_button(
    label="Download TCS Dataset",
    data=csv,
    file_name="tcs_revenue.csv",
    mime="text/csv"
)

st.info(
    "Note: This is an educational machine learning "
    "prediction, not an official TCS financial forecast. "
    "Actual results may differ."
)
