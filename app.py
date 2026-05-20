import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# Load Dataset
df = pd.read_csv("Bitcoin Historical Data.csv")

numeric_columns = ['Price', 'Open', 'High', 'Low']

for col in numeric_columns:
    df[col] = df[col].str.replace(',', '')
    df[col] = df[col].astype(float)

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values(by='Date')

df = df[df['Date'] >= '2017-01-01']

# Scaling
data = df[['Price']]

scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(data)

# Load Model
model = load_model("bitcoin_lstm_model.h5")

st.title("Bitcoin Price Forecasting App")

st.subheader("Bitcoin Price Trend")

fig, ax = plt.subplots(figsize=(12,6))

ax.plot(df['Date'], df['Price'])

ax.set_title("Bitcoin Price Trend")

ax.set_xlabel("Date")

ax.set_ylabel("Price")

st.pyplot(fig)

# Future Forecasting
future_input = scaled_data[-60:]

future_input = future_input.reshape(1, 60, 1)

future_predictions = []

for i in range(7):

    pred = model.predict(future_input)

    future_predictions.append(pred[0,0])

    future_input = np.append(
        future_input[:,1:,:],
        [[[pred[0,0]]]],
        axis=1
    )

future_predictions = scaler.inverse_transform(
    np.array(future_predictions).reshape(-1,1)
)

st.subheader("Next 7 Days Forecast")

for i, price in enumerate(future_predictions):
    st.write(f"Day {i+1}: ${price[0]:,.2f}")