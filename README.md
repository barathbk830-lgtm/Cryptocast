# Bitcoin Price Forecasting using LSTM

## Overview

This project predicts Bitcoin prices using an LSTM (Long Short-Term Memory) deep learning model. Historical Bitcoin price data is used to train the model and forecast future prices.

The project also includes a Streamlit web application for visualizing Bitcoin trends and future predictions.

## Features

* Data Cleaning and Preprocessing
* Exploratory Data Analysis (EDA)
* Feature Scaling using MinMaxScaler
* Time-Series Sequence Generation
* LSTM Deep Learning Model
* Bitcoin Price Prediction
* Future Forecasting (Next 7 Days)
* Streamlit Web Application


## Technologies Used

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Streamlit


## Project Workflow

1. Load and clean Bitcoin historical data
2. Perform exploratory data analysis
3. Scale data using MinMaxScaler
4. Create sequential time-series data
5. Train LSTM model
6. Predict Bitcoin prices
7. Evaluate using MAE and RMSE
8. Forecast future Bitcoin prices
9. Deploy using Streamlit


## Model Architecture

* LSTM Layer
* Dropout Layer
* Dense Output Layer

## Evaluation Metrics

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)

## Future Forecast

The model predicts Bitcoin prices for the next 7 days using recursive forecasting techniques.


## Streamlit App

To run the Streamlit application:

python -m streamlit run app.py

## Installation

Install required libraries:

pip install -r requirements.txt

## Files

* `CryptoCast_Final.ipynb` - Model training notebook
* `app.py` - Streamlit web application
* `bitcoin_lstm_model.h5` - Trained LSTM model
* `Bitcoin Historical Data (1).csv` - Dataset

## Results

The model successfully captures Bitcoin price trends and provides future forecasting using deep learning techniques.

## Author

Barath Kumar B
