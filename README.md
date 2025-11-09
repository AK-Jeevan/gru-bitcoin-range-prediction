# 💹 Bitcoin Price Range Prediction using GRU

This project implements a **GRU-based recurrent neural network** to predict the **daily price range** of Bitcoin (High − Low) using historical OHLCV data.

---

## ✨ Features
✅ GRU stacked architecture  
✅ Predicts price range instead of raw close price  
✅ MinMax scaling of features + target  
✅ Sliding-window sequence generation (60 timesteps)  
✅ Early stopping for optimal training  
✅ MAE & RMSE evaluation  
✅ Visualization of actual vs predicted  

---

## 📂 Data

Input CSV should contain:
Date, Open, High, Low, Close, Volume


## 🧠 Model Architecture

GRU(128, return_sequences=True)
Dropout(0.3)
GRU(64)
Dropout(0.3)
Dense(1)

## 📦 Installation

git clone https://github.com/<your-username>/gru-bitcoin-range-prediction
cd gru-bitcoin-range-prediction
pip install -r requirements.txt

## ▶️ Training

python train.py

## 📊 Evaluation

Metrics:

RMSE

MAE

Line plot compares actual vs predicted price range.

## ✅ Improvements

Add transformer-based forecasting

Add multi-step horizon forecasting

Include technical indicators (RSI, MACD, EMA…)

Deploy as API

## 📄 License
MIT
