# CryptoEdu — Crypto Analysis & Learning Platform

[![Lint and validate](https://github.com/yustin-prz/crypto-ml-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/yustin-prz/crypto-ml-dashboard/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live-60a5fa)](https://crypto-ml-dashboard-hgkewdmkqni8dyuidsahmk.streamlit.app/)

Interactive web application that teaches technical analysis of cryptocurrencies using real market data. Built with Python, Streamlit, Prophet, and XGBoost — the app combines machine learning with an educational approach to help beginners understand how to read and interpret price indicators.

> ⚠️ **Disclaimer:** This app is for educational purposes only. It does not constitute financial advice. Investing in cryptocurrencies involves risk of total capital loss.

---

## Screenshots

### 📊 Live Market — Price chart with Bollinger Bands
![Live Market](screenshots/live_market.png)

### 📚 RSI Lesson — Overbought & Oversold zones
![RSI](screenshots/rsi.png)

### 📚 MACD Lesson — Signal crossovers and histogram
![MACD](screenshots/macd.png)

### 📚 Moving Averages — MA7, MA30, MA50
![Moving Averages](screenshots/moving_averages.png)

### 📚 Bollinger Bands — Volatility analysis
![Bollinger](screenshots/bollinger.png)

### 📚 Volume — Relative volume analysis
![Volume](screenshots/volume.png)

### 🎯 Strategy Simulator — RSI strategy vs HODL
![Simulator](screenshots/simulator.png)

---

## What It Does

Most crypto apps either show raw data or make bold predictions. CryptoEdu takes a different approach: it uses real data and ML models to **teach** how technical indicators work — what they mean, how they're calculated, and how they've behaved historically.

---

## Features — 4 Interactive Pages

### 📊 Live Market
- Real-time price data for BTC, ETH, SOL and BNB from CoinGecko
- 5 KPI cards: price, 7-day change, RSI, relative volume, Bollinger width
- **Traffic light system** — each indicator shows 🟢 / 🟡 / 🔴 with a plain-language explanation
- Interactive price chart with Bollinger Bands and moving averages

### 📚 Learn the Indicators
5 interactive lessons, each using real historical data of the selected coin:
- **RSI** — overbought/oversold zones, calculation, limitations
- **MACD** — signal crossovers, histogram interpretation, momentum
- **Moving Averages** — MA7 vs MA30 vs MA50, Golden Cross, Death Cross
- **Bollinger Bands** — volatility, squeeze, breakouts
- **Volume** — relative volume, how it confirms price movements

### 🎯 Strategy Simulator
Backtesting engine with 3 built-in strategies:
- RSI — buy on oversold, sell on overbought
- Golden Cross — MA7 crosses above/below MA30
- MACD — signal line crossover

Simulates a portfolio over a selected historical period and compares results against a HODL strategy. Includes an educational note explaining why past backtests don't guarantee future results.

### ❓ Quiz
10 questions covering RSI, MACD, Bollinger Bands, Moving Averages and Volume. Each answer shows immediate feedback with a detailed explanation. Final score with personalized recommendations.

---

## Machine Learning

| Model | Type | Purpose |
|---|---|---|
| **Prophet** (Meta) | Time series regression | Predicts price range for the next 30 days with confidence intervals |
| **XGBoost** | Classification | Predicts directional momentum (up/down) using 10 technical features |

### Features used for XGBoost
`return_1d`, `return_7d`, `return_30d`, `ma_7`, `ma_30`, `volatility_14`, `rsi`, `macd_hist`, `bb_position`, `volume_ratio`

### Why ~50% accuracy is expected
Crypto prices are highly efficient markets. Even institutional trading firms with massive compute resources and alternative data achieve 52-55% accuracy at best on daily direction prediction. The value of this project is the full pipeline architecture and the educational product built on top of the models — not the prediction accuracy itself.

---

## Pipeline Architecture

```
CoinGecko API
      │
      ▼
data_fetcher.py  ── Downloads 365 days of OHLCV data for 4 coins
      │
      ▼
PostgreSQL       ── Stores historical data in crypto_historical table
      │
      ▼
train_models.py  ── Trains Prophet + XGBoost per coin, saves to models/
      │
      ▼
app.py           ── Streamlit web app with 4 interactive pages
```

---

## Project Structure

```
crypto-ml-dashboard/
│
├── data_fetcher.py      # Downloads historical data from CoinGecko → PostgreSQL
├── train_models.py      # Trains Prophet + XGBoost, saves .pkl files
├── app.py               # Streamlit web app — 4 pages
│
├── models/
│   ├── prophet_BTC.pkl  # Prophet model per coin
│   ├── xgb_BTC.pkl      # XGBoost model per coin
│   └── scaler_BTC.pkl   # StandardScaler per coin
│
├── screenshots/         # App screenshots for documentation
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Reproduce

### Prerequisites
- Python 3.11
- PostgreSQL running on `localhost:5432`

```bash
# 1. Clone the repository
git clone https://github.com/yustin-prz/crypto-ml-dashboard.git
cd crypto-ml-dashboard

# 2. Install dependencies
py -3.11 -m pip install -r requirements.txt

# 3. Create the database in PostgreSQL
psql -U postgres -c "CREATE DATABASE gold_analysis;"

# 4. Download historical data
py -3.11 data_fetcher.py

# 5. Train the models
py -3.11 train_models.py

# 6. Launch the web app
py -3.11 -m streamlit run app.py
# Open http://localhost:8501
```

> Update the PostgreSQL connection string in `data_fetcher.py`, `train_models.py` and `app.py` if your password differs from `admin123`.

---

## Tools & Libraries

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat-square)
![Prophet](https://img.shields.io/badge/Prophet-1.1.5-0070C0?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-336791?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-5.22-3F4F75?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat-square)

---

## Author

**Yustin Eduardo Pérez Castro**  
[LinkedIn](https://www.linkedin.com/in/yustin-prz/) · [GitHub](https://github.com/yustin-prz)
