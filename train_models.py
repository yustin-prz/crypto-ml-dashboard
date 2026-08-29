"""
train_models.py
---------------
Entrena dos modelos por criptomoneda:
1. Prophet  — predice el precio del día siguiente (regresión)
2. XGBoost  — predice si el precio sube o baja (clasificación)

Guarda los modelos entrenados en la carpeta models/
"""

import os
import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from prophet import Prophet
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

DB_CONN    = os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:admin123@localhost:5432/gold_analysis")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

COINS = ["BTC", "ETH", "SOL", "BNB"]


def load_data(symbol: str, engine) -> pd.DataFrame:
    df = pd.read_sql(
        text("SELECT date, close_price, volume, market_cap FROM crypto_historical WHERE symbol = :s ORDER BY date"),
        engine, params={"s": symbol}
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)

    # Retornos
    df["return_1d"]  = df["close_price"].pct_change(1)
    df["return_7d"]  = df["close_price"].pct_change(7)
    df["return_30d"] = df["close_price"].pct_change(30)

    # Medias móviles
    df["ma_7"]  = df["close_price"].rolling(7).mean()
    df["ma_30"] = df["close_price"].rolling(30).mean()

    # Volatilidad
    df["volatility_14"] = df["return_1d"].rolling(14).std()

    # RSI (14 días)
    delta = df["close_price"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, 1e-10)
    df["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12        = df["close_price"].ewm(span=12, adjust=False).mean()
    ema_26        = df["close_price"].ewm(span=26, adjust=False).mean()
    macd          = ema_12 - ema_26
    macd_signal   = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd - macd_signal

    # Bandas de Bollinger (20 días)
    rolling_mean  = df["close_price"].rolling(20).mean()
    rolling_std   = df["close_price"].rolling(20).std()
    bb_upper      = rolling_mean + 2 * rolling_std
    bb_lower      = rolling_mean - 2 * rolling_std
    df["bb_position"] = (df["close_price"] - bb_lower) / (bb_upper - bb_lower + 1e-10)

    # Volumen relativo
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(7).mean().replace(0, 1e-10)

    # Target: sube o baja mañana
    df["target_direction"] = (df["close_price"].shift(-1) > df["close_price"]).astype(int)

    return df.dropna()


def train_prophet(df: pd.DataFrame, symbol: str):
    prophet_df = df[["date", "close_price"]].rename(columns={"date": "ds", "close_price": "y"})
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05
    )
    model.fit(prophet_df)
    with open(MODELS_DIR / f"prophet_{symbol}.pkl", "wb") as f:
        pickle.dump(model, f)
    logging.info(f"  Prophet {symbol}: modelo guardado")
    return model


def train_xgboost(df: pd.DataFrame, symbol: str):
    features = [
        "return_1d", "return_7d", "return_30d",
        "ma_7", "ma_30", "volatility_14",
        "rsi", "macd_hist", "bb_position", "volume_ratio"
    ]
    X = df[features]
    y = df["target_direction"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        verbosity=0
    )
    model.fit(X_train_s, y_train)

    acc = accuracy_score(y_test, model.predict(X_test_s))
    logging.info(f"  XGBoost {symbol}: accuracy = {acc:.2%}")

    with open(MODELS_DIR / f"xgb_{symbol}.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / f"scaler_{symbol}.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return model, scaler, acc


def main():
    engine = create_engine(DB_CONN)
    results = {}

    for symbol in COINS:
        logging.info(f"Entrenando modelos para {symbol}...")
        df      = load_data(symbol, engine)
        df      = add_features(df)

        train_prophet(df, symbol)
        _, _, acc = train_xgboost(df, symbol)
        results[symbol] = {"accuracy": acc, "rows": len(df)}

    logging.info("\n=== RESUMEN DE ENTRENAMIENTO ===")
    for symbol, r in results.items():
        logging.info(f"  {symbol}: accuracy={r['accuracy']:.2%} | {r['rows']} filas")


if __name__ == "__main__":
    main()
