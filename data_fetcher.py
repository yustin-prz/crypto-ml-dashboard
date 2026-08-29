"""
data_fetcher.py
---------------
Extrae datos históricos de criptomonedas desde CoinGecko API
y los almacena en PostgreSQL para entrenamiento de modelos ML.
"""

import os
import requests
import pandas as pd
import time
import logging
from datetime import datetime, timezone
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

DB_CONN = os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:admin123@localhost:5432/gold_analysis")

COINS = {
    "bitcoin":  "BTC",
    "ethereum": "ETH",
    "solana":   "SOL",
    "binancecoin": "BNB",
}

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS crypto_historical (
    id          SERIAL PRIMARY KEY,
    coin_id     VARCHAR(20)    NOT NULL,
    symbol      VARCHAR(10)    NOT NULL,
    date        DATE           NOT NULL,
    open_price  NUMERIC(20,4),
    high_price  NUMERIC(20,4),
    low_price   NUMERIC(20,4),
    close_price NUMERIC(20,4) NOT NULL,
    volume      NUMERIC(30,2),
    market_cap  NUMERIC(30,2),
    fetched_at  TIMESTAMPTZ    DEFAULT NOW(),
    UNIQUE(coin_id, date)
);
"""

def fetch_historical(coin_id: str, days: int = 365) -> pd.DataFrame:
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": days}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    prices     = pd.DataFrame(data["prices"],       columns=["ts", "close_price"])
    volumes    = pd.DataFrame(data["total_volumes"], columns=["ts", "volume"])
    market_cap = pd.DataFrame(data["market_caps"],   columns=["ts", "market_cap"])

    df = prices.merge(volumes, on="ts").merge(market_cap, on="ts")
    df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.date
    df = df.drop(columns=["ts"]).drop_duplicates(subset=["date"])
    return df

def main():
    engine = create_engine(DB_CONN)
    with engine.connect() as conn:
        conn.execute(text(CREATE_TABLE))
        conn.commit()
    logging.info("Tabla crypto_historical lista.")

    for coin_id, symbol in COINS.items():
        logging.info(f"Descargando {symbol} ({coin_id})...")
        df = fetch_historical(coin_id, days=365)
        df["coin_id"] = coin_id
        df["symbol"]  = symbol
        df["open_price"]  = df["close_price"]
        df["high_price"]  = df["close_price"]
        df["low_price"]   = df["close_price"]

        # Insertar solo filas nuevas evitando duplicados
        for _, row in df.iterrows():
            try:
                pd.DataFrame([row]).to_sql("crypto_historical", engine, 
                                            if_exists="append", index=False)
            except Exception:
                pass
        logging.info(f"  {symbol}: {len(df)} filas cargadas")
        time.sleep(2)

    logging.info("Descarga completada.")

if __name__ == "__main__":
    main()
