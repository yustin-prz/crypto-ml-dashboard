"""
app.py
------
CryptoEdu — App educativa de análisis técnico de criptomonedas.
Aprende RSI, MACD, Bollinger y medias móviles con datos reales.

Correr con: py -3.11 -m streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

# ─── Configuración ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CryptoEdu",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# En Streamlit Cloud, DATABASE_URL viene de st.secrets (Settings → Secrets).
# En local (sin secrets.toml), cae a la variable de entorno o al Postgres local por defecto.
try:
    DB_CONN = st.secrets["DATABASE_URL"]
except (FileNotFoundError, KeyError):
    DB_CONN = os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:admin123@localhost:5432/gold_analysis")
MODELS_DIR = Path("models")

COINS = {"Bitcoin (BTC)": "BTC", "Ethereum (ETH)": "ETH",
         "Solana (SOL)": "SOL", "BNB (BNB)": "BNB"}
COIN_COLORS = {"BTC": "#F7931A", "ETH": "#627EEA", "SOL": "#9945FF", "BNB": "#F3BA2F"}

# ─── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    return create_engine(DB_CONN)

@st.cache_data(ttl=300)
def load_data(symbol: str) -> pd.DataFrame:
    engine = get_engine()
    df = pd.read_sql(
        text("SELECT date, close_price, volume, market_cap FROM crypto_historical WHERE symbol = :s ORDER BY date"),
        engine, params={"s": symbol}
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["return_1d"]  = df["close_price"].pct_change(1)
    df["return_7d"]  = df["close_price"].pct_change(7)
    df["ma_7"]       = df["close_price"].rolling(7).mean()
    df["ma_30"]      = df["close_price"].rolling(30).mean()
    df["ma_50"]      = df["close_price"].rolling(50).mean()

    # RSI
    delta = df["close_price"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, 1e-10)
    df["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = df["close_price"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close_price"].ewm(span=26, adjust=False).mean()
    df["macd"]        = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # Bollinger
    rm = df["close_price"].rolling(20).mean()
    rs2 = df["close_price"].rolling(20).std()
    df["bb_upper"]    = rm + 2 * rs2
    df["bb_lower"]    = rm - 2 * rs2
    df["bb_mid"]      = rm
    df["bb_width"]    = (df["bb_upper"] - df["bb_lower"]) / rm

    # Volumen relativo
    df["volume_ma_7"] = df["volume"].rolling(7).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_7"].replace(0, 1e-10)

    return df.dropna()

def rsi_color(rsi):
    if rsi > 70:   return "🔴", "Sobrecompra (>70) — el activo podría estar caro"
    elif rsi < 30: return "🟢", "Sobreventa (<30) — el activo podría estar barato"
    else:          return "🟡", "Zona neutral (30-70) — sin señal clara"

def macd_color(hist):
    if hist > 0:   return "🟢", "MACD positivo — momentum alcista"
    else:          return "🔴", "MACD negativo — momentum bajista"

def bb_color(price, upper, lower):
    if price > upper:   return "🔴", "Precio sobre banda superior — posible sobrecompra"
    elif price < lower: return "🟢", "Precio bajo banda inferior — posible sobreventa"
    else:               return "🟡", "Precio dentro de las bandas — zona normal"

def disclaimer():
    st.caption("⚠️ Esta app es solo para fines educativos. No constituye asesoramiento financiero. Invertir en criptomonedas conlleva riesgo de pérdida total del capital.")

# ─── Navegación ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 CryptoEdu")
    st.caption("Aprende análisis técnico con datos reales")
    st.divider()
    page = st.radio("Navegación", [
        "📊 Mercado en vivo",
        "📚 Aprende los indicadores",
        "🎯 Simulador de estrategias",
        "❓ Quiz — ¿Qué aprendiste?"
    ])
    st.divider()
    coin_name = st.selectbox("Criptomoneda", list(COINS.keys()))
    symbol    = COINS[coin_name]
    color     = COIN_COLORS[symbol]

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — MERCADO EN VIVO
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Mercado en vivo":
    st.title("📊 Mercado en vivo")
    st.caption(f"Datos históricos de CoinGecko · Moneda seleccionada: {coin_name}")

    df = load_data(symbol)
    last = df.iloc[-1]

    # KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Precio actual",   f"${last['close_price']:,.2f}", f"{last['return_1d']*100:+.2f}% 24h")
    c2.metric("Cambio 7 días",   f"{last['return_7d']*100:+.2f}%")
    c3.metric("RSI (14d)",       f"{last['rsi']:.1f}")
    c4.metric("Volumen relativo", f"{last['volume_ratio']:.2f}x")
    c5.metric("BB Width",        f"{last['bb_width']:.3f}")

    st.divider()

    # Semáforo de indicadores
    st.subheader("🚦 Estado actual de los indicadores")
    col1, col2, col3 = st.columns(3)

    rsi_icon, rsi_msg = rsi_color(last["rsi"])
    macd_icon, macd_msg = macd_color(last["macd_hist"])
    bb_icon, bb_msg = bb_color(last["close_price"], last["bb_upper"], last["bb_lower"])

    with col1:
        st.markdown(f"**RSI** {rsi_icon}")
        st.write(f"Valor: **{last['rsi']:.1f}**")
        st.caption(rsi_msg)
    with col2:
        st.markdown(f"**MACD** {macd_icon}")
        st.write(f"Histograma: **{last['macd_hist']:.4f}**")
        st.caption(macd_msg)
    with col3:
        st.markdown(f"**Bollinger** {bb_icon}")
        st.write(f"Precio: **${last['close_price']:,.2f}**")
        st.caption(bb_msg)

    st.divider()

    # Gráfico precio + Bollinger
    days = st.slider("Días de historial", 30, 365, 120)
    df_plot = df.tail(days)

    st.subheader(f"Precio histórico — {coin_name}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["bb_upper"],
        line=dict(color="rgba(150,150,150,0.3)", width=1), name="Banda superior", showlegend=True))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["bb_lower"],
        fill="tonexty", fillcolor="rgba(150,150,150,0.1)",
        line=dict(color="rgba(150,150,150,0.3)", width=1), name="Banda inferior"))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["close_price"],
        line=dict(color=color, width=2), name="Precio"))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma_7"],
        line=dict(color="white", width=1, dash="dot"), name="MA 7d"))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma_30"],
        line=dict(color="gray", width=1, dash="dash"), name="MA 30d"))
    fig.update_layout(height=400, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    disclaimer()

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — LECCIONES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📚 Aprende los indicadores":
    st.title("📚 Aprende análisis técnico")
    st.caption("Cada lección usa datos reales de la criptomoneda seleccionada.")

    df = load_data(symbol)
    days = 120
    df_plot = df.tail(days)

    leccion = st.selectbox("Elegí una lección:", [
        "1. RSI — Índice de Fuerza Relativa",
        "2. MACD — Convergencia y Divergencia",
        "3. Medias Móviles — MA y Golden Cross",
        "4. Bandas de Bollinger — Volatilidad",
        "5. Volumen — El combustible del mercado",
    ])

    # ── LECCIÓN 1: RSI ────────────────────────────────────────────────────────
    if leccion.startswith("1"):
        st.subheader("📘 RSI — Índice de Fuerza Relativa")
        st.markdown("""
El **RSI (Relative Strength Index)** es uno de los indicadores más usados en análisis técnico.
Mide la **velocidad y magnitud** de los movimientos de precio en una escala de 0 a 100.

**¿Cómo se interpreta?**
- **RSI > 70** → Zona de **sobrecompra** — el activo subió mucho muy rápido, podría corregir
- **RSI < 30** → Zona de **sobreventa** — el activo bajó mucho, podría rebotar
- **RSI entre 30-70** → Zona neutral, sin señal clara

**¿Cómo se calcula?**
> RSI = 100 - (100 / (1 + (ganancia promedio / pérdida promedio)))

Se calcula con los últimos **14 días** por defecto.

⚠️ **Importante:** El RSI no predice el futuro. Un RSI alto puede mantenerse alto durante semanas en una tendencia alcista fuerte.
        """)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["rsi"],
            line=dict(color=color, width=2), name="RSI"))
        fig.add_hline(y=70, line_dash="dash", line_color="red",
            annotation_text="Sobrecompra (70)")
        fig.add_hline(y=30, line_dash="dash", line_color="green",
            annotation_text="Sobreventa (30)")
        fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.05, line_width=0)
        fig.add_hrect(y0=0,  y1=30,  fillcolor="green", opacity=0.05, line_width=0)
        fig.update_layout(height=350, yaxis=dict(range=[0,100]),
            title=f"RSI (14 días) — {coin_name}")
        st.plotly_chart(fig, use_container_width=True)

        last_rsi = df["rsi"].iloc[-1]
        icon, msg = rsi_color(last_rsi)
        st.info(f"**RSI actual de {coin_name}: {last_rsi:.1f}** {icon} — {msg}")

    # ── LECCIÓN 2: MACD ───────────────────────────────────────────────────────
    elif leccion.startswith("2"):
        st.subheader("📘 MACD — Convergencia y Divergencia de Medias Móviles")
        st.markdown("""
El **MACD** mide la diferencia entre dos medias móviles exponenciales (EMA) del precio.
Es útil para identificar cambios de **momentum** y posibles cambios de tendencia.

**Componentes:**
- **Línea MACD** = EMA 12 días − EMA 26 días
- **Línea de señal** = EMA 9 días del MACD
- **Histograma** = MACD − Señal (la barra que ves en el gráfico)

**¿Cómo se interpreta?**
- **Histograma positivo (verde)** → momentum alcista, el precio tiene fuerza al alza
- **Histograma negativo (rojo)** → momentum bajista, el precio tiene fuerza a la baja
- **Cruce de MACD sobre la señal** → señal de posible alza
- **Cruce de MACD bajo la señal** → señal de posible baja

⚠️ **Importante:** El MACD es un indicador rezagado — reacciona al precio, no lo predice.
        """)

        colors_hist = [color if v >= 0 else "#E24B4A" for v in df_plot["macd_hist"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_plot["date"], y=df_plot["macd_hist"],
            marker_color=colors_hist, name="Histograma"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["macd"],
            line=dict(color="white", width=1.5), name="MACD"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["macd_signal"],
            line=dict(color="orange", width=1.5, dash="dot"), name="Señal"))
        fig.update_layout(height=350, title=f"MACD — {coin_name}",
            hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        last_hist = df["macd_hist"].iloc[-1]
        icon, msg = macd_color(last_hist)
        st.info(f"**MACD actual de {coin_name}: {last_hist:.4f}** {icon} — {msg}")

    # ── LECCIÓN 3: MEDIAS MÓVILES ─────────────────────────────────────────────
    elif leccion.startswith("3"):
        st.subheader("📘 Medias Móviles — MA y Golden Cross")
        st.markdown("""
Una **media móvil (MA)** suaviza el precio calculando el promedio de los últimos N días.
Ayuda a identificar la **tendencia** eliminando el ruido del mercado.

**Tipos más comunes:**
- **MA 7 días** → corto plazo, muy sensible a cambios recientes
- **MA 30 días** → mediano plazo, más suave
- **MA 50 días** → largo plazo, indica tendencia general

**Golden Cross y Death Cross:**
- **Golden Cross** 🟢 → MA corta cruza hacia arriba la MA larga → señal alcista
- **Death Cross** 🔴 → MA corta cruza hacia abajo la MA larga → señal bajista

⚠️ **Importante:** Las medias móviles son rezagadas. En mercados laterales generan muchas señales falsas.
        """)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["close_price"],
            line=dict(color=color, width=2), name="Precio"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma_7"],
            line=dict(color="white", width=1.5, dash="dot"), name="MA 7d"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma_30"],
            line=dict(color="orange", width=1.5, dash="dash"), name="MA 30d"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["ma_50"],
            line=dict(color="gray", width=1.5), name="MA 50d"))
        fig.update_layout(height=400, title=f"Medias Móviles — {coin_name}",
            hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig, use_container_width=True)

        ma7  = df["ma_7"].iloc[-1]
        ma30 = df["ma_30"].iloc[-1]
        if ma7 > ma30:
            st.success(f"**MA 7d (${ma7:,.2f}) está SOBRE MA 30d (${ma30:,.2f})** 🟢 — tendencia alcista de corto plazo")
        else:
            st.error(f"**MA 7d (${ma7:,.2f}) está BAJO MA 30d (${ma30:,.2f})** 🔴 — tendencia bajista de corto plazo")

    # ── LECCIÓN 4: BOLLINGER ──────────────────────────────────────────────────
    elif leccion.startswith("4"):
        st.subheader("📘 Bandas de Bollinger — Volatilidad del mercado")
        st.markdown("""
Las **Bandas de Bollinger** son tres líneas que se dibujan alrededor del precio:
- **Banda media** = Media móvil de 20 días
- **Banda superior** = Banda media + 2 desviaciones estándar
- **Banda inferior** = Banda media − 2 desviaciones estándar

**¿Cómo se interpretan?**
- Cuando las bandas se **expanden** → alta volatilidad, movimientos grandes
- Cuando las bandas se **contraen (squeeze)** → baja volatilidad, posible movimiento fuerte próximo
- Precio cerca de la **banda superior** → posible sobrecompra
- Precio cerca de la **banda inferior** → posible sobreventa

⚠️ **Importante:** El precio puede "caminar" a lo largo de una banda durante tendencias fuertes.
        """)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["bb_upper"],
            line=dict(color="rgba(150,150,150,0.5)", width=1), name="Banda superior"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["bb_lower"],
            fill="tonexty", fillcolor="rgba(150,150,150,0.1)",
            line=dict(color="rgba(150,150,150,0.5)", width=1), name="Banda inferior"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["bb_mid"],
            line=dict(color="gray", width=1, dash="dash"), name="MA 20d"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["close_price"],
            line=dict(color=color, width=2), name="Precio"))
        fig.update_layout(height=400, title=f"Bandas de Bollinger — {coin_name}",
            hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        last_price = df["close_price"].iloc[-1]
        last_upper = df["bb_upper"].iloc[-1]
        last_lower = df["bb_lower"].iloc[-1]
        icon, msg = bb_color(last_price, last_upper, last_lower)
        st.info(f"**Situación actual** {icon} — {msg}")

    # ── LECCIÓN 5: VOLUMEN ────────────────────────────────────────────────────
    elif leccion.startswith("5"):
        st.subheader("📘 Volumen — El combustible del mercado")
        st.markdown("""
El **volumen** es la cantidad de una criptomoneda que se compró y vendió en un período.
Es uno de los indicadores más importantes porque **confirma o desmiente** los movimientos de precio.

**Principios clave:**
- **Precio sube + Volumen alto** → movimiento fuerte y confiable ✅
- **Precio sube + Volumen bajo** → movimiento débil, podría revertirse ⚠️
- **Precio baja + Volumen alto** → venta masiva, señal bajista fuerte 🔴
- **Volumen relativo > 1.5x** → actividad inusual, algo está pasando

**Volumen relativo:**
> Volumen de hoy / Promedio de volumen de los últimos 7 días

Un valor de 2.0 significa que hoy se operó el doble de lo normal.
        """)

        colors_vol = [color if r >= 0 else "#E24B4A" for r in df_plot["return_1d"].fillna(0)]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_plot["date"], y=df_plot["volume"]/1e9,
            marker_color=colors_vol, name="Volumen (billions)"))
        fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["volume_ma_7"]/1e9,
            line=dict(color="white", width=1.5, dash="dot"), name="Promedio 7d"))
        fig.update_layout(height=350, title=f"Volumen — {coin_name}",
            yaxis_title="Volumen (USD Billions)")
        st.plotly_chart(fig, use_container_width=True)

        vr = df["volume_ratio"].iloc[-1]
        if vr > 1.5:
            st.warning(f"**Volumen relativo actual: {vr:.2f}x** ⚠️ — Actividad inusualmente alta")
        else:
            st.info(f"**Volumen relativo actual: {vr:.2f}x** — Actividad normal")

    disclaimer()

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — SIMULADOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Simulador de estrategias":
    st.title("🎯 Simulador de estrategias")
    st.caption("Backtesting educativo — probá estrategias en datos históricos sin dinero real.")

    df = load_data(symbol)

    st.info("Este simulador aplica una estrategia simple al historial de precios y muestra qué habría pasado. **No garantiza resultados futuros.**")

    estrategia = st.selectbox("Elegí una estrategia:", [
        "RSI — Comprar en sobreventa, vender en sobrecompra",
        "Golden Cross — MA 7d cruza MA 30d",
        "MACD — Cruce de señal",
    ])

    inversion = st.number_input("Inversión inicial (USD)", min_value=100, max_value=10000, value=1000, step=100)
    days = st.slider("Período a simular (días)", 30, 365, 180)
    df_sim = df.tail(days).copy().reset_index(drop=True)

    # Generar señales
    df_sim["signal"] = 0
    if estrategia.startswith("RSI"):
        df_sim.loc[df_sim["rsi"] < 30, "signal"] = 1   # comprar
        df_sim.loc[df_sim["rsi"] > 70, "signal"] = -1  # vender
    elif estrategia.startswith("Golden"):
        df_sim["cross"] = (df_sim["ma_7"] > df_sim["ma_30"]).astype(int)
        df_sim["signal"] = df_sim["cross"].diff().fillna(0)
    elif estrategia.startswith("MACD"):
        df_sim["macd_cross"] = (df_sim["macd"] > df_sim["macd_signal"]).astype(int)
        df_sim["signal"] = df_sim["macd_cross"].diff().fillna(0)

    # Simular portfolio
    cash     = inversion
    holdings = 0
    portfolio_values = []
    buy_signals  = []
    sell_signals = []

    for i, row in df_sim.iterrows():
        price = row["close_price"]
        if row["signal"] == 1 and cash > 0:
            holdings = cash / price
            cash = 0
            buy_signals.append((row["date"], price))
        elif row["signal"] == -1 and holdings > 0:
            cash = holdings * price
            holdings = 0
            sell_signals.append((row["date"], price))
        portfolio_values.append(cash + holdings * price)

    df_sim["portfolio"] = portfolio_values
    final_value  = portfolio_values[-1]
    total_return = (final_value - inversion) / inversion * 100
    hodl_return  = (df_sim["close_price"].iloc[-1] / df_sim["close_price"].iloc[0] - 1) * 100

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Inversión inicial", f"${inversion:,.2f}")
    c2.metric("Valor final (estrategia)", f"${final_value:,.2f}", f"{total_return:+.1f}%")
    c3.metric("Retorno HODL", f"{hodl_return:+.1f}%", help="Qué habrías ganado simplemente comprando y no vendiendo")
    c4.metric("Operaciones", f"{len(buy_signals) + len(sell_signals)}")

    # Gráfico
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_sim["date"], y=df_sim["close_price"] / df_sim["close_price"].iloc[0] * inversion,
        line=dict(color="gray", width=1, dash="dash"), name="HODL"))
    fig.add_trace(go.Scatter(x=df_sim["date"], y=df_sim["portfolio"],
        line=dict(color=COIN_COLORS[symbol], width=2), name="Estrategia"))

    for date, price in buy_signals:
        portfolio_at_buy = df_sim.loc[df_sim["date"] == date, "portfolio"]
        if not portfolio_at_buy.empty:
            fig.add_trace(go.Scatter(x=[date], y=[portfolio_at_buy.iloc[0]],
                mode="markers", marker=dict(color="green", size=10, symbol="triangle-up"),
                name="Compra", showlegend=len(buy_signals)==1))

    for date, price in sell_signals:
        portfolio_at_sell = df_sim.loc[df_sim["date"] == date, "portfolio"]
        if not portfolio_at_sell.empty:
            fig.add_trace(go.Scatter(x=[date], y=[portfolio_at_sell.iloc[0]],
                mode="markers", marker=dict(color="red", size=10, symbol="triangle-down"),
                name="Venta", showlegend=len(sell_signals)==1))

    fig.update_layout(height=400, title=f"Simulación: {estrategia[:30]}... vs HODL",
        yaxis_title="Valor del portfolio (USD)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.warning("📌 **Lección importante:** El backtesting muestra cómo habría funcionado una estrategia en el PASADO. Los mercados cambian constantemente — los resultados pasados no garantizan resultados futuros. Esto es solo educativo.")
    disclaimer()

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — QUIZ
# ══════════════════════════════════════════════════════════════════════════════
elif page == "❓ Quiz — ¿Qué aprendiste?":
    st.title("❓ Quiz — ¿Cuánto aprendiste?")
    st.caption("Respondé las preguntas para evaluar tu comprensión de análisis técnico.")

    preguntas = [
        {
            "pregunta": "¿Qué significa un RSI de 80?",
            "opciones": ["El activo está en zona de sobreventa", "El activo está en zona de sobrecompra", "No hay señal clara", "El volumen es muy alto"],
            "correcta": 1,
            "explicacion": "Un RSI > 70 indica **sobrecompra** — el activo subió mucho en poco tiempo y podría estar caro. Sin embargo, en tendencias alcistas fuertes el RSI puede permanecer alto por semanas."
        },
        {
            "pregunta": "¿Qué es un 'Golden Cross'?",
            "opciones": ["Cuando el precio supera la banda superior de Bollinger", "Cuando el MACD cruza su línea de señal hacia arriba", "Cuando la MA de corto plazo cruza hacia arriba la MA de largo plazo", "Cuando el volumen supera el promedio"],
            "correcta": 2,
            "explicacion": "El **Golden Cross** ocurre cuando una media móvil de corto plazo (ej: MA 7d) cruza hacia arriba una de largo plazo (ej: MA 30d). Se considera una señal alcista."
        },
        {
            "pregunta": "¿Qué indica el histograma del MACD en rojo (negativo)?",
            "opciones": ["Momentum alcista fuerte", "Alta volatilidad", "Momentum bajista", "El precio está en sobreventa"],
            "correcta": 2,
            "explicacion": "El histograma del MACD en negativo indica que el **momentum es bajista** — la línea MACD está por debajo de la línea de señal. Cuanto más negativo, más fuerte el momentum bajista."
        },
        {
            "pregunta": "¿Qué significa que las Bandas de Bollinger se contraigan (squeeze)?",
            "opciones": ["El precio va a subir", "El precio va a bajar", "La volatilidad es baja y podría venir un movimiento fuerte", "El volumen está muy alto"],
            "correcta": 2,
            "explicacion": "Cuando las bandas se contraen (**squeeze**), indica que la **volatilidad es baja**. Históricamente, períodos de baja volatilidad suelen preceder movimientos grandes — pero no se puede saber la dirección."
        },
        {
            "pregunta": "Si el precio sube con volumen muy bajo, ¿qué sugiere esto?",
            "opciones": ["El movimiento es fuerte y confiable", "El movimiento es débil y podría revertirse", "Es una señal de compra muy fuerte", "El RSI va a subir"],
            "correcta": 1,
            "explicacion": "**Precio subiendo con volumen bajo** sugiere que el movimiento no tiene mucha convicción detrás — pocos traders están participando. Este tipo de movimiento es más susceptible a revertirse."
        },
        {
            "pregunta": "¿Qué período de días usa el RSI por defecto?",
            "opciones": ["7 días", "20 días", "14 días", "30 días"],
            "correcta": 2,
            "explicacion": "El RSI estándar usa **14 períodos** (días en un gráfico diario). Fue definido así por su creador, J. Welles Wilder, en 1978. Períodos más cortos dan más señales pero más falsas."
        },
        {
            "pregunta": "¿Cuál de estos NO es un componente del MACD?",
            "opciones": ["Línea MACD", "Línea de señal", "Histograma", "Índice de volatilidad"],
            "correcta": 3,
            "explicacion": "El MACD tiene tres componentes: la **línea MACD** (diferencia de EMAs), la **línea de señal** (EMA del MACD) y el **histograma** (diferencia entre ambas). El índice de volatilidad no forma parte del MACD."
        },
        {
            "pregunta": "¿Qué significa un RSI de 25?",
            "opciones": ["Sobrecompra — el precio podría bajar", "Sobreventa — el precio podría rebotar", "Tendencia alcista fuerte", "Volumen inusualmente alto"],
            "correcta": 1,
            "explicacion": "Un RSI < 30 indica **sobreventa** — el activo bajó mucho en poco tiempo. Algunos traders lo interpretan como oportunidad de compra, pero el precio puede seguir bajando."
        },
        {
            "pregunta": "¿Qué mide el 'volumen relativo'?",
            "opciones": ["El precio dividido por el volumen", "El volumen de hoy comparado con el promedio reciente", "La volatilidad del mercado", "La capitalización de mercado"],
            "correcta": 1,
            "explicacion": "El **volumen relativo** compara el volumen actual con el promedio de un período reciente (generalmente 7-20 días). Un valor de 2.0 significa que hoy se operó el doble de lo normal — señal de actividad inusual."
        },
        {
            "pregunta": "¿Por qué el backtesting pasado no garantiza resultados futuros?",
            "opciones": ["Porque los cálculos pueden tener errores", "Porque los mercados cambian y las condiciones del pasado no se repiten exactamente", "Porque el RSI no es confiable", "Porque el volumen siempre cambia"],
            "correcta": 1,
            "explicacion": "Los mercados son dinámicos — las condiciones económicas, regulaciones, sentimiento y tecnología cambian constantemente. Una estrategia que funcionó en el pasado puede no funcionar en el futuro."
        },
    ]

    if "respuestas" not in st.session_state:
        st.session_state.respuestas = {}
        st.session_state.enviado = False

    if not st.session_state.enviado:
        with st.form("quiz_form"):
            for i, p in enumerate(preguntas):
                st.markdown(f"**{i+1}. {p['pregunta']}**")
                resp = st.radio("", p["opciones"], key=f"q{i}", index=None,
                                label_visibility="collapsed")
                st.session_state.respuestas[i] = resp
                st.divider()

            submitted = st.form_submit_button("✅ Ver resultados", use_container_width=True)
            if submitted:
                st.session_state.enviado = True
                st.rerun()
    else:
        correctas = 0
        for i, p in enumerate(preguntas):
            resp = st.session_state.respuestas.get(i)
            correcta_text = p["opciones"][p["correcta"]]
            es_correcta = resp == correcta_text

            if es_correcta:
                correctas += 1
                st.success(f"**{i+1}. {p['pregunta']}** ✅ Correcto: {correcta_text}")
            else:
                st.error(f"**{i+1}. {p['pregunta']}** ❌ Tu respuesta: {resp or 'Sin respuesta'}✅ Correcta: {correcta_text}")

            st.caption(f"💡 {p['explicacion']}")
            st.divider()

        puntaje = correctas / len(preguntas) * 100
        st.subheader(f"🎯 Puntaje final: {correctas}/{len(preguntas)} ({puntaje:.0f}%)")

        if puntaje >= 80:
            st.balloons()
            st.success("¡Excelente! Dominás los conceptos básicos de análisis técnico.")
        elif puntaje >= 60:
            st.warning("Bien, pero te recomendamos repasar las lecciones donde tuviste errores.")
        else:
            st.error("Revisá las lecciones antes de volver a intentar. ¡El análisis técnico requiere práctica!")

        if st.button("🔄 Intentar de nuevo"):
            st.session_state.respuestas = {}
            st.session_state.enviado = False
            st.rerun()

    disclaimer()
