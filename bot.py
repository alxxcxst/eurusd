import os
import time
import threading
from datetime import datetime
import pytz
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask

# ==========================================
# 1. CREDENCIALES TELEGRAM (100% desde Variables de Entorno)
# ==========================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
    raise RuntimeError(
        "Faltan las variables de entorno TELEGRAM_TOKEN y/o TELEGRAM_CHAT_ID en Render."
    )

# ==========================================
# 2. PARÁMETROS EXACTOS DE TU PINE SCRIPT (AMD FVG v9)
# ==========================================
SYMBOL = "EURUSD=X"
PIP_SIZE = 0.0001

ACC_LEN = 12
ACC_MAX_PCT = 0.50
MAX_WINDOW = 18

BODY_MULT = 1.3
MIN_FVG_PIP = 1.5

RRR = 2.0
SL_BUFFER = 4.0
MAX_TRADES = 3
STOP_ON_WIN = True
LIMIT_EXP = 12

NY_TZ = pytz.timezone("America/New_York")
MX_TZ = pytz.timezone("America/Mexico_City")

# Servidor web mínimo para mantener Render activo (Web Service)
app = Flask(__name__)

@app.route("/")
def health():
    return "EURUSD AMD FVG v9 Bot Activo", 200


def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "Markdown"
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()
    except Exception as e:
        print(f"[ERROR Telegram] {e}")


def is_in_session(dt_ny: datetime) -> bool:
    # Sesión 03:00 a 11:30 America/New_York
    mins = dt_ny.hour * 60 + dt_ny.minute
    return (3 * 60) <= mins < (11 * 60 + 30)


def fetch_candles() -> pd.DataFrame:
    df = yf.download(SYMBOL, period="5d", interval="15m", progress=False, auto_adjust=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna().copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df["ny_time"] = df.index.tz_convert(NY_TZ)
    # Descartar la vela actual que aún no cierra
    return df.iloc[:-1].copy()


def run_strategy_engine():
    print("Iniciando motor AMD + FVG v9...")
    send_telegram(
        "🤖 *Bot EURUSD AMD + FVG v9 Iniciado*\n"
        "• Temporalidad: `15m`\n"
        "• Ventana activa: `03:00 - 11:30 NY` (`02:00 - 10:30 Tampico`)\n"
        "• Reglas: Máx. 3 intentos/día | Stop on Win activo"
    )

    last_processed_bar = None

    while True:
        try:
            df = fetch_candles()
            if len(df) < 35:
                time.sleep(20)
                continue

            latest_bar_time = df.index[-1]
            if last_processed_bar == latest_bar_time:
                time.sleep(15)
                continue

            # Cálculos vectorizados previos
            df["body"] = (df["Close"] - df["Open"]).abs()
            df["avg_body"] = df["body"].rolling(20).mean()
            df["highest_acc"] = df["High"].rolling(ACC_LEN).max().shift(1)
            df["lowest_acc"] = df["Low"].rolling(ACC_LEN).min().shift(1)
            df["range_pct"] = ((df["highest_acc"] - df["lowest_acc"]) / df["lowest_acc"]) * 100.0

            # Simulación secuencial exacta de la máquina de estados
            current_day = None
            trades_today = 0
            won_today = False

            state = 0
            direction = 0
            bars_in_state = 0
            sweep_extremum = np.nan
            acc_high = np.nan
            acc_low = np.nan
            acc_mid = np.nan

            order_state = 0  # 0: Nada, 1: Limit pendiente, 2: Activada
            order_dir = 0
            pending_bars = 0
            entry_price = np.nan
            sl_price = np.nan
            tp_price = np.nan

            for i in range(25, len(df)):
                row = df.iloc[i]
                prev1 = df.iloc[i - 1]
                prev2 = df.iloc[i - 2]

                ny_dt = row["ny_time"]
                bar_day = ny_dt.date()
                is_last_bar = (i == len(df) - 1)

                if current_day != bar_day:
                    current_day = bar_day
                    trades_today = 0
                    won_today = False

                in_sess = is_in_session(ny_dt)
                can_trade = in_sess and (trades_today < MAX_TRADES) and (not STOP_ON_WIN or not won_today)

                if not in_sess:
                    state = 0

                # Paso 1: Detectar Barrido Real
                if can_trade and order_state == 0 and state == 0 and row["range_pct"] <= ACC_MAX_PCT:
                    if row["High"] > row["highest_acc"] and row["Close"] < row["highest_acc"]:
                        acc_high = row["highest_acc"]
                        acc_low = row["lowest_acc"]
                        acc_mid = (acc_high + acc_low) / 2.0
                        sweep_extremum = row["High"]
                        direction = -1
                        state = 1
                        bars_in_state = 0
                    elif row["Low"] < row["lowest_acc"] and row["Close"] > row["lowest_acc"]:
                        acc_high = row["highest_acc"]
                        acc_low = row["lowest_acc"]
                        acc_mid = (acc_high + acc_low) / 2.0
                        sweep_extremum = row["Low"]
                        direction = 1
                        state = 1
                        bars_in_state = 0

                # Paso 2: Confirmar Quiebre de Estructura
                if state == 1:
                    bars_in_state += 1
                    if direction == -1:
                        sweep_extremum = max(sweep_extremum, row["High"])
                        if row["Close"] < acc_mid:
                            state = 2
                    else:
                        sweep_extremum = min(sweep_extremum, row["Low"])
                        if row["Close"] > acc_mid:
                            state = 2
                    if bars_in_state > MAX_WINDOW:
                        state = 0

                # Paso 3: Gatillo FVG
                strong_body = prev1["body"] >= (prev1["avg_body"] * BODY_MULT)
                bull_fvg = (row["Low"] - prev2["High"]) >= (MIN_FVG_PIP * PIP_SIZE) and (prev1["Close"] > prev1["Open"]) and strong_body
                bear_fvg = (prev2["Low"] - row["High"]) >= (MIN_FVG_PIP * PIP_SIZE) and (prev1["Close"] < prev1["Open"]) and strong_body

                if state == 2 and direction == 1 and bull_fvg and can_trade and order_state == 0:
                    true_low = min(sweep_extremum, row["Low"], prev1["Low"], prev2["Low"])
                    e_price = row["Low"]
                    s_price = true_low - (SL_BUFFER * PIP_SIZE)
                    risk = abs(e_price - s_price)
                    if (4 * PIP_SIZE) <= risk <= (28 * PIP_SIZE):
                        entry_price = e_price
                        sl_price = s_price
                        tp_price = e_price + (risk * RRR)
                        order_state = 1
                        order_dir = 1
                        pending_bars = 0
                        state = 0

                        if is_last_bar:
                            pips_sl = risk / PIP_SIZE
                            mx_time = row.name.tz_convert(MX_TZ).strftime("%H:%M")
                            send_telegram(
                                f"🟢 *BUY LIMIT #{trades_today + 1} — EUR/USD (15m)*\n"
                                f"⏰ Cierre vela: `{mx_time} Tampico`\n"
                                f"━━━━━━━━━━━━━━━━━━━━\n"
                                f"📍 *Entrada:* `{entry_price:.5f}`\n"
                                f"🛑 *Stop Loss:* `{sl_price:.5f}` (`{pips_sl:.1f} pips`)\n"
                                f"🎯 *Take Profit:* `{tp_price:.5f}` (`+{pips_sl * RRR:.1f} pips`)\n"
                                f"━━━━━━━━━━━━━━━━━━━━\n"
                                f"⏳ *Expira en:* 3 horas (12 velas)\n"
                                f"📊 *Lotaje cuenta $4.99:* `0.10` micro"
                            )

                elif state == 2 and direction == -1 and bear_fvg and can_trade and order_state == 0:
                    true_high = max(sweep_extremum, row["High"], prev1["High"], prev2["High"])
                    e_price = row["High"]
                    s_price = true_high + (SL_BUFFER * PIP_SIZE)
                    risk = abs(s_price - e_price)
                    if (4 * PIP_SIZE) <= risk <= (28 * PIP_SIZE):
                        entry_price = e_price
                        sl_price = s_price
                        tp_price = e_price - (risk * RRR)
                        order_state = 1
                        order_dir = -1
                        pending_bars = 0
                        state = 0

                        if is_last_bar:
                            pips_sl = risk / PIP_SIZE
                            mx_time = row.name.tz_convert(MX_TZ).strftime("%H:%M")
                            send_telegram(
                                f"🔴 *SELL LIMIT #{trades_today + 1} — EUR/USD (15m)*\n"
                                f"⏰ Cierre vela: `{mx_time} Tampico`\n"
                                f"━━━━━━━━━━━━━━━━━━━━\n"
                                f"📍 *Entrada:* `{entry_price:.5f}`\n"
                                f"🛑 *Stop Loss:* `{sl_price:.5f}` (`{pips_sl:.1f} pips`)\n"
                                f"🎯 *Take Profit:* `{tp_price:.5f}` (`+{pips_sl * RRR:.1f} pips`)\n"
                                f"━━━━━━━━━━━━━━━━━━━━\n"
                                f"⏳ *Expira en:* 3 horas (12 velas)\n"
                                f"📊 *Lotaje cuenta $4.99:* `0.10` micro"
                            )

                # Paso 4: Seguimiento de órdenes
                if order_state == 1:
                    pending_bars += 1
                    filled = (order_dir == 1 and row["Low"] <= entry_price) or (order_dir == -1 and row["High"] >= entry_price)
                    missed_tp = (order_dir == 1 and row["High"] >= tp_price) or (order_dir == -1 and row["Low"] <= tp_price)

                    if filled:
                        order_state = 2
                        trades_today += 1
                        if is_last_bar:
                            send_telegram(f"▶️ *ORDEN ACTIVADA* en `{entry_price:.5f}` (Intento #{trades_today}/{MAX_TRADES})")
                    elif missed_tp or pending_bars > LIMIT_EXP:
                        order_state = 0
                        if is_last_bar:
                            send_telegram("✖️ *ORDEN LIMIT EXPIRADA (0R)* — Cancélala en MT5 si sigue pendiente.")

                elif order_state == 2:
                    hit_tp = (order_dir == 1 and row["High"] >= tp_price) or (order_dir == -1 and row["Low"] <= tp_price)
                    hit_sl = (order_dir == 1 and row["Low"] <= sl_price) or (order_dir == -1 and row["High"] >= sl_price)

                    if hit_sl:
                        order_state = 0
                        if is_last_bar:
                            send_telegram(f"❌ *STOP LOSS TOCADO (-1R)* en `{sl_price:.5f}`.")
                    elif hit_tp:
                        won_today = True
                        order_state = 0
                        if is_last_bar:
                            send_telegram(f"✅ *TAKE PROFIT TOCADO (+{RRR}R)* en `{tp_price:.5f}`.\n🛑 *Meta diaria cumplida (Stop on Win).*")

            last_processed_bar = latest_bar_time

        except Exception as e:
            print(f"[ERROR Motor] {e}")

        time.sleep(20)


# Arranca el motor tanto si se ejecuta con Python directo como con Gunicorn
_engine_started = False

def start_background_engine():
    global _engine_started
    if not _engine_started:
        _engine_started = True
        t = threading.Thread(target=run_strategy_engine, daemon=True)
        t.start()

start_background_engine()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
