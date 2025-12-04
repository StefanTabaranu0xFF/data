#!/usr/bin/env python3
import argparse
from pathlib import Path

import requests
import pandas as pd
import numpy as np
import ta

# -------------------- CLI --------------------
parser = argparse.ArgumentParser(description="Generează episoade de trading text pentru LLM din lumânări Binance.")
parser.add_argument("--symbol", type=str, required=True, help="Ex: BTCUSDT")
parser.add_argument("--interval", type=str, default="4h", help="Ex: 1h, 4h, 1d")
parser.add_argument("--from_timestamp", type=int, help="Timestamp ms de start (opțional)")
parser.add_argument("--past", type=int, default=2, help="Număr de lumânări în context")
parser.add_argument("--horizon", type=int, default=16, help="Orizontul de decizie (lumânări viitoare)")
parser.add_argument("--tp", type=float, default=0.01, help="Take-profit fracțional (0.01 = 1%)")
parser.add_argument("--sl", type=float, default=0.01, help="Stop-loss fracțional (0.01 = 1%)")
parser.add_argument("--min_move", type=float, default=0.003, help="Mișcare minimă netă pentru a nu eticheta Wait")
parser.add_argument("--episodes_out", type=str, default="episodes.txt", help="Fișier text cu episoade")
parser.add_argument("--max_episodes", type=int, default=1000000, help="Număr maxim de episoade")
args = parser.parse_args()

# -------------------- Fetch data --------------------
base_url = f"https://api.binance.com/api/v3/klines?symbol={args.symbol}&interval={args.interval}&limit=1000"
url = f"{base_url}&startTime={args.from_timestamp}" if args.from_timestamp else base_url
response = requests.get(url)
response.raise_for_status()
data = response.json()

df = pd.DataFrame(data, columns=[
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
])

df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
df = df.astype({
    "open": float, "high": float, "low": float,
    "close": float, "volume": float
})

# -------------------- Indicators --------------------
df["rsi"] = ta.momentum.RSIIndicator(close=df["close"]).rsi()
macd = ta.trend.MACD(close=df["close"])
df["macd"] = macd.macd()
df["macd_signal"] = macd.macd_signal()
df["sma20"] = ta.trend.SMAIndicator(close=df["close"], window=20).sma_indicator()
bb = ta.volatility.BollingerBands(close=df["close"])
df["bb_upper"] = bb.bollinger_hband()
df["bb_lower"] = bb.bollinger_lband()
df["bb_mid"] = bb.bollinger_mavg()
stoch = ta.momentum.StochasticOscillator(high=df["high"], low=df["low"], close=df["close"])
df["stoch_k"] = stoch.stoch()
df["stoch_d"] = stoch.stoch_signal()
df["atr"] = ta.volatility.AverageTrueRange(high=df["high"], low=df["low"], close=df["close"]).average_true_range()
df["obv"] = ta.volume.OnBalanceVolumeIndicator(close=df["close"], volume=df["volume"]).on_balance_volume()
df["mfi"] = ta.volume.MFIIndicator(high=df["high"], low=df["low"], close=df["close"], volume=df["volume"]).money_flow_index()
df["williams_r"] = ta.momentum.WilliamsRIndicator(high=df["high"], low=df["low"], close=df["close"]).williams_r()
df["cci"] = ta.trend.CCIIndicator(high=df["high"], low=df["low"], close=df["close"]).cci()
df["vwap"] = ta.volume.VolumeWeightedAveragePrice(
    high=df["high"], low=df["low"], close=df["close"], volume=df["volume"]
).volume_weighted_average_price()
df["roc"] = ta.momentum.ROCIndicator(close=df["close"]).roc()

df = df.dropna().reset_index(drop=True)

# -------------------- Feature columns --------------------
FEATURE_COLS = [
    "open_time",
    "open","high","low","close","volume",
    "rsi","macd","macd_signal","sma20",
    "bb_upper","bb_lower","bb_mid",
    "stoch_k","stoch_d","atr","obv","mfi",
    "williams_r","cci","vwap","roc"
]

# -------------------- Helper functions --------------------
def _both_hit_same_bar_long(entry, high, low, tp_price, sl_price):
    # euristică: alege ținta mai apropiată ca distanță relativă
    d_up = (tp_price - entry) / entry
    d_dn = (entry - sl_price) / entry
    return "TP" if d_up <= d_dn else "SL"

def _both_hit_same_bar_short(entry, high, low, tp_price, sl_price):
    # pentru short: TP jos, SL sus
    d_tp = (entry - tp_price) / entry
    d_sl = (sl_price - entry) / entry
    return "TP" if d_tp <= d_sl else "SL"

def first_hit_long(entry, highs, lows, tp, sl):
    """
    Long:
      TP când high >= entry*(1+tp)
      SL când low <= entry*(1-sl)
    Returnează (outcome, k, exit_price) unde k este offsetul (0-based) în orizont.
    """
    tp_price = entry * (1 + tp)
    sl_price = entry * (1 - sl)
    for k, (h, l) in enumerate(zip(highs, lows)):
        hit_tp = (h >= tp_price)
        hit_sl = (l <= sl_price)
        if hit_tp and hit_sl:
            pick = _both_hit_same_bar_long(entry, h, l, tp_price, sl_price)
            return (pick, k, tp_price if pick == "TP" else sl_price)
        if hit_tp:
            return ("TP", k, tp_price)
        if hit_sl:
            return ("SL", k, sl_price)
    return ("EOD", len(highs)-1, None)  # nimic atins până la final

def first_hit_short(entry, highs, lows, tp, sl):
    """
    Short:
      TP când low <= entry*(1-tp)
      SL când high >= entry*(1+sl)
    """
    tp_price = entry * (1 - tp)
    sl_price = entry * (1 + sl)
    for k, (h, l) in enumerate(zip(highs, lows)):
        hit_tp = (l <= tp_price)
        hit_sl = (h >= sl_price)
        if hit_tp and hit_sl:
            pick = _both_hit_same_bar_short(entry, h, l, tp_price, sl_price)
            return (pick, k, tp_price if pick == "TP" else sl_price)
        if hit_tp:
            return ("TP", k, tp_price)
        if hit_sl:
            return ("SL", k, sl_price)
    return ("EOD", len(highs)-1, None)

def decide_action(entry, highs, lows, close_end, tp, sl, min_move):
    # Păstrăm logica ta de etichetare
    # Dacă TP/SL Long se lovește înainte de SL/TP, sugerăm Long/Short
    # altfel folosim mișcarea netă față de entry
    outcome_long, _, _ = first_hit_long(entry, highs, lows, tp, sl)
    if outcome_long == "TP":
        return "Long"
    if outcome_long == "SL":
        return "Short"
    ret = (close_end - entry) / entry
    if ret >= min_move:
        return "Long"
    if ret <= -min_move:
        return "Short"
    return "Wait"

def pct_pnl_long(entry, exit_price):
    return (exit_price - entry) / entry

def pct_pnl_short(entry, exit_price):
    return (entry - exit_price) / entry

# -------------------- Generate episodes (TEXT) --------------------
N = len(df)
episodes_file = Path(args.episodes_out)
with episodes_file.open("a", encoding="utf-8") as fout:
    ep_id = 0
    # i = prima lumânare DUPĂ intrare; intrarea = close-ul lui (i-1)
    for i in range(args.past, N - args.horizon):
        if ep_id >= args.max_episodes:
            break

        entry_idx = i - 1
        entry = float(df.at[entry_idx, "close"])
        entry_time = df.at[entry_idx, "open_time"]

        # Orizontul: i .. i+horizon-1 (următoarele 'horizon' lumânări)
        highs = df.loc[i:i + args.horizon - 1, "high"].to_numpy(dtype=float)
        lows  = df.loc[i:i + args.horizon - 1, "low"].to_numpy(dtype=float)
        horizon_closes = df.loc[i:i + args.horizon - 1, "close"].to_numpy(dtype=float)
        close_end = float(horizon_closes[-1])

        min_low = float(np.min(lows))
        max_high = float(np.max(highs))

        # TP/SL niveluri pentru Long și Short
        tp_long_price = entry * (1 + args.tp)
        sl_long_price = entry * (1 - args.sl)
        tp_short_price = entry * (1 - args.tp)
        sl_short_price = entry * (1 + args.sl)

        # Simulare lovituri
        long_outcome, long_k, long_exit = first_hit_long(entry, highs, lows, args.tp, args.sl)
        short_outcome, short_k, short_exit = first_hit_short(entry, highs, lows, args.tp, args.sl)

        # Detalii ieșire + PnL
        if long_outcome == "EOD":
            long_exit_price = close_end
            long_exit_time = df.at[i + args.horizon - 1, "open_time"]
            long_pnl = pct_pnl_long(entry, long_exit_price)
        else:
            long_exit_price = long_exit
            long_exit_time = df.at[i + long_k, "open_time"]
            long_pnl = pct_pnl_long(entry, long_exit_price)

        if short_outcome == "EOD":
            short_exit_price = close_end
            short_exit_time = df.at[i + args.horizon - 1, "open_time"]
            short_pnl = pct_pnl_short(entry, short_exit_price)
        else:
            short_exit_price = short_exit
            short_exit_time = df.at[i + short_k, "open_time"]
            short_pnl = pct_pnl_short(entry, short_exit_price)

        # Context: ultimele 'past' lumânări, terminând cu lumânarea de intrare
        ctx_df = df.loc[i - args.past:i - 1, FEATURE_COLS].copy()
        ctx_df["open_time"] = ctx_df["open_time"].dt.strftime("%d %b %Y %H:%M UTC")
        ctx_csv = ctx_df.to_csv(index=False, header=True, float_format="%.1f")

        action = decide_action(entry, highs, lows, close_end, args.tp, args.sl, args.min_move)
        date_str = entry_time.strftime("%d %B %Y, %H:%M UTC")
        horizon_closes_str = ", ".join(f"{c:.1f}" for c in horizon_closes)

        # Scriere episod
        fout.write(f"Episode {ep_id+1}\n")
        fout.write("Context (last candles):\n")
        fout.write(ctx_csv)
        fout.write(f"Time: {date_str}\n")
        fout.write(f"Entry price: {entry:.1f}\n")
        fout.write(f"Horizon: {args.horizon}\n")
        fout.write(f"Long TP: {tp_long_price:.1f}  Long SL: {sl_long_price:.1f}\n")
        fout.write(f"Short TP: {tp_short_price:.1f}  Short SL: {sl_short_price:.1f}\n")
        fout.write(f"MinLow@horizon: {min_low:.1f}  MaxHigh@horizon: {max_high:.1f}\n")
        fout.write(f"Exit horizon close: {close_end:.1f}\n")

        fout.write(f"Long outcome: {long_outcome} | exit_price: {long_exit_price:.1f} | "
                   f"exit_time: {pd.to_datetime(long_exit_time).strftime('%d %b %Y %H:%M UTC')} | "
                   f"PnL: {100*long_pnl:.2f}%\n")

        fout.write(f"Short outcome: {short_outcome} | exit_price: {short_exit_price:.1f} | "
                   f"exit_time: {pd.to_datetime(short_exit_time).strftime('%d %b %Y %H:%M UTC')} | "
                   f"PnL: {100*short_pnl:.2f}%\n")

        fout.write(f"Action: {action} | Horizon closes: {horizon_closes_str}\n")
        fout.write("============================================================\n\n")

        ep_id += 1

print(f"Am scris {ep_id} episoade în {episodes_file}")
