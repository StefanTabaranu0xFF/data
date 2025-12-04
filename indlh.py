#!/usr/bin/env python3
import requests
import pandas as pd
import ta
import argparse
import json
import math
import sys
import numpy as np

def to_ms(ts):
    if ts is None:
        return None
    ts = int(ts)
    return ts * 1000 if ts < 10_000_000_000 else ts

def i(x, default=0):
    """Int safe: float -> int (fără zecimale)."""
    try:
        if x is None:
            return default
        x = float(x)
        if not math.isfinite(x):
            return default
        return int(round(x))
    except Exception:
        return default

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Binance candles + indicatori + semnal (ieșiri doar întregi).")
parser.add_argument("--symbol", type=str, required=True, help="Ex: BTCUSDT")
parser.add_argument("--interval", type=str, default="4h", help="Ex: 1h, 4h, 1d")
parser.add_argument("--start", type=int, default=0, help="Index de start în setul de lumânări")
parser.add_argument("--count", type=int, default=20, help="Câte rânduri să afișeze")
parser.add_argument("--output", type=str, default="output.txt", help="Fișierul în care se adaugă rezultatul")
parser.add_argument("--limit", type=int, default=1000, help="Câte lumânări să ia (max 1000)")
parser.add_argument("--from_timestamp", type=int, default=None, help="Epoch sec sau ms (inclusiv)")
parser.add_argument("--to_timestamp", type=int, default=None, help="Epoch sec sau ms (exclusiv)")
args = parser.parse_args()

# -----------------------------------------------------------------------------
# FETCH
# -----------------------------------------------------------------------------
start_ms = to_ms(args.from_timestamp)
end_ms = to_ms(args.to_timestamp)

params = {
    "symbol": args.symbol,
    "interval": args.interval,
    "limit": max(1, min(int(args.limit), 1000)),
}
if start_ms is not None:
    params["startTime"] = start_ms
if end_ms is not None:
    params["endTime"] = end_ms

url = "https://api.binance.com/api/v3/klines"
response = requests.get(url, params=params, timeout=30)
response.raise_for_status()
data = response.json()

if not data:
    msg = f"\n[{args.symbol}] Nu am primit date de la Binance.\n"
    with open(args.output, "a") as f:
        f.write(msg)
    sys.exit(0)

# -----------------------------------------------------------------------------
# DATAFRAME
# -----------------------------------------------------------------------------
df = pd.DataFrame(data, columns=[
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
])

for col in ["open", "high", "low", "close", "volume"]:
    df[col] = df[col].astype(float)

# -----------------------------------------------------------------------------
# INDICATORI
# -----------------------------------------------------------------------------
df['rsi'] = ta.momentum.RSIIndicator(close=df['close']).rsi()
macd = ta.trend.MACD(close=df['close'])
df['macd'] = macd.macd()
df['macd_signal'] = macd.macd_signal()
df['sma'] = ta.trend.SMAIndicator(close=df['close'], window=20).sma_indicator()
bb = ta.volatility.BollingerBands(close=df['close'])
df['bb_upper'] = bb.bollinger_hband()
df['bb_lower'] = bb.bollinger_lband()
df['bb_middle'] = bb.bollinger_mavg()
stoch = ta.momentum.StochasticOscillator(high=df['high'], low=df['low'], close=df['close'])
df['stoch_k'] = stoch.stoch()
df['stoch_d'] = stoch.stoch_signal()
df['atr'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close']).average_true_range()
df['obv'] = ta.volume.OnBalanceVolumeIndicator(close=df['close'], volume=df['volume']).on_balance_volume()
df['mfi'] = ta.volume.MFIIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['volume']).money_flow_index()
df['williams_r'] = ta.momentum.WilliamsRIndicator(high=df['high'], low=df['low'], close=df['close']).williams_r()
df['cci'] = ta.trend.CCIIndicator(high=df['high'], low=df['low'], close=df['close']).cci()
df['vwap'] = ta.volume.VolumeWeightedAveragePrice(
    high=df['high'], low=df['low'], close=df['close'], volume=df['volume']
).volume_weighted_average_price()
df['roc'] = ta.momentum.ROCIndicator(close=df['close']).roc()

# -----------------------------------------------------------------------------
# OUTPUT (NUMAI ÎNTREGI)
# -----------------------------------------------------------------------------
start = max(0, int(args.start))
end_idx = min(start + int(args.count), len(df) - 1)

cols = [
    "open_time", "open", "close", "low", "high", "rsi", "macd", "macd_signal", "sma",
    "bb_upper", "bb_lower", "stoch_k", "stoch_d", "atr", "obv", "mfi",
    "williams_r", "cci", "vwap", "roc"
]

# Copie din care generăm valori întregi
df_int = df.copy()
for c in cols:
    df_int[c] = df_int[c].apply(i)

output_lines = []
output_lines.append(f"\n=== SIGNAL {args.symbol} ({args.interval}) ===\n")
output_lines.append(df_int.loc[start:end_idx, cols].to_string(index=True))

# -----------------------------------------------------------------------------
# SEMNAL (calculăm în float, dar Afișăm ÎNTREG)
# -----------------------------------------------------------------------------
entry_price_f = float(df.loc[end_idx, 'close'])
entry_price = i(entry_price_f)

future_slice = df.iloc[end_idx + 1:end_idx + 9]
have_future = not future_slice.empty

if have_future:
    next8_low_f = float(np.nanmin(future_slice['low'].values)) if future_slice['low'].notna().any() else float('nan')
    next8_high_f = float(np.nanmax(future_slice['high'].values)) if future_slice['high'].notna().any() else float('nan')
else:
    next8_low_f = float('nan')
    next8_high_f = float('nan')

next8_low = i(next8_low_f) if math.isfinite(next8_low_f) else 0
next8_high = i(next8_high_f) if math.isfinite(next8_high_f) else 0

output_lines.append(f"\nLast closing price: {entry_price}")
if have_future and math.isfinite(next8_low_f) and math.isfinite(next8_high_f):
    output_lines.append(f"Next 8-candle low: {next8_low}")
    output_lines.append(f"Next 8-candle high: {next8_high}\n")
else:
    output_lines.append("Next 8-candle low/high: Not enough data\n")

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

if have_future and math.isfinite(next8_low_f) and math.isfinite(next8_high_f):
    upside_f = max(0.0, next8_high_f - entry_price_f)
    downside_f = max(0.0, entry_price_f - next8_low_f)
    total_range = upside_f + downside_f if (upside_f + downside_f) > 0 else 1e-9
    edge = abs(upside_f - downside_f) / total_range
    confidence_f = float(clamp(edge, 0.05, 0.99))

    rsi_here = df.loc[end_idx, 'rsi']
    macd_here = df.loc[end_idx, 'macd']

    if upside_f >= downside_f:
        signal = "Long"
        profit_price_f = next8_high_f
        stop_loss_f = next8_low_f
        reasoning = (
            f"Upside ({i(upside_f)}) ≥ downside ({i(downside_f)}); Long.\n"
            f"MACD={i(macd_here)}, RSI={i(rsi_here)}"
        )
    else:
        signal = "Short"
        profit_price_f = next8_low_f
        stop_loss_f = next8_high_f
        reasoning = (
            f"Downside ({i(downside_f)}) > upside ({i(upside_f)}); Short.\n"
            f"MACD={i(macd_here)}, RSI={i(rsi_here)}"
        )
else:
    atr_f = float(df.loc[end_idx, 'atr']) if pd.notna(df.loc[end_idx, 'atr']) else 0.0
    band_f = max(atr_f, entry_price_f * 0.002)
    signal = "Wait"
    profit_price_f = entry_price_f + band_f
    stop_loss_f = entry_price_f - band_f
    confidence_f = 0.05
    reasoning = "Insufficient data pentru fereastra de 8 lumânări; Wait."

# Reasoning
output_lines.append("\nReasoning:\n" + reasoning)

# JSON strict fără zecimale
signal_obj = {
    "signal": signal,
    "entry_price": i(entry_price_f),
    "profit_price": i(profit_price_f),
    "stop_loss": i(stop_loss_f),
    "confidence_score": i(confidence_f * 100)  # ex: 0.73 -> 73
}
output_lines.append("\n" + json.dumps(signal_obj, ensure_ascii=False) + "\n")

# -----------------------------------------------------------------------------
# SCRIE ÎN FIȘIER
# -----------------------------------------------------------------------------
with open(args.output, "a") as f:
    f.write("\n".join(output_lines))
