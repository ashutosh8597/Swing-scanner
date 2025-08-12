# app.py
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import time, os
from datetime import datetime, timedelta
import ta
import mplfinance as mpf
from tqdm.auto import tqdm
import yaml

st.set_page_config(layout="wide", page_title="Swing Screener (Nifty500)")

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
SYMBOL_CSV = os.path.join(DATA_DIR, "nse500.csv")
CONFIG = os.path.join(BASE_DIR, "config.yaml")

# Load config
with open(CONFIG, "r") as f:
    cfg = yaml.safe_load(f)

# Helpers
def crores_to_rupees(crore: float) -> int:
    return int(crore * 1e7)

def load_symbols():
    if not os.path.exists(SYMBOL_CSV):
        st.error("Ticker list not found. Run scripts/fetch_nifty500.py or place data/nse500.csv (column 'Symbol').")
        return []
    df = pd.read_csv(SYMBOL_CSV)
    if 'Symbol' not in df.columns:
        st.error("data/nse500.csv must have a 'Symbol' column.")
        return []
    return [s.strip() + ".NS" if not s.strip().endswith(".NS") else s.strip() for s in df['Symbol'].astype(str).tolist()]

@st.cache_data(show_spinner=False)
def safe_download_bulk(tickers, period_days):
    out = {}
    BATCH = 60
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i+BATCH]
        try:
            df = yf.download(batch, period=f"{period_days}d", interval="1d", progress=False, auto_adjust=False)
        except Exception:
            df = None
        if isinstance(df, pd.DataFrame) and 'Close' in df.columns and isinstance(df['Close'], pd.DataFrame):
            closes = df['Close']; highs = df['High']; lows = df['Low']; opens = df['Open']; vols = df['Volume']
            for orig in batch:
                sym = orig.replace(".NS","")
                try:
                    sub = pd.DataFrame({
                        'Open': opens[orig].dropna(),
                        'High': highs[orig].dropna(),
                        'Low': lows[orig].dropna(),
                        'Close': closes[orig].dropna(),
                        'Volume': vols[orig].dropna().astype(int)
                    })
                    if not sub.empty:
                        out[sym] = sub
                except Exception:
                    continue
        else:
            for orig in batch:
                sym = orig.replace(".NS","")
                try:
                    sub = yf.download(orig, period=f"{period_days}d", interval="1d", progress=False, auto_adjust=False)
                    if sub.empty:
                        continue
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub.columns = [c[0] for c in sub.columns]
                    if set(['Open','High','Low','Close','Volume']).issubset(set(sub.columns)):
                        out[sym] = sub[['Open','High','Low','Close','Volume']].dropna()
                except Exception:
                    continue
    return out

# Indicator helpers
def compute_indicators(df):
    ind = pd.DataFrame(index=df.index)
    close = df['Close']; high = df['High']; low = df['Low']; vol = df['Volume']
    ind['ema20'] = close.ewm(span=20, adjust=False).mean()
    ind['ema50'] = close.ewm(span=50, adjust=False).mean()
    try:
        adx = ta.trend.ADXIndicator(high=high, low=low, close=close, window=14, fillna=True)
        ind['adx'] = adx.adx()
    except Exception:
        ind['adx'] = np.nan
    ind['roc20'] = close.pct_change(periods=20) * 100.0
    try:
        atr_obj = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14, fillna=True)
        ind['atr'] = atr_obj.average_true_range()
    except Exception:
        ind['atr'] = np.nan
    ind['vol20'] = vol.rolling(20).mean()
    return ind

def passes_screen_latest(df, params):
    if df is None or df.empty or len(df) < 80:
        return False, {}
    ind = compute_indicators(df)
    last = df.iloc[-1]; ind_last = ind.iloc[-1]
    avg_vol = int(df['Volume'].tail(30).mean()) if len(df) >= 30 else int(df['Volume'].mean())
    if avg_vol < params['min_avg_vol']:
        return False, {}
    if not (last['Close'] > ind_last['ema20'] and last['Close'] > ind_last['ema50']):
        return False, {}
    if np.isnan(ind_last['adx']) or ind_last['adx'] < params['adx_min']:
        return False, {}
    if np.isnan(ind_last['roc20']) or ind_last['roc20'] < params['roc_min']:
        return False, {}
    if np.isnan(ind_last['vol20']) or last['Volume'] < params['vol_spike_mult'] * ind_last['vol20']:
        return False, {}
    if np.isnan(ind_last['atr']):
        return False, {}
    atr_pct = ind_last['atr'] / last['Close'] * 100.0
    if atr_pct > params['atr_pct_max']:
        return False, {}
    recent_low = df['Low'].tail(20).min()
    recent_high = df['High'].tail(20).max()
    if recent_low >= last['Close'] or recent_high <= last['Close']:
        return False, {}
    rr = (recent_high - last['Close']) / (last['Close'] - recent_low) if (last['Close'] - recent_low) > 0 else None
    details = dict(price=last['Close'], avg_vol=avg_vol, recent_low=recent_low, recent_high=recent_high, rr=rr, atr_pct=round(atr_pct,3))
    return True, details

def find_historical_signals(df, params, lookback_days):
    if df is None or df.empty or len(df) < 120:
        return []
    start_dt = df.index[-1] - pd.Timedelta(days=lookback_days)
    start_idx = 0
    for i, dt in enumerate(df.index):
        if dt >= start_dt:
            start_idx = i
            break
    sig_idxs = []
    for idx in range(start_idx + 60, len(df)):
        sub = df.iloc[:idx+1]
        ok, _ = passes_screen_latest(sub, params)
        if ok:
            sig_idxs.append(idx)
    return sig_idxs

def forward_returns(df, sig_idxs, horizons=[10,20,40,60]):
    rows = []
    for idx in sig_idxs:
        entry = float(df['Close'].iat[idx])
        for h in horizons:
            exit_idx = min(len(df)-1, idx + h)
            exit_price = float(df['Close'].iat[exit_idx])
            ret = (exit_price - entry) / entry * 100.0
            rows.append({'symbol_idx': idx, 'horizon': h, 'ret_pct': ret})
    return pd.DataFrame(rows) if rows else pd.DataFrame()

# UI
st.sidebar.header("Filters & backtest")
min_mcap = st.sidebar.number_input("Min market cap (₹ crore)", value=cfg.get('min_market_cap_crore',5000))
use_mcap = st.sidebar.checkbox("Use market cap filter", value=True)
min_avg_vol = st.sidebar.number_input("Min avg daily volume (30d, shares)", value=cfg.get('min_avg_volume',20000))
sector_choice = st.sidebar.selectbox("Sector (currently informational only)", options=["All","All"])
adx_min = st.sidebar.number_input("Min ADX", value=cfg.get('adx_min',20))
roc_min = st.sidebar.number_input("Min ROC% (20d)", value=cfg.get('roc_min_pct',5.0))
vol_mult = st.sidebar.number_input("Volume spike multiplier vs 20d avg", value=cfg.get('vol_spike_mult',1.5))
atr_pct_max = st.sidebar.number_input("Max ATR% of price", value=cfg.get('atr_pct_max',6.0))
rr_min = st.sidebar.number_input("Min R:R to show", value=cfg.get('rr_min',1.0))
top_n = st.sidebar.number_input("Top N", value=cfg.get('top_n',10))
lookback_years_history = st.sidebar.number_input("Historical lookback years", value=cfg.get('lookback_years_history',2))
run = st.sidebar.button("Run scan")

st.title("Short-term Swing Screener (Nifty500)")

if run:
    st.info("Loading tickers...")
    tickers = load_symbols()
    st.write(f"Universe: {len(tickers)} tickers")
    st.info("Phase 1: quick prefilter (6 months) to remove illiquid tickers")
    quick_days = 180
    quick_map = safe_download_bulk(tickers, quick_days)
    candidates = []
    for sym, df_q in quick_map.items():
        if df_q is None or df_q.empty:
            continue
        avg_vol = int(df_q['Volume'].tail(30).mean()) if len(df_q) >= 30 else int(df_q['Volume'].mean())
        if avg_vol < min_avg_vol: continue
        # market cap check
        info = {}
        try:
            info = yf.Ticker(sym + ".NS").info
        except Exception:
            info = {}
        mc = info.get('marketCap', None)
        if use_mcap and (mc is None or mc < crores_to_rupees(min_mcap)): continue
        candidates.append(sym)
    st.write(f"After quick prefilter: {len(candidates)} candidates")
    if not candidates:
        st.warning("No candidates. Loosen filters.")
    else:
        st.info("Downloading full histories for candidates...")
        period_days_full = max(365*cfg.get('price_history_years',5) + 60, 365*lookback_years_history + 60)
        full_map = safe_download_bulk([s + ".NS" for s in candidates], period_days_full)
        rows = []
        pbar = st.progress(0)
        for i, sym in enumerate(candidates):
            pbar.progress(min(1.0, i/len(candidates)))
            df_full = full_map.get(sym)
            if df_full is None or df_full.empty: continue
            info = {}
            try:
                info = yf.Ticker(sym + ".NS").info
            except Exception:
                info = {}
            ok, det = passes_screen_latest(df_full, dict(
                min_avg_vol=min_avg_vol,
                min_market_cap=crores_to_rupees(min_mcap),
                adx_min=adx_min,
                roc_min=roc_min,
                vol_spike_mult=vol_mult,
                atr_pct_max=atr_pct_max
            ))
            if not ok: continue
            rr = det.get('rr')
            if rr is None or rr < rr_min: continue
            rows.append(dict(symbol=sym, price=det['price'], rr=round(rr,3), avg_vol=det['avg_vol'], recent_low=det['recent_low'], recent_high=det['recent_high'], atr_pct=det['atr_pct']))
        pbar.progress(1.0)
        if not rows:
            st.warning("No tickers passed full screening + R:R threshold.")
        else:
            df_out = pd.DataFrame(rows).sort_values(by='rr', ascending=False).reset_index(drop=True)
            st.subheader("Shortlisted (ranked by R:R)")
            st.dataframe(df_out.head(top_n))
            st.download_button("Download shortlist CSV", df_out.to_csv(index=False).encode('utf-8'), file_name='shortlist.csv')
            # historical perf
            st.info("Computing historical performance for shortlisted symbols...")
            top_syms = df_out.head(top_n)['symbol'].tolist()
            hist_rows = []
            prog = st.progress(0)
            for i, sym in enumerate(top_syms):
                prog.progress(min(1.0, i/len(top_syms)))
                df_hist = full_map.get(sym)
                if df_hist is None or df_hist.empty:
                    hist_rows.append(dict(symbol=sym, signals_count=0))
                    continue
                sig_idxs = find_historical_signals(df_hist, dict(
                    min_avg_vol=min_avg_vol, min_market_cap=crores_to_rupees(min_mcap),
                    adx_min=adx_min, roc_min=roc_min, vol_spike_mult=vol_mult, atr_pct_max=atr_pct_max, rr_min=rr_min
                ), lookback_days=365*lookback_years_history)
                perf_df = forward_returns(df_hist, sig_idxs, horizons=[10,20,40,60])
                if perf_df.empty:
                    hist_rows.append(dict(symbol=sym, signals_count=0, avg_r10=None, avg_r20=None, avg_r40=None, avg_r60=None, win10=None, win20=None, win40=None, win60=None))
                    continue
                agg = {}
                for h in [10,20,40,60]:
                    subset = perf_df[perf_df['horizon']==h]['ret_pct']
                    agg[f'avg_r{h}'] = round(subset.mean(),3) if not subset.empty else None
                    agg[f'win{h}'] = round((subset>0).mean(),3) if not subset.empty else None
                hist_rows.append(dict(symbol=sym, signals_count=len(sig_idxs), avg_r10=agg['avg_r10'], avg_r20=agg['avg_r20'], avg_r40=agg['avg_r40'], avg_r60=agg['avg_r60'], win10=agg['win10'], win20=agg['win20'], win40=agg['win40'], win60=agg['win60']))
            prog.progress(1.0)
            hist_df = pd.DataFrame(hist_rows)
            st.subheader("Historical performance summary")
            st.dataframe(hist_df)
            st.download_button("Download historical performance CSV", hist_df.to_csv(index=False).encode('utf-8'), file_name='historical_performance.csv')
            # inspect one symbol
            st.subheader("Inspect candidate charts")
            pick = st.selectbox("Pick symbol", options=top_syms)
            if pick:
                df_pick = full_map.get(pick)
                st.write("Latest details from screening:")
                ok, d = passes_screen_latest(df_pick, dict(min_avg_vol=min_avg_vol, adx_min=adx_min, roc_min=roc_min, vol_spike_mult=vol_mult, atr_pct_max=atr_pct_max))
                st.json(d)
                df_pick.index = pd.DatetimeIndex(df_pick.index)
                df_pick['EMA20'] = df_pick['Close'].ewm(span=20, adjust=False).mean()
                df_pick['EMA50'] = df_pick['Close'].ewm(span=50, adjust=False).mean()
                addplot = [mpf.make_addplot(df_pick['EMA20'], color='cyan'), mpf.make_addplot(df_pick['EMA50'], color='magenta')]
                apds = addplot.copy()
                if d and d.get('recent_high'):
                    apds.append(mpf.make_addplot(pd.Series([d['recent_high']]*len(df_pick.index), index=df_pick.index), type='line', linestyle='dashdot'))
                if d and d.get('recent_low'):
                    apds.append(mpf.make_addplot(pd.Series([d['recent_low']]*len(df_pick.index), index=df_pick.index), type='line', linestyle='dashed'))
                fig, axlist = mpf.plot(df_pick.tail(260), type='candle', style='yahoo', addplot=apds, volume=True, mav=(20,50), returnfig=True)
                st.pyplot(fig)
