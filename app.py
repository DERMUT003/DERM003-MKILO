# =============================================================================
# Der-AI | Institutional Market Analysis — V4 "PHASE-AWARE / ORDER-ROUTED" BUILD
# V4 upgrades over V3 (see V3 notes below):
#   * MARKET PHASE CLASSIFIER decides expansion vs continuation-pullback vs reversal-after-sweep
#     vs range BEFORE any entry is chosen; the phase then dictates the order type.
#   * ORDER ROUTING: LIMIT for pullbacks into HTF zones, STOP for confirmed expansion re-breaks,
#     MARKET only after a sweep + reclaim + LTF structure shift (MSS/CHOCH) trigger. WAIT otherwise.
#   * TRAP-RISK FILTER penalises wick-only breaks, unreclaimed sweeps, failing breakouts and
#     extended/chasing entries; HIGH trap risk blocks STOP/MARKET execution.
#   * STABILITY: structure snapshots are cached per closed-H1-candle epoch and zone distance is
#     bucketed, so re-running minutes apart no longer reshuffles the chosen zone.
#   * NEW DETECTORS: breaker blocks, inversion FVGs (IFVG), balanced price ranges (BPR),
#     impulse-leg OTE, explicit sweep list, session (Asia/London/NY) range levels, DOL ranking.
#   * MTF HARMONISATION with fixed TF roles (H4 regime, H1 setup, M30 pullback maturity,
#     M15 trigger, M10/M5 timing). LTF can time/refine but never out-vote HTF direction.
#   * AI prompt rebuilt as a phase/order/trap/DOL auditor (see build_ai_audit_prompt_v4).
# Der-AI | Institutional Market Analysis — V3 "STRUCTURE-LOCKED" BUILD
#
# Why V2 flipped BUY -> SELL within ~3 hours (root causes found in the previous build):
#   1. Direction was a weighted vote in which M10/M15/M30 (combined weight 3.5) nearly
#      out-voted H1/H4 (5.0), so ten-minute noise could flip the call.
#   2. "Order blocks", "FVGs" and "swings" were computed from only the last 2-3 candles (or a
#      4-swing window) and INCLUDING the still-forming candle, so every level moved with
#      every new high/low — the entry price was rebuilt from scratch on every run.
#   3. The bias-hold rule (45 min) lived only in st.session_state, so it was lost whenever the
#      session restarted, and the AI was free to override the firm bias anyway.
#   4. The entry band was so tight that genuine HTF zones were rejected and replaced by
#      whatever LTF level was nearest to live price.
#
# What V3 does instead:
#   * Direction comes from H4 + H1 ONLY (confirmed pivots, HH/HL/LH/LL, close-based BOS/CHOCH,
#     EMA trend, RSI regime, DXY filter) and is protected by PERSISTENT hysteresis.
#   * Structure uses CLOSED candles only; order blocks require displacement + a structure break
#     and are mitigation-aware; FVGs track how much is still unfilled; swept swings are retired;
#     equal highs/lows and PDH/PDL/PWH/PWL are tracked as liquidity.
#   * The limit entry is chosen from ranked HTF zones (H4/H1 OB, FVG, OTE, swings, liquidity),
#     then refined by M30/M15 structure INSIDE the zone. SL/TP are structural (TP1/TP2 = next
#     opposing HTF levels paying >= 1.5R).
#   * PLAN LOCK: one plan per symbol is created and managed — re-running returns the same levels;
#     pending plans remain locked until resolved, their H1 zone is invalidated, or HTF bias flips.
#     Results are tracked in a ledger with win rate and net R.
#   * The AI is now an AUDITOR: it cannot change direction or levels; it flags risks, reads chart
#     screenshots and adjusts the transparent 100-point Python score by at most +/-6.
#   * Keeps everything from V2: Groq model order, per-model token budgets, Telegram, LIMIT-only.
# =============================================================================

import os, json, requests, time, re, random, traceback, uuid, html, base64, io
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
try:
    import yfinance as yf
except Exception:
    yf = None

# ── Page Config & UI Styling ───────────────────────────────────────────────
st.set_page_config(page_title="Der-AI | Institutional Market Analysis", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    .stButton>button { background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); color: white; border: none; padding: 10px 24px; border-radius: 8px; font-weight: bold; font-size: 16px; width: 100%; }
    .stButton>button:hover { background: linear-gradient(90deg, #1e40af 0%, #2563eb 100%); }
    .signal-card { background: #f8fafc; padding: 20px; border-radius: 12px; border-left: 6px solid #3b82f6; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 15px; }
    .buy-signal { border-left-color: #10b981; }
    .sell-signal { border-left-color: #ef4444; }
    .metric-card { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    .debug-box { background: #1e1e1e; color: #d4d4d4; padding: 15px; border-radius: 8px; font-family: monospace; font-size: 12px; max-height: 300px; overflow-y: auto; }
</style>
""", unsafe_allow_html=True)

# ── Core Helpers & Session State ───────────────────────────────────────────
def get_secret(name, default=""):
    try:
        value = st.secrets.get(name, None)
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name, default)
TELEGRAM_BOT_TOKEN = get_secret("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = get_secret("TELEGRAM_CHAT_ID", "")
SYMBOLS = ['XAUUSD', 'EURUSD', 'BTCUSD', 'US30']
YFINANCE_MAP = {'XAUUSD': 'GC=F', 'EURUSD': 'EURUSD=X', 'BTCUSD': 'BTC-USD', 'US30': '^DJI', 'DXY': 'DX-Y.NYB'}
BITFINEX_SYMBOLS = {'BTCUSD': 'tBTCUSD', 'XAUUSD': 'tXAUT:USD', 'EURUSD': 'tEURUSD', 'DXY': None}
MAX_LIVE_QUOTE_AGE_SECONDS = 180
MINIMUM_CONFLUENCE_SCORE = 82
MINIMUM_ALIGNED_VOLUME_INTERVALS = 2
# V4 phase/order routing constants
EXPANSION_STOP_MAX_GAP_ATR = 1.5        # buy/sell-stop trigger must sit within this H1-ATR distance
EXPANSION_STOP_BUFFER_ATR = 0.10        # trigger offset beyond the M15/M30 swing that must break
REVERSAL_MARKET_MAX_CHASE_ATR = 0.5     # market entry is void if price already ran this far past the MSS trigger close area
TRAP_MEDIUM_SCORE = 30                  # trap-risk score thresholds (0-100)
TRAP_HIGH_SCORE = 60
EXTENSION_CHASE_ATR = 2.5               # |price - H1 EMA50| beyond this = chasing, penalised
STRUCTURE_EPOCH_CACHE_MAX = 40          # max cached per-symbol structure epochs kept in session
GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions'
GROQ_MIN_REQUEST_INTERVAL = 3
GROQ_TOKEN_LIMIT_PER_MINUTE = 1000000
GROQ_REQUEST_TIMEOUT = 90
GROQ_MAX_RETRIES_PER_MODEL = 2          # retries on transient errors (timeout/5xx) before moving to the next model
GROQ_RETRY_BACKOFF_SECONDS = 2.5

# GPT-OSS models on Groq are *reasoning* models: a large share of the completion-token
# budget is consumed by hidden chain-of-thought before the final JSON is emitted. The old
# fixed 950-token cap starved openai/gpt-oss-120b of room to finish, so it returned
# truncated/invalid JSON, which made the loop silently fall through to qwen3-32b — this is
# why the app looked like it was "skipping" the first model. Each model now gets its own
# budget and reasoning_effort tuned so the primary model actually completes.
# Ordering here is authoritative — models are ALWAYS attempted in this exact order.
GROQ_MODELS = [
    'openai/gpt-oss-120b',  # Primary: Groq's high-reasoning flagship (131K ctx)
    'openai/gpt-oss-20b',   # Secondary: Lighter/faster GPT-OSS fallback
    'qwen/qwen3-32b'        # Tertiary: Qwen fallback
]
GROQ_MODEL_CONFIG = {
    'openai/gpt-oss-120b': {'max_completion_tokens': 4000, 'reasoning_effort': 'low', 'supports_reasoning_effort': True},
    'openai/gpt-oss-20b':  {'max_completion_tokens': 3200, 'reasoning_effort': 'low', 'supports_reasoning_effort': True},
    'qwen/qwen3-32b':      {'max_completion_tokens': 2200, 'reasoning_effort': 'none', 'supports_reasoning_effort': True},
}
GROQ_DEFAULT_MODEL_CONFIG = {'max_completion_tokens': 2000, 'reasoning_effort': None, 'supports_reasoning_effort': False}
# Kept only as a legacy default for token-budget estimation; actual requests use the
# per-model 'max_completion_tokens' above.
GROQ_MAX_OUTPUT_TOKENS = 4000
GROQ_ESTIMATED_RESPONSE_TOKENS = GROQ_MAX_OUTPUT_TOKENS


PYTHON_FALLBACK_MODEL = 'Python structure engine'

if 'signal_history' not in st.session_state: st.session_state.signal_history = []
if 'notifications' not in st.session_state: st.session_state.notifications = []
if 'cached_market_data' not in st.session_state: st.session_state.cached_market_data = {}
if 'last_market_fetch_time' not in st.session_state: st.session_state.last_market_fetch_time = None
if 'active_signals' not in st.session_state: st.session_state.active_signals = {}
if 'directional_bias' not in st.session_state: st.session_state.directional_bias = {}
if 'signal_ledger' not in st.session_state: st.session_state.signal_ledger = []
if 'learning_stats' not in st.session_state: st.session_state.learning_stats = {}
if 'market_state' not in st.session_state: st.session_state.market_state = 'coiling'
if 'state_history' not in st.session_state: st.session_state.state_history = []
if 'groq_tokens_used' not in st.session_state: st.session_state.groq_tokens_used = 0
if 'groq_token_window_start' not in st.session_state: st.session_state.groq_token_window_start = datetime.now()
if 'last_groq_request_time' not in st.session_state: st.session_state.last_groq_request_time = None
if 'groq_rate_limit_until' not in st.session_state: st.session_state.groq_rate_limit_until = None
if 'groq_rate_limit_reason' not in st.session_state: st.session_state.groq_rate_limit_reason = ''
if 'cached_analysis' not in st.session_state: st.session_state.cached_analysis = {}
if 'last_model_attempts' not in st.session_state: st.session_state.last_model_attempts = {}

if 'persist_state' not in st.session_state: st.session_state.persist_state = None
if 'notify_plan_events' not in st.session_state: st.session_state.notify_plan_events = True

def add_notification(note_type, message, symbol=None, signal=None, score=None):
    if 'notifications' not in st.session_state:
        st.session_state.notifications = []
    signal = normalize_ai_signal(signal) if signal is not None else signal
    notification = {
        'id': str(uuid.uuid4()),
        'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'type': note_type,
        'message': message,
        'symbol': symbol,
        'signal': signal,
        'score': score,
        'read': False
    }
    st.session_state.notifications.append(notification)
    if len(st.session_state.notifications) > 200:
        st.session_state.notifications = st.session_state.notifications[-200:]
    return notification

def get_notifications():
    if 'notifications' not in st.session_state:
        st.session_state.notifications = []
    return st.session_state.notifications

def clear_notifications():
    st.session_state.notifications = []

def _escape_telegram_html(text):
    if text is None:
        return ''
    return html.escape(str(text), quote=False)

def send_telegram_message(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram not configured: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing")
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
            timeout=10
        )
        try:
            data = resp.json()
        except Exception:
            data = None
        if resp.status_code == 200 and (data is None or data.get('ok', True)):
            return True
        else:
            print(f"Telegram send failed: status={resp.status_code} body={resp.text}")
            return False
    except Exception as e:
        print(f"Telegram error: {e}")
        return False

def _build_dataframe_from_records(records):
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame()
    if 'timestamp' in df.columns:
        df['Date'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    elif 'datetime' in df.columns:
        df['Date'] = pd.to_datetime(df['datetime'], utc=True)
    else:
        return pd.DataFrame()
    df = df.set_index('Date').sort_index()
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df.dropna()

def _market_instrument_label(symbol, provider):
    if symbol == 'XAUUSD':
        if provider == 'gold_api':
            return 'Gold-API XAU/USD spot reference (USD/oz)'
        return 'Bitfinex XAUT/USD (gold-backed token)' if provider == 'bitfinex' else 'Yahoo Finance GC=F (COMEX gold futures)'
    if provider == 'bitfinex':
        return f"Bitfinex {BITFINEX_SYMBOLS.get(symbol, symbol)}"
    return f"Yahoo Finance {YFINANCE_MAP.get(symbol, symbol)}"

def _tag_market_data(df, symbol, provider):
    if df is not None and not df.empty:
        df.attrs['market_data_provider'] = provider
        df.attrs['market_data_instrument'] = _market_instrument_label(symbol, provider)
    return df

def _fetch_yahoo_chart_quote(yf_symbol):
    try:
        response = requests.get(
            f'https://query1.finance.yahoo.com/v8/finance/chart/{yf_symbol}',
            params={'range': '1d', 'interval': '1m', 'includePrePost': 'true'},
            timeout=10,
            headers={'User-Agent': 'Mozilla/5.0'},
        )
        response.raise_for_status()
        chart = response.json().get('chart', {})
        result = (chart.get('result') or [{}])[0]
        meta = result.get('meta') or {}
        candidates = []
        for price_key, time_key in (
            ('regularMarketPrice', 'regularMarketTime'),
            ('postMarketPrice', 'postMarketTime'),
            ('preMarketPrice', 'preMarketTime'),
        ):
            if meta.get(time_key) is not None:
                candidates.append((meta.get(time_key), meta.get(price_key), price_key))
        timestamps = result.get('timestamp') or []
        quote_data = ((result.get('indicators') or {}).get('quote') or [{}])[0]
        closes = quote_data.get('close') or []
        candidates.extend(
            (timestamp, close, 'latest chart candle')
            for timestamp, close in zip(timestamps, closes) if close is not None
        )
        candidates.sort(key=lambda item: float(item[0]), reverse=True)
        for timestamp, candidate, price_source in candidates:
            try:
                price = float(candidate)
                quote_timestamp = datetime.fromtimestamp(float(timestamp), tz=timezone.utc)
            except (TypeError, ValueError, OSError):
                continue
            if price <= 0:
                continue
            quote_age_raw = (utc_now() - quote_timestamp).total_seconds()
            if quote_age_raw < -30:
                continue
            quote_age = max(0, int(quote_age_raw))
            return {
                'price': price,
                'source': f"yahoo_{price_source.replace(' ', '_').lower()}",
                'quote_time': quote_timestamp.isoformat(),
                'quote_age_seconds': quote_age,
                'is_live_quote': quote_age <= 300,
            }
    except Exception as exc:
        print(f"⚠️ Yahoo quote failed for {yf_symbol}: {exc}")
    return None

def _fetch_gold_api_xau_quote():
    try:
        response = requests.get('https://api.gold-api.com/price/XAU', timeout=10)
        response.raise_for_status()
        payload = response.json()
        if payload.get('symbol') != 'XAU' or payload.get('currency') != 'USD':
            raise ValueError('Unexpected Gold-API XAU response')
        price = float(payload['price'])
        quote_timestamp = pd.Timestamp(payload['updatedAt']).to_pydatetime()
        if quote_timestamp.tzinfo is None:
            quote_timestamp = quote_timestamp.replace(tzinfo=timezone.utc)
        if price <= 0:
            raise ValueError('Invalid Gold-API XAU price')
        age_seconds_raw = (utc_now() - quote_timestamp).total_seconds()
        if age_seconds_raw < -30:
            raise ValueError('Gold-API quote timestamp is unexpectedly in the future')
        age_seconds = max(0, int(age_seconds_raw))
        return {
            'price': price,
            'quote_time': quote_timestamp.isoformat(),
            'quote_age_seconds': age_seconds,
            'is_live_quote': age_seconds <= MAX_LIVE_QUOTE_AGE_SECONDS,
        }
    except Exception as exc:
        print(f"⚠️ Gold-API XAU quote failed: {exc}")
        return None

def fetch_candles_from_bitfinex(symbol, interval, limit=None):
    bitfinex_symbol = BITFINEX_SYMBOLS.get(symbol)
    if not bitfinex_symbol:
        return pd.DataFrame()
    interval_map = {'5m': '5m', '15m': '15m', '30m': '30m', '60m': '1h', '1h': '1h', '4h': '4h'}
    default_limits = {'5m': 1000, '15m': 600, '30m': 500, '1h': 700, '4h': 400}
    interval_code = interval_map.get(interval)
    if not interval_code:
        return pd.DataFrame()
    limit = int(limit or default_limits.get(interval_code, 300))
    try:
        url = f'https://api-pub.bitfinex.com/v2/candles/trade:{interval_code}:{bitfinex_symbol}/hist?limit={limit}'
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            return pd.DataFrame()
        records = []
        for item in payload:
            if not isinstance(item, list) or len(item) < 6:
                continue
            ts, open_price, close_price, high_price, low_price, volume = item[:6]
            records.append({
                'timestamp': ts, 'Open': float(open_price), 'High': float(high_price),
                'Low': float(low_price), 'Close': float(close_price), 'Volume': float(volume)
            })
        return _tag_market_data(_build_dataframe_from_records(records), symbol, 'bitfinex')
    except Exception as exc:
        print(f"⚠️ Bitfinex fetch failed for {symbol} [{interval}]: {exc}")
        return pd.DataFrame()

def fetch_bitfinex_trade_history(symbol, limit=10000):
    """Fetch signed public trade prints; this is venue-specific, not consolidated flow."""
    pair = BITFINEX_SYMBOLS.get(symbol)
    if not pair:
        return pd.DataFrame(columns=['signed_amount', 'price'])
    try:
        response = requests.get(
            f'https://api-pub.bitfinex.com/v2/trades/{pair}/hist',
            params={'limit': min(10000, max(1, int(limit)))},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            return pd.DataFrame(columns=['signed_amount', 'price'])
        trades = []
        for item in payload:
            if not isinstance(item, list) or len(item) < 4:
                continue
            try:
                timestamp_ms, signed_amount, price = int(item[1]), float(item[2]), float(item[3])
            except (TypeError, ValueError, OverflowError):
                continue
            if timestamp_ms > 0 and signed_amount != 0 and price > 0:
                trades.append({
                    'timestamp_ms': timestamp_ms,
                    'signed_amount': signed_amount,
                    'price': price,
                })
        if not trades:
            return pd.DataFrame(columns=['signed_amount', 'price'])
        frame = pd.DataFrame(trades)
        frame.index = pd.to_datetime(frame.pop('timestamp_ms'), unit='ms', utc=True)
        return frame.sort_index()
    except Exception as exc:
        print(f"⚠️ Bitfinex public trade history failed for {symbol}: {exc}")
        return pd.DataFrame(columns=['signed_amount', 'price'])

def fetch_latest_bitfinex_trade(symbol):
    pair = BITFINEX_SYMBOLS.get(symbol)
    if not pair:
        return None
    try:
        response = requests.get(
            f'https://api-pub.bitfinex.com/v2/trades/{pair}/hist',
            params={'limit': 1},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or not payload:
            raise ValueError('No recent trades in Bitfinex response')
        trade = max(payload, key=lambda item: int(item[1]) if isinstance(item, list) and len(item) >= 4 else 0)
        if not isinstance(trade, list) or len(trade) < 4:
            raise ValueError('Unexpected Bitfinex trade response')
        price = float(trade[3])
        trade_time = datetime.fromtimestamp(float(trade[1]) / 1000.0, tz=timezone.utc)
        if price <= 0:
            raise ValueError('Invalid Bitfinex last-trade price')
        age_seconds_raw = (utc_now() - trade_time).total_seconds()
        if age_seconds_raw < -30:
            raise ValueError('Bitfinex trade timestamp is unexpectedly in the future')
        age_seconds = max(0, int(age_seconds_raw))
        return {
            'price': price,
            'quote_time': trade_time.isoformat(),
            'quote_age_seconds': age_seconds,
            'is_live_quote': age_seconds <= MAX_LIVE_QUOTE_AGE_SECONDS,
        }
    except Exception as exc:
        print(f"⚠️ Bitfinex last-trade fetch failed for {symbol}: {exc}")
        return None

@st.cache_data(ttl=120, show_spinner=False)
def fetch_ohlcv(yf_symbol, interval, period, preferred_provider=None):
    if yf is None:
        return pd.DataFrame()
    for symbol in ['BTCUSD', 'XAUUSD', 'EURUSD', 'DXY']:
        if yf_symbol in {symbol, YFINANCE_MAP.get(symbol, symbol)}:
            if preferred_provider in (None, 'bitfinex'):
                direct_df = fetch_candles_from_bitfinex(symbol, interval)
                if not direct_df.empty:
                    return direct_df
                if preferred_provider == 'bitfinex':
                    return pd.DataFrame()
            if preferred_provider == 'yahoo':
                break
            break
    if preferred_provider == 'bitfinex':
        return pd.DataFrame()
    try:
        df = yf.download(yf_symbol, period=period, interval=interval, progress=False, auto_adjust=False, threads=False, timeout=30)
        if isinstance(df.columns, pd.MultiIndex):
            df = df.copy()
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        if df.empty:
            return pd.DataFrame()
        if 'Datetime' in df.columns:
            df = df.rename(columns={'Datetime': 'Date'})
        if 'Date' in df.columns:
            df = df.set_index('Date')
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
        if 'Volume' not in df.columns:
            df['Volume'] = 0.0
        df['Volume'] = df['Volume'].fillna(0.0)
        # Normalise every index to tz-aware UTC so closed-candle logic, day anchoring and plan
        # tracking behave identically across data sources.
        idx = pd.to_datetime(df.index)
        df.index = idx.tz_localize('UTC') if idx.tz is None else idx.tz_convert('UTC')
        df = df.sort_index()
        return _tag_market_data(df, next((s for s in YFINANCE_MAP if YFINANCE_MAP[s] == yf_symbol), yf_symbol), 'yahoo') if len(df) >= 5 else pd.DataFrame()
    except Exception as e:
        print(f"⚠️ Yahoo fetch failed for {yf_symbol} [{interval}/{period}]: {e}")
        return pd.DataFrame()

def fetch_symbol_data(symbol, yf_symbol):
    preferred_provider = None

    def fetch(interval, period):
        nonlocal preferred_provider
        frame = fetch_ohlcv(yf_symbol, interval, period, preferred_provider)
        if preferred_provider is None and frame is not None and not frame.empty:
            preferred_provider = frame.attrs.get('market_data_provider')
        return frame

    df_m5 = pd.DataFrame()
    df_m10 = pd.DataFrame()
    # Build true M10 bars from M5; never relabel M15/M30/H1 data as M10.
    df5 = fetch('5m', '5d')
    if df5 is not None and not df5.empty:
        df_m5 = df5
    if df5 is not None and not df5.empty and len(df5) >= 2:
        df_m10 = resample_ohlcv(df5, '10min')
    df_m15 = pd.DataFrame()
    for interval, period in [('15m', '5d'), ('30m', '5d')]:
        df_candidate = fetch(interval, period)
        if not df_candidate.empty:
            df_m15 = df_candidate
            break
    df_m30 = pd.DataFrame()
    for interval, period in [('30m', '5d'), ('60m', '5d')]:
        df_candidate = fetch(interval, period)
        if not df_candidate.empty:
            df_m30 = df_candidate
            break
    df_h1 = fetch('1h', '1mo')
    if df_h1.empty:
        df_h1 = fetch('60m', '1mo')
    df_h4 = fetch('4h', '3mo')
    if df_h4.empty:
        df_h4 = fetch('1d', '6mo')
    df_h4 = ensure_h4(df_h1, df_h4)
    trade_flow = fetch_bitfinex_trade_history(symbol) if preferred_provider == 'bitfinex' else pd.DataFrame(columns=['signed_amount', 'price'])
    return {
        'M5': df_m5, 'M10': df_m10, 'M15': df_m15, 'M30': df_m30,
        'H1': df_h1, 'H4': df_h4, 'TRADE_FLOW': trade_flow,
    }

@st.cache_data(ttl=120, show_spinner=False)
def fetch_all_data():
    data = {}
    futures = {}
    with ThreadPoolExecutor(max_workers=min(5, len(YFINANCE_MAP))) as executor:
        for symbol, yf_symbol in YFINANCE_MAP.items():
            futures[executor.submit(fetch_symbol_data, symbol, yf_symbol)] = symbol
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                data[symbol] = future.result()
            except Exception as e:
                print(f"❌ Exception fetching {symbol}: {str(e)}")
                data[symbol] = {'M10': pd.DataFrame(), 'H1': pd.DataFrame(), 'H4': pd.DataFrame()}
    return data

def compute_rsi_last(series, period=14):
    rsi = calculate_rsi(series, period)
    if rsi is None or rsi.empty:
        return None
    val = rsi.dropna()
    if val.empty:
        return None
    return round(float(val.iloc[-1]), 1)

def build_rsi_values_context(all_data, symbol):
    data = all_data.get(symbol, {}) or {}
    parts = []
    for label, key in [('M10', 'M10'), ('M15', 'M15'), ('M30', 'M30'), ('H1', 'H1'), ('H4', 'H4')]:
        df = data.get(key)
        if df is None or getattr(df, 'empty', True):
            continue
        v = compute_rsi_last(pd.to_numeric(df['Close'], errors='coerce'))
        if v is not None:
            state = 'OVERBOUGHT' if v >= 70 else 'OVERSOLD' if v <= 30 else 'neutral'
            parts.append(f"{label} RSI {v} ({state})")
    return ' | '.join(parts) if parts else 'RSI values unavailable.'

def _adx_value(df, period=14):
    try:
        high = pd.to_numeric(df["High"], errors="coerce")
        low = pd.to_numeric(df["Low"], errors="coerce")
        close = pd.to_numeric(df["Close"], errors="coerce")
        if len(df) < period + 3:
            return None
        up = high.diff()
        down = -low.diff()
        plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
        tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
        vals = adx.dropna()
        return float(vals.iloc[-1]) if not vals.empty else None
    except Exception:
        return None

def classify_market_regime(df, adx_trend=25, adx_range=18):
    adx = _adx_value(df)
    if adx is None:
        return {"regime": "UNKNOWN", "adx": None, "trend_direction": None, "tradable": True}
    micro = calculate_microstructure(df) or {}
    mom = micro.get("momentum")
    if adx >= adx_trend:
        return {"regime": "TRENDING", "adx": round(adx, 1), "trend_direction": mom, "tradable": True}
    if adx >= adx_range:
        return {"regime": "TRANSITIONAL", "adx": round(adx, 1), "trend_direction": mom, "tradable": True}
    return {"regime": "RANGING", "adx": round(adx, 1), "trend_direction": None, "tradable": False}

def round_price(price, pair_config):
    try:
        if price is None:
            return None
        return round(float(price), int(pair_config.get('digits', 2)))
    except Exception:
        return None

def get_live_market_snapshot(symbol, yf_symbol, fallback_df=None):
    fallback_price = None
    fallback_time = None
    if fallback_df is not None and not fallback_df.empty:
        try:
            fallback_price = float(pd.to_numeric(fallback_df['Close'], errors='coerce').dropna().iloc[-1])
            fallback_time = pd.Timestamp(fallback_df.index[-1])
            fallback_time = fallback_time.tz_localize('UTC') if fallback_time.tzinfo is None else fallback_time.tz_convert('UTC')
        except Exception:
            fallback_price = None
            fallback_time = None

    provider = (fallback_df.attrs.get('market_data_provider')
                if fallback_df is not None and not fallback_df.empty else None)
    if provider not in ('bitfinex', 'yahoo'):
        provider = 'bitfinex' if BITFINEX_SYMBOLS.get(symbol) else 'yahoo'
    instrument = _market_instrument_label(symbol, provider)
    fetched_at = utc_now()
    fallback_snapshot = {
        'symbol': symbol,
        'price': fallback_price,
        'source': 'candle_close_fallback',
        'provider': provider,
        'instrument': instrument,
        'quote_time': fallback_time.isoformat() if fallback_time is not None else None,
        'quote_time_kind': 'last candle timestamp',
        'fetched_at': fetched_at.isoformat(),
        'quote_age_seconds': (
            max(0, int((fetched_at - fallback_time.to_pydatetime()).total_seconds()))
            if fallback_time is not None else None
        ),
        'is_live_quote': False,
    }

    def finish_snapshot(snapshot):
        if fallback_price is not None:
            snapshot['last_candle_close'] = fallback_price
            snapshot['last_candle_time'] = fallback_time.isoformat() if fallback_time is not None else None
            snapshot['candle_price_difference_pct'] = round(
                (float(snapshot['price']) - fallback_price) / fallback_price * 100.0, 4
            ) if snapshot.get('price') and fallback_price else None
        return snapshot

    bitfinex_symbol = BITFINEX_SYMBOLS.get(symbol)
    if provider == 'bitfinex' and bitfinex_symbol:
        latest_trade = fetch_latest_bitfinex_trade(symbol)
        ticker = None
        try:
            response = requests.get(
                f'https://api-pub.bitfinex.com/v2/ticker/{bitfinex_symbol}',
                timeout=10
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list) or len(payload) < 10:
                raise ValueError('Unexpected Bitfinex ticker response')
            ticker = payload
        except Exception as exc:
            print(f"⚠️ Bitfinex ticker failed for {symbol}: {exc}")

        if symbol == 'XAUUSD':
            spot_quote = _fetch_gold_api_xau_quote()
            reference = _fetch_yahoo_chart_quote(yf_symbol)
            if spot_quote:
                live_basis_trade = latest_trade if latest_trade and latest_trade['is_live_quote'] else None
                freshness_warning = (
                    f"Gold-API XAU update is {spot_quote['quote_age_seconds']}s old."
                    if not spot_quote['is_live_quote'] else None
                )
                basis_alignment_warning = None
                if not live_basis_trade:
                    trade_age = latest_trade.get('quote_age_seconds') if latest_trade else None
                    basis_alignment_warning = (
                        f"Bitfinex XAUT/USD last trade is {trade_age}s old; "
                        "the fresh Gold-API quote is still verified, but candle history was not basis-adjusted."
                        if trade_age is not None else
                        "Bitfinex XAUT/USD last-trade time could not be verified; "
                        "the fresh Gold-API quote is still verified, but candle history was not basis-adjusted."
                    )
                snapshot = finish_snapshot({
                    'symbol': symbol,
                    'price': spot_quote['price'],
                    'source': 'gold_api_xau_spot',
                    'provider': 'gold_api',
                    'instrument': _market_instrument_label(symbol, 'gold_api'),
                    'bid': float(ticker[0]) if ticker and ticker[0] is not None else None,
                    'ask': float(ticker[2]) if ticker and ticker[2] is not None else None,
                    'daily_high': (
                        float(ticker[8]) + (spot_quote['price'] - live_basis_trade['price'])
                        if ticker and ticker[8] is not None and live_basis_trade else None
                    ),
                    'daily_low': (
                        float(ticker[9]) + (spot_quote['price'] - live_basis_trade['price'])
                        if ticker and ticker[9] is not None and live_basis_trade else None
                    ),
                    'venue_daily_high': float(ticker[8]) if ticker and ticker[8] is not None else None,
                    'venue_daily_low': float(ticker[9]) if ticker and ticker[9] is not None else None,
                    'daily_range_basis': (
                        'Bitfinex XAUT/USD range shifted by the current spot basis (estimate)'
                        if ticker and live_basis_trade else None
                    ),
                    'quote_time': spot_quote['quote_time'],
                    'quote_time_kind': 'Gold-API updatedAt',
                    'fetched_at': utc_now().isoformat(),
                    'quote_age_seconds': spot_quote['quote_age_seconds'],
                    'freshness_age_seconds': spot_quote['quote_age_seconds'],
                    'is_live_quote': spot_quote['is_live_quote'],
                    'venue_trade_quote': latest_trade,
                    'venue_trade_instrument': instrument,
                    'venue_price_difference_pct': (
                        round((spot_quote['price'] - latest_trade['price']) / latest_trade['price'] * 100.0, 4)
                        if live_basis_trade and live_basis_trade['price'] else None
                    ),
                    'candle_basis_adjustment': (
                        round(spot_quote['price'] - live_basis_trade['price'], 5)
                        if live_basis_trade else None
                    ),
                    'freshness_warning': freshness_warning,
                    'basis_alignment_warning': basis_alignment_warning,
                })
                if reference:
                    snapshot['reference_quote'] = {
                        **reference,
                        'instrument': _market_instrument_label(symbol, 'yahoo'),
                    }
                    snapshot['reference_difference_pct'] = round(
                        (snapshot['price'] - reference['price']) / reference['price'] * 100.0,
                        4,
                    )
                return snapshot

        if latest_trade or ticker:
            price = latest_trade['price'] if latest_trade else float(ticker[6])
            if price > 0:
                fetched_at = utc_now()
                snapshot = finish_snapshot({
                    'symbol': symbol,
                    'price': price,
                    'source': 'bitfinex_last_trade',
                    'provider': 'bitfinex',
                    'instrument': instrument,
                    'bid': float(ticker[0]) if ticker and ticker[0] is not None else None,
                    'ask': float(ticker[2]) if ticker and ticker[2] is not None else None,
                    'daily_high': float(ticker[8]) if ticker and ticker[8] is not None else None,
                    'daily_low': float(ticker[9]) if ticker and ticker[9] is not None else None,
                    'quote_time': latest_trade.get('quote_time') if latest_trade else None,
                    'quote_time_kind': 'Bitfinex last-trade timestamp' if latest_trade else 'timestamp unavailable',
                    'fetched_at': fetched_at.isoformat(),
                    'quote_age_seconds': latest_trade.get('quote_age_seconds') if latest_trade else None,
                    'is_live_quote': latest_trade.get('is_live_quote', False) if latest_trade else False,
                })
                return snapshot
        return fallback_snapshot

    if provider == 'yahoo':
        quote = _fetch_yahoo_chart_quote(yf_symbol)
        if quote:
            return finish_snapshot({
                'symbol': symbol,
                **quote,
                'provider': 'yahoo',
                'instrument': instrument,
                'quote_time_kind': 'provider timestamp',
                'fetched_at': utc_now().isoformat(),
            })
    return finish_snapshot(fallback_snapshot)

def refresh_symbol_data_if_stale(symbol, yf_symbol, market_snapshot, data):
    m10 = data.get('M10') if isinstance(data, dict) else None
    live_price = market_snapshot.get('price') if isinstance(market_snapshot, dict) else None
    if m10 is None or m10.empty or live_price is None:
        return data
    try:
        candle_provider = m10.attrs.get('market_data_provider')
        quote_provider = market_snapshot.get('provider')
        if candle_provider and quote_provider and candle_provider != quote_provider:
            return data
        if not market_snapshot.get('is_live_quote'):
            return data
        candle_price = float(pd.to_numeric(m10['Close'], errors='coerce').dropna().iloc[-1])
        live_price = float(live_price)
        discrepancy = abs(live_price - candle_price) / live_price
        atr = calculate_atr(m10) or live_price * 0.002
        materially_stale = discrepancy > 0.005 or abs(live_price - candle_price) > atr * 2.5
        if not materially_stale:
            return data
        fetch_ohlcv.clear()
        refreshed = fetch_symbol_data(symbol, yf_symbol)
        refreshed_m10 = refreshed.get('M10') if isinstance(refreshed, dict) else None
        if refreshed_m10 is not None and not refreshed_m10.empty:
            print(f"🔄 Refreshed stale {symbol} candles: close={candle_price:.5f}, live={live_price:.5f}")
            return refreshed
    except Exception as exc:
        print(f"⚠️ Stale-data refresh failed for {symbol}: {exc}")
    return data

def align_candle_frames_to_spot_reference(data, market_snapshot):
    adjustment = market_snapshot.get('candle_basis_adjustment')
    if market_snapshot.get('provider') != 'gold_api' or adjustment is None:
        return data
    aligned = {}
    for timeframe, frame in data.items():
        if timeframe == 'TRADE_FLOW':
            if isinstance(frame, pd.DataFrame):
                adjusted_trades = frame.copy()
                if 'price' in adjusted_trades.columns:
                    adjusted_trades['price'] = pd.to_numeric(adjusted_trades['price'], errors='coerce') + float(adjustment)
                aligned[timeframe] = adjusted_trades
            else:
                aligned[timeframe] = [
                    {**trade, 'price': float(trade['price']) + float(adjustment)}
                    for trade in (frame or [])
                ]
            continue
        if frame is None or frame.empty:
            aligned[timeframe] = frame
            continue
        adjusted = frame.copy()
        for column in ('Open', 'High', 'Low', 'Close'):
            if column in adjusted:
                adjusted[column] = pd.to_numeric(adjusted[column], errors='coerce') + float(adjustment)
        adjusted.attrs.update(frame.attrs)
        adjusted.attrs['price_basis_adjustment'] = float(adjustment)
        adjusted.attrs['price_basis_reference'] = 'Gold-API XAU spot minus contemporaneous Bitfinex XAUT/USD last trade'
        aligned[timeframe] = adjusted
    market_snapshot['analysis_candle_basis_adjustment'] = float(adjustment)
    return aligned

def update_market_state(new_state):
    if not new_state:
        return
    previous = st.session_state.get('market_state', 'coiling')
    if previous != new_state:
        st.session_state.state_history.append({'state': new_state, 'time': datetime.now().strftime('%H:%M:%S')})
        if len(st.session_state.state_history) > 20:
            st.session_state.state_history = st.session_state.state_history[-20:]
        st.session_state.market_state = new_state

def estimate_tokens_for_text(text):
    return max(1, int(len(text) / 4))

def estimate_analysis_tokens(system_prompt, user_content):
    prompt_text = system_prompt + ' ' + ' '.join([item.get('text', '') for item in user_content if isinstance(item, dict)])
    return estimate_tokens_for_text(prompt_text) + GROQ_ESTIMATED_RESPONSE_TOKENS

def reserve_groq_tokens(estimated_tokens):
    now = datetime.now()
    window_start = st.session_state.groq_token_window_start
    if (now - window_start).total_seconds() >= 60:
        st.session_state.groq_token_window_start = now
        st.session_state.groq_tokens_used = 0
    if estimated_tokens is None:
        estimated_tokens = 0
    if st.session_state.groq_tokens_used + estimated_tokens > GROQ_TOKEN_LIMIT_PER_MINUTE:
        next_reset = st.session_state.groq_token_window_start + timedelta(minutes=1)
        st.session_state.groq_rate_limit_until = next_reset
        st.session_state.groq_rate_limit_reason = f"Token budget exceeded: {st.session_state.groq_tokens_used}/{GROQ_TOKEN_LIMIT_PER_MINUTE} used. Needs {estimated_tokens} more tokens and resets at {next_reset.strftime('%H:%M:%S')}."
        return False
    st.session_state.groq_rate_limit_reason = ''
    # Don't add estimated tokens here, we will add ACTUAL tokens after the API call succeeds
    return True

def is_groq_rate_limited():
    retry_until = st.session_state.get('groq_rate_limit_until')
    return retry_until is not None and datetime.now() < retry_until

def get_groq_models(api_key):
    """Diagnostic helper only. This used to also RE-ORDER/FILTER the models actually called,
    which is what let the primary model silently disappear: if Groq's /models discovery
    endpoint didn't happen to list 'openai/gpt-oss-120b' for this account at that moment
    (propagation lag, transient discovery error, preview-model visibility, etc.), the model
    was quietly dropped from the list before it was ever tried. call_groq() no longer uses
    this to decide which models to call — GROQ_MODELS is always tried in its literal order.
    This function is kept only so the Settings tab can show what Groq currently reports as
    available, for debugging."""
    try:
        response = requests.get(
            f"{GROQ_API_URL.rsplit('/chat/completions', 1)[0]}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20
        )
        if response.status_code != 200:
            return {'ok': False, 'reason': f"HTTP {response.status_code}", 'available': []}
        payload = response.json()
        available = [item.get('id') for item in payload.get('data', []) if item.get('id')]
        return {'ok': True, 'available': available}
    except Exception as exc:
        return {'ok': False, 'reason': str(exc), 'available': []}

def is_model_cooling_down(model):
    cooldowns = st.session_state.setdefault('groq_model_cooldowns', {})
    until = cooldowns.get(model)
    return until is not None and datetime.now() < until

def set_model_cooldown(model, seconds):
    cooldowns = st.session_state.setdefault('groq_model_cooldowns', {})
    cooldowns[model] = datetime.now() + timedelta(seconds=max(1, int(seconds)))

_GROQ_NON_RETRYABLE_STATUSES = {400, 401, 403, 404, 422}

def call_groq(system_prompt, user_content, max_tokens=None, retry_count=0, estimated_tokens=None, image_b64=None, image_mime_type='image/png'):
    api_key = get_secret("GROQ_API_KEY", "").strip()
    if not api_key:
        print("❌ GROQ_API_KEY is missing from st.secrets!")
        return {"signal": "WAIT", "confluence_score": 0, "confidence": "LOW",
                "rejection_reason": "Missing Groq API Key.",
                "model_used": "Groq unavailable", "estimated_tokens": 0,
                "api_status": "MISSING_KEY"}

    if estimated_tokens is None:
        estimated_tokens = estimate_analysis_tokens(system_prompt, user_content)

    parts = [{"type": "text", "text": system_prompt}]
    for item in user_content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append({"type": "text", "text": item.get("text", "")})
        elif isinstance(item, str):
            parts.append({"type": "text", "text": item})

    # Add image if provided (but compress to save tokens)
    if image_b64:
        # Only add image if it's under 500KB base64 (roughly 375KB original)
        if len(image_b64) < 500000:
            parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image_mime_type};base64,{image_b64}"
                }
            })
            print(f"📸 Image attached ({len(image_b64)} chars base64)")
        else:
            print(f"⚠️ Image too large ({len(image_b64)} chars), skipping to save tokens")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    model_errors = []
    attempts_log = []
    # GROQ_MODELS is tried in this exact order, every time. No discovery-based filtering.
    for model in GROQ_MODELS:
        model_cfg = GROQ_MODEL_CONFIG.get(model, GROQ_DEFAULT_MODEL_CONFIG)
        model_max_tokens = int(max_tokens) if max_tokens else int(model_cfg['max_completion_tokens'])

        if is_model_cooling_down(model):
            reason = f"{model}: still cooling down from a recent rate limit"
            model_errors.append(reason)
            attempts_log.append({'model': model, 'status': 'SKIPPED_COOLDOWN'})
            continue

        succeeded = False
        for attempt in range(GROQ_MAX_RETRIES_PER_MODEL + 1):
            try:
                time_since_last = (datetime.now() - st.session_state.last_groq_request_time).total_seconds() if st.session_state.last_groq_request_time else None
                if time_since_last is not None and time_since_last < GROQ_MIN_REQUEST_INTERVAL:
                    time.sleep(max(0.0, GROQ_MIN_REQUEST_INTERVAL - time_since_last))

                if not reserve_groq_tokens(estimated_tokens):
                    attempts_log.append({'model': model, 'status': 'TOKEN_BUDGET'})
                    return {"signal": "WAIT", "confluence_score": 0, "confidence": "LOW",
                            "rejection_reason": "RATE_LIMIT", "model_used": model,
                            "estimated_tokens": estimated_tokens, "api_status": "TOKEN_BUDGET",
                            "model_attempts": attempts_log}

                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": parts}],
                    "temperature": 0.2,
                    "max_completion_tokens": model_max_tokens,
                    "response_format": {"type": "json_object"}
                }
                if model_cfg.get('supports_reasoning_effort') and model_cfg.get('reasoning_effort'):
                    payload["reasoning_effort"] = model_cfg['reasoning_effort']
                    payload["include_reasoning"] = False

                print(f"🚀 Calling {model} (attempt {attempt + 1}/{GROQ_MAX_RETRIES_PER_MODEL + 1}, max_completion_tokens={model_max_tokens})...")

                res = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=GROQ_REQUEST_TIMEOUT)
                st.session_state.last_groq_request_time = datetime.now()

                if res.status_code == 429:
                    retry_after = int(res.headers.get('Retry-After', '20')) if res.headers.get('Retry-After') else 20
                    error_text = res.text[:500]
                    print(f"⏳ 429 on {model}. Cooling down {retry_after}s and trying the next model.")
                    model_errors.append(f"{model}: HTTP 429 {error_text}")
                    attempts_log.append({'model': model, 'status': 'RATE_LIMIT_429'})
                    set_model_cooldown(model, retry_after)
                    break  # try the next model in the list rather than aborting entirely

                if res.status_code in _GROQ_NON_RETRYABLE_STATUSES:
                    error_text = res.text[:500]
                    print(f"❌ {model} unusable: HTTP {res.status_code}: {error_text}")
                    model_errors.append(f"{model}: HTTP {res.status_code} {error_text}")
                    attempts_log.append({'model': model, 'status': f'HTTP_{res.status_code}'})
                    break  # this model id itself is the problem; retrying won't help

                if res.status_code != 200:
                    error_text = res.text[:500]
                    print(f"⚠️ {model} transient error HTTP {res.status_code}: {error_text}")
                    model_errors.append(f"{model}: HTTP {res.status_code} {error_text}")
                    attempts_log.append({'model': model, 'status': f'HTTP_{res.status_code}_RETRY'})
                    if attempt < GROQ_MAX_RETRIES_PER_MODEL:
                        time.sleep(GROQ_RETRY_BACKOFF_SECONDS * (attempt + 1))
                        continue
                    break

                res_data = res.json()
                usage = res_data.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

                choices = res_data.get("choices", [])
                if not choices:
                    print(f"❌ No choices from {model}: {str(res_data)[:300]}")
                    model_errors.append(f"{model}: no choices returned")
                    attempts_log.append({'model': model, 'status': 'NO_CANDIDATES'})
                    break

                message = choices[0].get("message", {})
                content = message.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
                content = str(content).strip()
                finish_reason = choices[0].get("finish_reason")
                print(f"✅ Got response from {model} | Tokens: {total_tokens} (completion {completion_tokens}/{model_max_tokens}) | finish_reason={finish_reason}")

                content = re.sub(r'^```(?:json)?\s*', '', content, flags=re.IGNORECASE).strip()
                content = re.sub(r'\s*```$', '', content).strip()

                if not content:
                    reason = "Empty content"
                    if finish_reason == 'length':
                        reason = "Response was cut off before any JSON was produced (max_completion_tokens too low for this model/prompt)."
                    print(f"❌ {model}: {reason}")
                    model_errors.append(f"{model}: {reason}")
                    attempts_log.append({'model': model, 'status': 'EMPTY_CONTENT'})
                    break

                try:
                    cleaned = re.sub(r',\s*([}\]])', r'\1', content)
                    result = json.loads(cleaned)
                except json.JSONDecodeError:
                    first = content.find('{')
                    last = content.rfind('}')
                    result = None
                    if first != -1 and last != -1 and last > first:
                        substring = content[first:last + 1]
                        try:
                            substring_clean = re.sub(r',\s*([}\]])', r'\1', substring)
                            result = json.loads(substring_clean)
                        except Exception:
                            result = None
                    if result is None:
                        print(f"❌ JSON parse failed on {model}. Raw: {content[:200]}")
                        model_errors.append(f"{model}: PARSE_ERROR")
                        attempts_log.append({'model': model, 'status': 'PARSE_ERROR', 'finish_reason': finish_reason})
                        # Try the next model instead of giving up entirely.
                        break

                result['model_used'] = model
                result['estimated_tokens'] = estimated_tokens
                result['total_tokens'] = total_tokens
                result['prompt_tokens'] = prompt_tokens
                result['completion_tokens'] = completion_tokens
                result['api_status'] = 'SUCCESS'
                result['model_attempts'] = attempts_log + [{'model': model, 'status': 'SUCCESS'}]
                st.session_state.groq_tokens_used += total_tokens
                st.session_state.groq_rate_limit_reason = ''
                succeeded = True
                return result

            except requests.exceptions.Timeout:
                print(f"⏰ Timeout calling {model} (attempt {attempt + 1})")
                model_errors.append(f"{model}: request timed out")
                attempts_log.append({'model': model, 'status': 'TIMEOUT'})
                if attempt < GROQ_MAX_RETRIES_PER_MODEL:
                    time.sleep(GROQ_RETRY_BACKOFF_SECONDS * (attempt + 1))
                    continue
                break
            except Exception as e:
                print(f"❌ Exception calling {model}: {str(e)}")
                model_errors.append(f"{model}: {str(e)}")
                attempts_log.append({'model': model, 'status': f'EXCEPTION: {e}'})
                break
        if succeeded:
            break

    return {"signal": "WAIT", "confluence_score": 0, "confidence": "LOW",
            "rejection_reason": "Error: all Groq models failed. " + " | ".join(model_errors[-4:]),
            "model_used": "None", "api_status": "ALL_MODELS_FAILED",
            "estimated_tokens": estimated_tokens,
            "model_attempts": attempts_log,
            "raw_output": "\n".join(model_errors[-4:])}

def normalize_ai_signal(signal):
    if not isinstance(signal, str):
        return signal
    normalized = signal.strip().upper()
    if normalized in {'BULLISH', 'LONG', 'BUY'}:
        return 'BUY'
    if normalized in {'BEARISH', 'SHORT', 'SELL'}:
        return 'SELL'
    if normalized in {'WAIT', 'NO_TRADE', 'NONE'}:
        return 'WAIT'
    return signal

def normalize_analysis_signals(analysis):
    if not isinstance(analysis, dict):
        return analysis
    if 'signal' in analysis:
        analysis['signal'] = normalize_ai_signal(analysis['signal'])
    if 'candidate_direction' in analysis:
        analysis['candidate_direction'] = normalize_ai_signal(analysis['candidate_direction'])
    return analysis

def add_python_validation_note(analysis, note):
    if not note:
        return analysis
    notes = analysis.setdefault('python_validation_notes', [])
    if note not in notes:
        notes.append(note)
    return analysis

def validate_signal_math(analysis, pair_config=None):
    signal = analysis.get('signal')
    if signal not in ['BUY', 'SELL']:
        return False, 'Invalid signal direction.'
    pair_config = pair_config or {}
    entry = analysis.get('entry')
    sl = analysis.get('stop_loss')
    tp_list = analysis.get('take_profit', [])
    tp1 = tp_list[0] if tp_list else None
    if entry is None or sl is None or tp1 is None:
        return False, 'Missing entry, SL, or TP values after finalization.'
    try:
        entry = float(entry)
        sl = float(sl)
        tp1 = float(tp1)
    except Exception:
        return False, 'Entry, SL, and TP must be numeric.'
    if signal == 'BUY':
        if tp1 <= entry:
            return False, f'Invalid Math: For BUY, TP1 ({tp1}) MUST be > Entry ({entry}).'
        if sl >= entry:
            return False, f'Invalid Math: For BUY, SL ({sl}) MUST be < Entry ({entry}).'
    elif signal == 'SELL':
        if tp1 >= entry:
            return False, f'Invalid Math: For SELL, TP1 ({tp1}) MUST be < Entry ({entry}).'
        if sl <= entry:
            return False, f'Invalid Math: For SELL, SL ({sl}) MUST be > Entry ({entry}).'
    risk = abs(entry - sl)
    reward = abs(entry - tp1)
    if risk <= 0:
        return False, 'Risk distance must be positive.'
    min_rr = float(pair_config.get('min_rr', pair_config.get('target_rr', 1.3)))
    if (reward / risk) + 0.01 < min_rr:
        return False, f'Invalid Math: R:R is too low ({(reward / risk):.2f}). Minimum required is 1:{min_rr:.2f}.'
    return True, 'Valid'

# =============================================================================
# ── V3 CORE: PERSISTENT STATE ───────────────────────────────────────────────
# Bias and trade plans now survive Streamlit reruns/restarts (JSON file), which
# is what makes hysteresis and "plan lock" real. Previously the bias lived only
# in st.session_state and was lost on every new session.
# =============================================================================
STATE_PATH = os.environ.get('DERAI_STATE_PATH') or 'der_ai_state.json'
BIAS_DIRECTIONAL_THRESHOLD = 25.0   # |bias score| needed for a directional HTF read
BIAS_FLIP_THRESHOLD = 45.0          # |bias score| needed (plus a structure break) to flip a standing bias
BIAS_MIN_HOLD_HOURS = 3.0           # a bias can't flip sooner than this
MAX_LEDGER = 400
LIVE_PLAN_STATUSES = ('PENDING', 'FILLED')
CLOSED_PLAN_STATUSES = ('TP_HIT', 'SL_HIT', 'MISSED', 'EXPIRED', 'CANCELLED', 'STALE')

def utc_now():
    return datetime.now(timezone.utc)

def parse_ts(value):
    try:
        if value is None:
            return None
        ts = pd.Timestamp(value)
        return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
    except Exception:
        return None

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (pd.DataFrame, pd.Series, pd.Index)):
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    return obj

def _default_state():
    return {'version': 4, 'bias': {}, 'plans': {}, 'ledger': []}

def load_state(force=False):
    """Session cache first; `force=True` re-reads the file (used at the start of every run so
    two browser sessions can't drift apart)."""
    cached = st.session_state.get('persist_state')
    if cached is not None and not force:
        return cached
    state = cached if cached is not None else _default_state()
    try:
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH, 'r', encoding='utf-8') as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                fresh = _default_state()
                for key in fresh:
                    if isinstance(loaded.get(key), type(fresh[key])):
                        fresh[key] = loaded[key]
                fresh['version'] = 4
                for symbol, plan in fresh['plans'].items():
                    if plan.get('status') == 'PENDING':
                        result = plan.get('result')
                        if isinstance(result, dict) and result.get('levels_source') == 'ATR_FALLBACK':
                            closed_at = utc_now().isoformat()
                            plan.update({
                                'status': 'CANCELLED', 'outcome': 'CANCELLED',
                                'closed_at': closed_at,
                                'cancel_reason': 'Legacy ATR-only setup retired; executable plans now require a validated HTF zone.',
                                'r_multiple': 0.0,
                            })
                            result['plan_status'] = 'CANCELLED'
                            fresh['ledger'].append({
                                'symbol': symbol, 'direction': plan.get('direction'), 'entry': plan.get('entry'),
                                'stop_loss': plan.get('stop_loss'),
                                'tp1': (plan.get('take_profit') or [None])[0], 'rr': plan.get('rr_ratio'),
                                'score': plan.get('score'), 'grade': plan.get('grade'),
                                'created_at': plan.get('created_at'), 'closed_at': closed_at,
                                'outcome': 'CANCELLED', 'r': 0.0,
                                'zone': (plan.get('zone') or {}).get('kind'),
                            })
                            continue
                        plan['expiry_hours'] = None
                        if isinstance(result, dict):
                            result['expiry_hours'] = None
                            result['order_expiry'] = 'until the entry zone is invalidated or an opposing HTF bias flip is confirmed'
                fresh['ledger'] = fresh['ledger'][-MAX_LEDGER:]
                state = fresh
    except Exception as exc:
        print(f"⚠️ State load failed ({STATE_PATH}): {exc}")
    st.session_state.persist_state = state
    return state

def save_state():
    state = load_state()
    try:
        tmp_path = STATE_PATH + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as fh:
            json.dump(to_jsonable(state), fh)
        os.replace(tmp_path, STATE_PATH)
        return True
    except Exception as exc:
        print(f"⚠️ State save failed ({STATE_PATH}): {exc}")
        return False

def reset_state():
    st.session_state.persist_state = _default_state()
    save_state()

def reset_bias_keep_plans():
    state = load_state()
    active_symbols = {
        symbol for symbol, plan in state['plans'].items()
        if plan.get('status') in LIVE_PLAN_STATUSES
    }
    state['bias'] = {
        symbol: bias for symbol, bias in state['bias'].items()
        if symbol in active_symbols
    }
    return save_state()

# =============================================================================
# ── V3 CORE: CANDLE HYGIENE & INDICATORS ────────────────────────────────────
# =============================================================================
def infer_bar_minutes(df):
    try:
        if df is None or len(df) < 3:
            return None
        diffs = df.index.to_series().diff().dropna()
        if diffs.empty:
            return None
        return max(1, int(round(diffs.median().total_seconds() / 60.0)))
    except Exception:
        return None

def closed_candles(df):
    """Drop the still-forming last candle. Structure (pivots, order blocks, FVGs, breaks) must
    only ever be computed from CLOSED candles — computing it on the forming bar is exactly why
    entries used to jump every time a fresh high/low printed."""
    if df is None or df.empty or len(df) < 3:
        return df
    mins = infer_bar_minutes(df)
    if not mins:
        return df
    try:
        last_open = df.index[-1]
        last_open = last_open.tz_localize('UTC') if last_open.tzinfo is None else last_open.tz_convert('UTC')
        if utc_now() < last_open.to_pydatetime() + timedelta(minutes=mins):
            return df.iloc[:-1]
    except Exception:
        pass
    return df

def resample_ohlcv(df, rule, origin='start_day'):
    if df is None or df.empty:
        return pd.DataFrame()
    try:
        agg = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
        if 'Volume' in df.columns:
            agg['Volume'] = 'sum'
        out = df.resample(rule, label='left', closed='left', origin=origin).agg(agg)
        out.attrs.update(df.attrs)
        return out.dropna(subset=['Open', 'High', 'Low', 'Close'])
    except Exception as exc:
        print(f"⚠️ Resample failed ({rule}): {exc}")
        return pd.DataFrame()

def ensure_h4(h1, h4):
    """Yahoo has no 4h interval and silently falls back to DAILY candles, which makes 'H4'
    structure meaningless. If the H4 frame isn't really ~4h, build it from H1."""
    try:
        mins = infer_bar_minutes(h4) if h4 is not None and not h4.empty else None
        if mins and mins <= 300 and len(h4) >= 30:
            return h4
        if h1 is not None and len(h1) >= 40:
            rebuilt = resample_ohlcv(h1, '4h')
            if len(rebuilt) >= 20:
                return rebuilt
    except Exception:
        pass
    return h4

def _true_range(df):
    high = pd.to_numeric(df['High'], errors='coerce')
    low = pd.to_numeric(df['Low'], errors='coerce')
    close = pd.to_numeric(df['Close'], errors='coerce')
    return pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)

def calculate_atr(df, period=14):
    """Wilder ATR (the old version was a simple rolling mean, which reacts differently to spikes)."""
    if df is None or len(df) < period + 2:
        return None
    atr = _true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().iloc[-1]
    return float(atr) if pd.notna(atr) else None

def calculate_rsi(series, period=14):
    """Wilder RSI (old version used a simple rolling average and produced different values from
    every charting platform, and had a divergence detector that always returned *something*)."""
    if series is None:
        return pd.Series(dtype=float)
    s = pd.to_numeric(pd.Series(series), errors='coerce')
    if len(s) < 2:
        return pd.Series([50.0] * len(s), index=s.index, dtype=float)
    delta = s.diff()
    up = delta.clip(lower=0)
    down = (-delta).clip(lower=0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_dn = down.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_dn.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(~((avg_dn == 0) & (avg_up > 0)), 100.0)
    return rsi.fillna(50.0).astype(float)

def calculate_microstructure(df):
    """VWAP is now anchored to the current UTC day for intraday frames (the old one was
    cumulative over the entire download, i.e. meaningless after a few days)."""
    if df is None or len(df) < 2:
        return {}
    try:
        d = df.copy()
        for col in ['High', 'Low', 'Close']:
            d[col] = pd.to_numeric(d[col], errors='coerce')
        vol = pd.to_numeric(d['Volume'], errors='coerce').fillna(0) if 'Volume' in d.columns else pd.Series(0.0, index=d.index)
        tp = (d['High'] + d['Low'] + d['Close']) / 3
        mins = infer_bar_minutes(d)
        if mins and mins < 240:
            day_start = d.index[-1].normalize()
            sess = d[d.index >= day_start]
            if len(sess) < 6:
                sess = d.tail(48)
        else:
            sess = d.tail(50)
        tps, vs = tp.loc[sess.index], vol.loc[sess.index]
        vwap = float((tps * vs).sum() / vs.sum()) if vs.sum() > 0 else float(tps.mean())
        price = float(d['Close'].iloc[-1])
        avg_vol = float(vol.tail(21).iloc[:-1].mean()) if len(vol) > 2 else 0.0
        rvol = float(vol.iloc[-1]) / avg_vol if avg_vol > 0 else 1.0
        anchor = -min(5, len(d))
        price_change = price - float(d['Close'].iloc[anchor])
        return {
            "vwap": round(vwap, 5 if price < 10 else 2),
            "price_vs_vwap": "ABOVE" if price > vwap else "BELOW",
            "rvol": round(rvol, 2),
            "volume_anomaly": "HIGH_RELATIVE_VOLUME" if rvol > 2.0 else "NORMAL",
            "momentum": "BULLISH" if price_change > 0 else "BEARISH",
            "volume_analysis": calculate_volume_analysis(d),
        }
    except Exception:
        return {}

def calculate_volume_analysis(df, lookback=120, profile_bins=24):
    """Estimate volume-at-price and candle pressure from OHLCV; neither is true trade delta."""
    unavailable = {
        'available': False, 'net_volume_proxy_pct': None, 'net_volume_proxy_side': 'UNAVAILABLE',
        'rvol': None, 'profile': {}, 'source': 'OHLCV close-location proxy; no bid/ask trade data'
    }
    if df is None or df.empty or 'Volume' not in df.columns:
        return unavailable
    d = closed_candles(df).tail(lookback).copy()
    if d.empty:
        return unavailable
    try:
        high = pd.to_numeric(d['High'], errors='coerce').to_numpy(dtype=float)
        low = pd.to_numeric(d['Low'], errors='coerce').to_numpy(dtype=float)
        close = pd.to_numeric(d['Close'], errors='coerce').to_numpy(dtype=float)
        open_price = pd.to_numeric(d['Open'], errors='coerce').to_numpy(dtype=float)
        volume = pd.to_numeric(d['Volume'], errors='coerce').fillna(0).clip(lower=0).to_numpy(dtype=float)
        valid = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & np.isfinite(open_price) & np.isfinite(volume)
        high, low, close, open_price, volume = (values[valid] for values in (high, low, close, open_price, volume))
        if len(volume) < 5 or volume.sum() <= 0:
            return unavailable

        candle_range = high - low
        close_location = np.divide(2 * (close - low), candle_range, out=np.sign(close - open_price), where=candle_range > 0) - np.where(candle_range > 0, 1.0, 0.0)
        # With valid ranges, close_location is in [-1, 1]. Zero-range bars use candle direction.
        close_location = np.clip(close_location, -1.0, 1.0)
        recent_volume = volume[-20:]
        recent_delta = float(np.sum(recent_volume * close_location[-20:]))
        recent_total = float(recent_volume.sum())
        delta_pct = 100.0 * recent_delta / recent_total if recent_total > 0 else 0.0
        body_direction = np.sign(close - open_price)
        body_pressure_pct = 100.0 * float(np.sum(recent_volume * body_direction[-20:])) / recent_total if recent_total > 0 else 0.0
        close_direction = np.sign(np.diff(close, prepend=close[0]))
        obv_steps = volume * close_direction
        obv = np.cumsum(obv_steps)
        obv_start = max(0, len(obv) - 11)
        obv_base_volume = float(volume[-20:].sum())
        obv_trend_pct = 100.0 * float(obv[-1] - obv[obv_start]) / obv_base_volume if obv_base_volume > 0 else 0.0
        recent_cmf = 100.0 * float(np.sum(recent_volume * close_location[-20:])) / recent_total if recent_total > 0 else 0.0
        typical_price = (high + low + close) / 3.0
        money_flow = typical_price * volume
        typical_change = np.diff(typical_price, prepend=typical_price[0])
        positive_flow = float(money_flow[-14:][typical_change[-14:] > 0].sum())
        negative_flow = float(money_flow[-14:][typical_change[-14:] < 0].sum())
        mfi = (50.0 if positive_flow == 0 and negative_flow == 0 else
               100.0 if negative_flow == 0 else
               0.0 if positive_flow == 0 else
               100.0 - 100.0 / (1.0 + positive_flow / negative_flow))
        delta_half = max(1, len(recent_volume) // 2)
        earlier_delta = float(np.sum(recent_volume[:-delta_half] * close_location[-len(recent_volume):-delta_half])) if len(recent_volume) > delta_half else 0.0
        later_delta = float(np.sum(recent_volume[-delta_half:] * close_location[-delta_half:]))
        delta_trend_pct = 100.0 * (later_delta - earlier_delta) / recent_total if recent_total > 0 else 0.0
        prior_volume = volume[-21:-1]
        rvol = float(volume[-1] / prior_volume.mean()) if len(prior_volume) and prior_volume.mean() > 0 else None

        price_low, price_high = float(np.min(low)), float(np.max(high))
        if price_high <= price_low:
            return unavailable
        bins = min(profile_bins, max(8, int(np.sqrt(len(volume)) * 2)))
        edges = np.linspace(price_low, price_high, bins + 1)
        overlaps = np.maximum(
            0.0,
            np.minimum(high[:, None], edges[1:]) - np.maximum(low[:, None], edges[:-1]),
        )
        ranges = high - low
        allocations = np.divide(
            overlaps, ranges[:, None], out=np.zeros_like(overlaps), where=ranges[:, None] > 0
        )
        flat_bars = ranges <= 0
        if flat_bars.any():
            flat_volume, _ = np.histogram(typical_price[flat_bars], bins=edges, weights=volume[flat_bars])
            allocations[flat_bars] = 0.0
        else:
            flat_volume = np.zeros(len(edges) - 1, dtype=float)
        volume_by_price = np.sum(allocations * volume[:, None], axis=0) + flat_volume
        centers = (edges[:-1] + edges[1:]) / 2.0
        poc_idx = int(np.argmax(volume_by_price))
        positive_profile = volume_by_price[volume_by_price > 0]
        hvn_threshold = float(np.median(positive_profile) * 1.5) if len(positive_profile) else 0.0
        hvn_indices = [
            idx for idx, value in enumerate(volume_by_price)
            if value >= hvn_threshold and value > 0
            and value >= (volume_by_price[idx - 1] if idx > 0 else -1)
            and value >= (volume_by_price[idx + 1] if idx < len(volume_by_price) - 1 else -1)
        ]
        hvn_indices = sorted(hvn_indices, key=lambda idx: volume_by_price[idx], reverse=True)[:3]
        value_area_left = value_area_right = poc_idx
        value_area_volume = float(volume_by_price[poc_idx])
        target_volume = float(volume_by_price.sum()) * 0.70
        while value_area_volume < target_volume and (value_area_left > 0 or value_area_right < len(volume_by_price) - 1):
            left_volume = volume_by_price[value_area_left - 1] if value_area_left > 0 else -1
            right_volume = volume_by_price[value_area_right + 1] if value_area_right < len(volume_by_price) - 1 else -1
            if right_volume > left_volume:
                value_area_right += 1
                value_area_volume += float(right_volume)
            else:
                value_area_left -= 1
                value_area_volume += float(left_volume)
        side = 'BUYERS' if delta_pct >= 8 else 'SELLERS' if delta_pct <= -8 else 'BALANCED'
        return {
            'available': True,
            'net_volume_proxy_pct': round(delta_pct, 1),
            'net_volume_proxy_side': side,
            'rvol': round(rvol, 2) if rvol is not None else None,
            'body_pressure_pct': round(body_pressure_pct, 1),
            'obv_trend_pct': round(float(np.clip(obv_trend_pct, -100.0, 100.0)), 1),
            'cmf20_pct': round(recent_cmf, 1),
            'mfi14': round(float(mfi), 1),
            'delta_trend_pct': round(delta_trend_pct, 1),
            'bar_minutes': infer_bar_minutes(d),
            'profile': {
                'poc': float(centers[poc_idx]),
                'val': float(edges[value_area_left]),
                'vah': float(edges[value_area_right + 1]),
                'bin_width': float(edges[1] - edges[0]),
                'lookback_bars': len(volume),
                'method': 'uniform candle-range allocation estimate',
                'hvn_levels': [
                    {'price': float(centers[idx]), 'volume_share_pct': round(100.0 * float(volume_by_price[idx]) / float(volume_by_price.sum()), 1)}
                    for idx in sorted(hvn_indices)
                ],
            },
            'source': 'OHLCV close-location proxy; no bid/ask trade data',
        }
    except Exception:
        return unavailable

def calculate_trade_delta_analysis(trades, df, zone=None, lookback_bars=20):
    """Summarize signed Bitfinex prints only where candle-time coverage is observable."""
    unavailable = {
        'available': False, 'delta_pct': None, 'signed_volume': None,
        'total_volume': None, 'trade_count': 0, 'covered_bars': 0,
        'source': 'unavailable; no signed public trade feed for this instrument',
    }
    if trades is None or df is None or df.empty:
        return unavailable
    if isinstance(trades, pd.DataFrame):
        if trades.empty or not {'signed_amount', 'price'}.issubset(trades.columns):
            return unavailable
        trade_frame = trades
        if not isinstance(trade_frame.index, pd.DatetimeIndex):
            return unavailable
    else:
        if not trades:
            return unavailable
        try:
            timestamps = pd.to_datetime(
                [int(trade['timestamp_ms']) for trade in trades], unit='ms', utc=True
            )
            trade_frame = pd.DataFrame({
                'signed_amount': [float(trade['signed_amount']) for trade in trades],
                'price': [float(trade['price']) for trade in trades],
            }, index=timestamps)
        except Exception:
            return unavailable
    minutes = infer_bar_minutes(df)
    d = closed_candles(df)
    if not minutes or d is None or d.empty:
        return unavailable
    try:
        if not trade_frame.index.is_monotonic_increasing:
            trade_frame = trade_frame.sort_index()
        interval = pd.Timedelta(minutes=minutes)
        if zone is not None:
            recent = d.tail(lookback_bars)
            start, end = recent.index[0], recent.index[-1] + interval
            bottom, top = sorted((float(zone['bottom']), float(zone['top'])))
            in_window = (trade_frame.index >= start) & (trade_frame.index < end)
            in_zone = trade_frame['price'].between(bottom, top, inclusive='both')
            selected = trade_frame.loc[in_window & in_zone]
            covered_bars = int(selected.index.floor(f'{minutes}min').nunique())
            if len(selected) < 3 or covered_bars < 2:
                return {**unavailable, 'source': 'insufficient signed trades inside this zone and lookback window'}
            signed_volume = float(selected['signed_amount'].sum())
            total_volume = float(selected['signed_amount'].abs().sum())
            if total_volume <= 0:
                return unavailable
            return {
                'available': True,
                'delta_pct': round(100.0 * signed_volume / total_volume, 1),
                'signed_volume': signed_volume,
                'total_volume': total_volume,
                'trade_count': int(len(selected)),
                'covered_bars': covered_bars,
                'window_start': start.isoformat(), 'window_end': end.isoformat(),
                'source': 'Bitfinex signed public trades; single-venue delta',
            }

        earliest = trade_frame.index.min()
        latest = trade_frame.index.max()
        first_full_bar = earliest.ceil(f'{minutes}min')
        last_full_bar = latest.floor(f'{minutes}min') - interval
        starts = d.index[(d.index >= first_full_bar) & (d.index <= last_full_bar)][-lookback_bars:]
        if len(starts) < 3:
            return {**unavailable, 'source': 'insufficient Bitfinex trade-history time coverage for this interval'}
        start, end = starts[0], starts[-1] + interval
        selected = trade_frame.loc[(trade_frame.index >= start) & (trade_frame.index < end)]
        covered_bars = int(selected.index.floor(f'{minutes}min').nunique())
        if len(selected) < 3 or covered_bars < 3:
            return {**unavailable, 'source': 'insufficient signed trades across completed bars'}
        signed_volume = float(selected['signed_amount'].sum())
        total_volume = float(selected['signed_amount'].abs().sum())
        if total_volume <= 0:
            return unavailable
        return {
            'available': True,
            'delta_pct': round(100.0 * signed_volume / total_volume, 1),
            'signed_volume': signed_volume,
            'total_volume': total_volume,
            'trade_count': int(len(selected)),
            'covered_bars': covered_bars,
            'window_start': start.isoformat(), 'window_end': end.isoformat(),
            'source': 'Bitfinex signed public trades; single-venue delta',
        }
    except Exception:
        return unavailable

def score_volume_zone(snap, zone, direction, atr):
    """Measure participation, directional pressure, and rejection at one candidate zone."""
    if not snap or snap.get('df') is None:
        return None
    d = snap['df'].tail(120)
    micro = snap.get('micro') or {}
    analysis = micro.get('volume_analysis') or {}
    if not analysis.get('available') or 'Volume' not in d.columns:
        return None
    try:
        bottom, top = sorted((float(zone['bottom']), float(zone['top'])))
        high = pd.to_numeric(d['High'], errors='coerce').to_numpy(dtype=float)
        low = pd.to_numeric(d['Low'], errors='coerce').to_numpy(dtype=float)
        close = pd.to_numeric(d['Close'], errors='coerce').to_numpy(dtype=float)
        open_price = pd.to_numeric(d['Open'], errors='coerce').to_numpy(dtype=float)
        volume = pd.to_numeric(d['Volume'], errors='coerce').fillna(0).clip(lower=0).to_numpy(dtype=float)
        ranges = high - low
        overlap = np.maximum(0.0, np.minimum(high, top) - np.maximum(low, bottom))
        fractions = np.divide(overlap, ranges, out=np.zeros_like(overlap), where=ranges > 0)
        inside_flat_bar = (ranges <= 0) & (close >= bottom) & (close <= top)
        fractions[inside_flat_bar] = 1.0
        allocated_volume = volume * fractions
        total_volume = float(volume.sum())
        zone_volume = float(allocated_volume.sum())
        if total_volume <= 0 or zone_volume <= 0:
            return None
        close_location = np.divide(2 * (close - low), ranges, out=np.sign(close - open_price), where=ranges > 0) - np.where(ranges > 0, 1.0, 0.0)
        zone_delta_pct = 100.0 * float(np.sum(allocated_volume * np.clip(close_location, -1.0, 1.0))) / zone_volume
        trade_delta = calculate_trade_delta_analysis(snap.get('trade_flow'), d, zone=zone)
        if trade_delta.get('available'):
            zone_delta_pct = float(trade_delta['delta_pct'])
        zone_body_pct = 100.0 * float(np.sum(allocated_volume * np.sign(close - open_price))) / zone_volume
        volume_share_pct = 100.0 * zone_volume / total_volume
        buy_volume_proxy_pct = float(np.clip((100.0 + zone_delta_pct) / 2.0, 0.0, 100.0))
        sell_volume_proxy_pct = 100.0 - buy_volume_proxy_pct
        touched = allocated_volume > 0
        zone_rvol = float(np.mean(allocated_volume[touched]) / np.mean(volume)) if touched.any() and np.mean(volume) > 0 else 0.0
        rejection = (close > top) if direction == 'BUY' else (close < bottom)
        rejection_volume_pct = 100.0 * float(allocated_volume[rejection].sum()) / zone_volume
        recent_volume = volume[-20:]
        recent_body_direction = np.sign((close - open_price)[-20:])
        intended_sign = 1.0 if direction == 'BUY' else -1.0
        impulse_volume = recent_volume[recent_body_direction == intended_sign]
        pullback_volume = recent_volume[recent_body_direction == -intended_sign]
        pullback_volume_ratio = (float(np.mean(pullback_volume) / np.mean(impulse_volume))
                                 if len(pullback_volume) and len(impulse_volume) and np.mean(impulse_volume) > 0 else None)
        if pullback_volume_ratio is None:
            pullback_read, pullback_points = 'no recent countertrend sample', 1.0
        elif pullback_volume_ratio <= 0.8:
            pullback_read, pullback_points = 'countertrend pullback volume lighter than impulse', 1.5
        elif pullback_volume_ratio >= 1.4:
            pullback_read, pullback_points = 'countertrend volume stronger than impulse', 0.0
        else:
            pullback_read, pullback_points = 'countertrend volume near impulse volume', 0.75

        profile = analysis.get('profile') or {}
        poc, val, vah = profile.get('poc'), profile.get('val'), profile.get('vah')
        hvn_levels = profile.get('hvn_levels') or []
        entry = float(zone.get('entry', (bottom + top) / 2.0))
        if poc is not None and bottom <= float(poc) <= top:
            profile_relation, profile_points = 'zone contains POC', 0.5
        elif any(bottom <= float(node['price']) <= top for node in hvn_levels):
            profile_relation, profile_points = 'zone contains estimated HVN', 0.375
        elif val is not None and vah is not None and bottom <= float(vah) and top >= float(val):
            profile_relation, profile_points = 'zone overlaps value area', 0.25
        elif poc is not None and atr and abs(entry - float(poc)) <= 0.5 * atr:
            profile_relation, profile_points = 'entry near POC', 0.125
        else:
            profile_relation, profile_points = 'zone outside value area', 0.0

        indicator_values = [
            zone_delta_pct / 100.0,
            zone_body_pct / 100.0,
            float(analysis.get('obv_trend_pct', 0.0)) / 100.0,
            float(analysis.get('cmf20_pct', 0.0)) / 100.0,
            (float(analysis.get('mfi14', 50.0)) - 50.0) / 50.0,
        ]
        indicator_weights = [0.35, 0.15, 0.20, 0.15, 0.15]
        pressure = sum(value * weight for value, weight in zip(indicator_values, indicator_weights))
        aligned_pressure = pressure if direction == 'BUY' else -pressure
        zone_pressure = 0.7 * (zone_delta_pct / 100.0) + 0.3 * (zone_body_pct / 100.0)
        pressure_points = float(np.clip(1.25 + 1.25 * aligned_pressure, 0.0, 2.5))
        participation_points = 1.0 if volume_share_pct >= 8 else 0.0
        if volume_share_pct >= 20 and zone_rvol >= 1.0:
            participation_points = 1.5
        reaction_points = 2.0 if rejection_volume_pct >= 40 else 1.0 if rejection_volume_pct >= 20 else 0.0
        score = min(8.0, pressure_points + participation_points + reaction_points + profile_points + pullback_points)
        return {
            'score': round(score, 1),
            'zone_delta_proxy_pct': round(zone_delta_pct, 1),
            'zone_delta_is_exchange_reported': bool(trade_delta.get('available')),
            'zone_delta_source': trade_delta.get('source') if trade_delta.get('available') else 'OHLCV close-location proxy',
            'zone_trade_count': trade_delta.get('trade_count', 0),
            'zone_body_pressure_pct': round(zone_body_pct, 1),
            'zone_control': 'BUYERS' if zone_pressure >= 0.08 else 'SELLERS' if zone_pressure <= -0.08 else 'BALANCED',
            'buy_volume_proxy_pct': round(buy_volume_proxy_pct, 1),
            'sell_volume_proxy_pct': round(sell_volume_proxy_pct, 1),
            'net_volume_proxy_pct': round(zone_delta_pct, 1),
            'zone_volume_share_pct': round(volume_share_pct, 1),
            'zone_volume_intensity': (
                'HIGH' if volume_share_pct >= 20 and zone_rvol >= 1.0 else
                'ELEVATED' if volume_share_pct >= 8 or zone_rvol >= 1.5 else 'NORMAL'
            ),
            'zone_rvol': round(zone_rvol, 2),
            'directional_rejection_volume_pct': round(rejection_volume_pct, 1),
            'pullback_vs_impulse_volume_ratio': round(pullback_volume_ratio, 2) if pullback_volume_ratio is not None else None,
            'pullback_volume_read': pullback_read,
            'indicator_consensus': 'BUYERS' if pressure >= 0.08 else 'SELLERS' if pressure <= -0.08 else 'BALANCED',
            'aligned_pressure': round(aligned_pressure, 3),
            'obv_trend_pct': analysis.get('obv_trend_pct'),
            'cmf20_pct': analysis.get('cmf20_pct'),
            'mfi14': analysis.get('mfi14'),
            'rvol': analysis.get('rvol'),
            'bar_minutes': analysis.get('bar_minutes'),
            'profile_relation': profile_relation,
            'hvn_levels': hvn_levels,
            'poc': profile.get('poc'), 'val': profile.get('val'), 'vah': profile.get('vah'),
        }
    except Exception:
        return None

def score_multi_timeframe_volume_zone(volume_frames, zone, direction, atr):
    """Compare zone evidence across M10/M15/M30/H1/H4; missing feeds are excluded, not guessed."""
    timeframe_weights = {'M5': 0.5, 'M10': 0.75, 'M15': 1.0, 'M30': 1.25, 'H1': 1.5, 'H4': 1.5}
    observations = {}
    duration_counts = {}
    for label, snap in volume_frames.items():
        observation = score_volume_zone(snap, zone, direction, atr)
        if observation is not None:
            observations[label] = observation
            duration = observation.get('bar_minutes')
            if duration:
                duration_counts[duration] = duration_counts.get(duration, 0) + 1
    if not observations:
        return 4.0, 'volume unavailable; neutral score', {'timeframes': {}}
    weighted = []
    for label, observation in observations.items():
        duration = observation.get('bar_minutes')
        duplicate_adjustment = duration_counts.get(duration, 1) if duration else 1
        weight = timeframe_weights.get(label, 1.0) / duplicate_adjustment
        weighted.append((observation['score'], weight))
    total_weight = sum(weight for _, weight in weighted)
    score = sum(value * weight for value, weight in weighted) / total_weight
    pressure_by_interval = {}
    delta_by_interval = {}
    for label, item in observations.items():
        interval = item.get('bar_minutes') or label
        pressure_by_interval.setdefault(interval, []).append(item['aligned_pressure'])
        delta_by_interval.setdefault(interval, []).append(item['zone_delta_proxy_pct'])
    pressure_values = [float(np.mean(values)) for values in pressure_by_interval.values()]
    net_volume_proxy_pct = float(np.mean([
        np.mean(values) for values in delta_by_interval.values()
    ]))
    buy_volume_proxy_pct = float(np.clip((100.0 + net_volume_proxy_pct) / 2.0, 0.0, 100.0))
    sell_volume_proxy_pct = 100.0 - buy_volume_proxy_pct
    aligned_count = sum(value > 0.08 for value in pressure_values)
    opposing_count = sum(value < -0.08 for value in pressure_values)
    pullback_by_interval = {}
    for label, item in observations.items():
        interval = item.get('bar_minutes') or label
        pullback_by_interval.setdefault(interval, []).append(item)
    orderly_pullbacks = 0
    heavy_countertrend = 0
    for interval_items in pullback_by_interval.values():
        interval_pressure = float(np.mean([item['aligned_pressure'] for item in interval_items]))
        ratios = [item['pullback_vs_impulse_volume_ratio'] for item in interval_items
                  if item.get('pullback_vs_impulse_volume_ratio') is not None]
        interval_ratio = float(np.mean(ratios)) if ratios else None
        orderly_pullbacks += interval_ratio is not None and interval_ratio <= 0.8 and interval_pressure > 0.08
        heavy_countertrend += interval_ratio is not None and interval_ratio >= 1.4 and interval_pressure < -0.08
    if orderly_pullbacks >= 2 and aligned_count >= opposing_count:
        retest_assessment = 'Potential orderly retracement: countertrend volume is lighter in multiple frames; wait for confirmation at the structural zone.'
    elif heavy_countertrend:
        retest_assessment = 'Countertrend volume is elevated in one or more frames; the structural retest is not volume-confirmed.'
    else:
        retest_assessment = 'Volume does not clearly confirm a reload; use the structural zone and wait for price-action confirmation.'
    details = {
        'score': round(score, 1),
        'timeframes': observations,
        'retest_levels': {'zone_bottom': float(zone['bottom']), 'zone_top': float(zone['top']), 'limit_entry': float(zone.get('entry', (zone['bottom'] + zone['top']) / 2.0))},
        'retest_assessment': retest_assessment,
        'aligned_timeframes': aligned_count,
        'opposing_timeframes': opposing_count,
        'unique_source_intervals': len(pressure_by_interval),
        'available_timeframes': list(observations),
        'reported_trade_delta_intervals': sum(
            bool(item.get('zone_delta_is_exchange_reported')) for item in observations.values()
        ),
        'net_volume_proxy_pct': round(net_volume_proxy_pct, 1),
        'buy_volume_proxy_pct': round(buy_volume_proxy_pct, 1),
        'sell_volume_proxy_pct': round(sell_volume_proxy_pct, 1),
        'volume_pressure': ('BUYERS' if net_volume_proxy_pct >= 8 else
                            'SELLERS' if net_volume_proxy_pct <= -8 else 'BALANCED'),
        'volume_pressure_basis': (
            'mixed venue-specific signed trade delta and OHLCV close-location estimates; not consolidated flow'
            if any(item.get('zone_delta_is_exchange_reported') for item in observations.values())
            else 'OHLCV close-location estimate; not actual aggressor-side volume'
        ),
    }
    summary = f"{aligned_count}/{len(pressure_by_interval)} source intervals aligned; {opposing_count} opposing; {retest_assessment}"
    return score, summary, details

def ema_trend(d, atr):
    try:
        close = pd.to_numeric(d['Close'], errors='coerce')
        e21 = close.ewm(span=21, adjust=False).mean()
        e50 = close.ewm(span=50, adjust=False).mean()
        last = float(close.iloc[-1])
        slope = float(e50.iloc[-1] - e50.iloc[-6]) / atr if len(e50) > 56 and atr else 0.0
        if last > e21.iloc[-1] > e50.iloc[-1] and slope > 0:
            state = 'BULLISH'
        elif last < e21.iloc[-1] < e50.iloc[-1] and slope < 0:
            state = 'BEARISH'
        else:
            state = 'NEUTRAL'
        return {'state': state, 'e21': float(e21.iloc[-1]), 'e50': float(e50.iloc[-1]), 'slope_atr': round(slope, 2)}
    except Exception:
        return {'state': 'NEUTRAL', 'e21': None, 'e50': None, 'slope_atr': 0.0}

# =============================================================================
# ── V3 CORE: MARKET STRUCTURE ENGINE ────────────────────────────────────────
# Confirmed pivots -> ATR-filtered zig-zag -> HH/HL/LH/LL classification ->
# close-based BOS/CHOCH -> mitigation-aware order blocks & FVGs -> liquidity
# pools -> dealing range. Everything works on CLOSED candles only.
# =============================================================================
def find_pivots(df, left=3, right=3):
    highs = df['High'].to_numpy(dtype=float)
    lows = df['Low'].to_numpy(dtype=float)
    idx = df.index
    out = []
    for i in range(left, len(df) - right):
        h = highs[i]
        if h > highs[i - left:i].max() and h >= highs[i + 1:i + right + 1].max():
            out.append({'i': i, 't': idx[i], 'price': float(h), 'type': 'H'})
        l = lows[i]
        if l < lows[i - left:i].min() and l <= lows[i + 1:i + right + 1].min():
            out.append({'i': i, 't': idx[i], 'price': float(l), 'type': 'L'})
    out.sort(key=lambda p: (p['i'], p['type']))
    return out

def _zigzag(pivots, min_leg):
    """Force H/L alternation and drop legs smaller than `min_leg` (ATR-based significance)."""
    out = []
    for p in pivots:
        if not out:
            out.append(p)
            continue
        last = out[-1]
        if p['type'] == last['type']:
            if (p['type'] == 'H' and p['price'] >= last['price']) or (p['type'] == 'L' and p['price'] <= last['price']):
                out[-1] = p
            continue
        if abs(p['price'] - last['price']) < min_leg:
            continue
        out.append(p)
    return out

def _mark_swept(d, pivots):
    """Track the first later trade through each pivot and whether that candle reclaimed it."""
    highs = d['High'].to_numpy(dtype=float)
    lows = d['Low'].to_numpy(dtype=float)
    closes = d['Close'].to_numpy(dtype=float)
    for p in pivots:
        after = p['i'] + 1
        if p['type'] == 'H':
            hits = np.flatnonzero(highs[after:] > p['price'])
            reclaimed = lambda index: closes[index] < p['price']
        else:
            hits = np.flatnonzero(lows[after:] < p['price'])
            reclaimed = lambda index: closes[index] > p['price']
        p['swept'] = bool(len(hits))
        if p['swept']:
            sweep_index = after + int(hits[0])
            p['swept_at'] = d.index[sweep_index]
            p['sweep_reclaimed'] = bool(reclaimed(sweep_index))
    return pivots

def classify_structure(pivots):
    highs = [p for p in pivots if p['type'] == 'H'][-3:]
    lows = [p for p in pivots if p['type'] == 'L'][-3:]
    if len(highs) < 2 or len(lows) < 2:
        return 'RANGE', 'insufficient swings'
    hh, lh = highs[-1]['price'] > highs[-2]['price'], highs[-1]['price'] < highs[-2]['price']
    hl, ll = lows[-1]['price'] > lows[-2]['price'], lows[-1]['price'] < lows[-2]['price']
    if hh and hl:
        return 'BULLISH', 'HH + HL'
    if lh and ll:
        return 'BEARISH', 'LH + LL'
    if hh and ll:
        return 'RANGE', 'expanding range (HH + LL)'
    if lh and hl:
        return 'RANGE', 'contracting range (LH + HL)'
    return 'RANGE', 'mixed swings'

def detect_structure_breaks(d, pivots, right):
    """Close-based BOS/CHOCH. A break only counts when a candle CLOSES beyond the last
    confirmed swing (a wick through a level is a liquidity sweep, not a structure break).
    BOS = break in the direction of the standing structure; CHOCH = break against it."""
    closes = d['Close'].to_numpy(dtype=float)
    n = len(d)
    ordered = sorted(pivots, key=lambda p: p['i'])
    pi = 0
    swing_high = swing_low = None
    state = None
    events = []
    for i in range(n):
        while pi < len(ordered) and ordered[pi]['i'] + right <= i:
            p = ordered[pi]
            pi += 1
            if p['type'] == 'H':
                swing_high = {'price': p['price'], 'broken': False}
            else:
                swing_low = {'price': p['price'], 'broken': False}
        if swing_high and not swing_high['broken'] and closes[i] > swing_high['price']:
            kind = 'CHOCH' if state == 'BEARISH' else 'BOS'
            events.append({'i': i, 't': d.index[i], 'dir': 'BULLISH', 'kind': kind, 'level': swing_high['price'], 'age': n - 1 - i})
            state = 'BULLISH'
            swing_high['broken'] = True
        if swing_low and not swing_low['broken'] and closes[i] < swing_low['price']:
            kind = 'CHOCH' if state == 'BULLISH' else 'BOS'
            events.append({'i': i, 't': d.index[i], 'dir': 'BEARISH', 'kind': kind, 'level': swing_low['price'], 'age': n - 1 - i})
            state = 'BEARISH'
            swing_low['broken'] = True
    return {'events': events[-5:], 'last': events[-1] if events else None, 'state': state}

def _overlap_ratio(a_top, a_bottom, b_top, b_bottom):
    inter = min(a_top, b_top) - max(a_bottom, b_bottom)
    if inter <= 0:
        return 0.0
    return inter / max(1e-12, min(a_top - a_bottom, b_top - b_bottom))

def find_order_blocks(d, atr, disp_atr=1.0, impulse_lookback=5, max_age=200, max_keep=6):
    """Institutional order block: the last opposite-colour candle before a DISPLACEMENT candle
    (body >= disp_atr * ATR) that closes beyond the prior `impulse_lookback` candles' extreme.
    Mitigation-aware: a zone whose distal edge has been CLOSED through is dead and dropped; the
    number of times price has re-entered it (`touches`) is tracked because tested zones are weaker.
    The old detector only looked at the last 3 candles, so its 'order blocks' were just the most
    recent candles — they moved every bar."""
    o = d['Open'].to_numpy(dtype=float)
    h = d['High'].to_numpy(dtype=float)
    l = d['Low'].to_numpy(dtype=float)
    c = d['Close'].to_numpy(dtype=float)
    n = len(d)
    zones = []
    for i in range(max(impulse_lookback + 1, n - max_age), n):
        body = abs(c[i] - o[i])
        if body < disp_atr * atr:
            continue
        prev_hi = h[i - impulse_lookback:i].max()
        prev_lo = l[i - impulse_lookback:i].min()
        zone = None
        if c[i] > o[i] and c[i] > prev_hi:
            for k in range(i - 1, i - impulse_lookback - 1, -1):
                if c[k] < o[k]:
                    zone = {'type': 'BULLISH_OB', 'top': h[k], 'bottom': l[k], 'j': k}
                    break
        elif c[i] < o[i] and c[i] < prev_lo:
            for k in range(i - 1, i - impulse_lookback - 1, -1):
                if c[k] > o[k]:
                    zone = {'type': 'BEARISH_OB', 'top': h[k], 'bottom': l[k], 'j': k}
                    break
        if zone is None:
            continue
        j = zone['j']
        if (zone['top'] - zone['bottom']) > 2.0 * atr:  # oversized candle -> use its body only
            zone['top'], zone['bottom'] = max(o[j], c[j]), min(o[j], c[j])
        touches, inside, mitigated = 0, False, False
        for k in range(i + 1, n):
            if zone['type'] == 'BULLISH_OB':
                if c[k] < zone['bottom']:
                    mitigated = True
                    break
                if l[k] <= zone['top']:
                    if not inside:
                        touches += 1
                    inside = True
                else:
                    inside = False
            else:
                if c[k] > zone['top']:
                    mitigated = True
                    break
                if h[k] >= zone['bottom']:
                    if not inside:
                        touches += 1
                    inside = True
                else:
                    inside = False
        if mitigated or zone['top'] <= zone['bottom']:
            continue
        disp = body / atr
        zones.append({
            'type': zone['type'], 'top': float(zone['top']), 'bottom': float(zone['bottom']),
            'mid': float((zone['top'] + zone['bottom']) / 2.0), 'touches': touches,
            'strength': 'STRONG' if disp >= 2.0 else 'MODERATE', 'disp_atr': round(disp, 2),
            'j': j, 't': d.index[j], 'age': n - 1 - j,
        })
    zones.sort(key=lambda z: z['j'], reverse=True)
    kept = []
    for z in zones:
        if any(k['type'] == z['type'] and _overlap_ratio(z['top'], z['bottom'], k['top'], k['bottom']) > 0.5 for k in kept):
            continue
        kept.append(z)
    return kept[:max_keep * 2]

def find_fvgs(d, atr, min_gap_atr=0.25, max_age=200, max_keep=6):
    """Three-candle imbalances that are still (at least partly) UNFILLED. The remaining
    unfilled slice is what's returned as the zone."""
    h = d['High'].to_numpy(dtype=float)
    l = d['Low'].to_numpy(dtype=float)
    c = d['Close'].to_numpy(dtype=float)
    n = len(d)
    out = []
    for i in range(max(2, n - max_age), n):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= min_gap_atr * atr:
            bottom, top = float(h[i - 2]), float(l[i])
            lowest = top
            for k in range(i + 1, n):
                lowest = min(lowest, l[k])
                if lowest <= bottom:
                    break
            if lowest <= bottom:
                continue
            remaining_top = min(top, lowest)
            if remaining_top - bottom < 0.1 * atr:
                continue
            out.append({'type': 'BULLISH_FVG', 'top': remaining_top, 'bottom': bottom, 'mid': (remaining_top + bottom) / 2.0,
                        'touches': 1 if lowest < top else 0, 'i': i, 't': d.index[i], 'age': n - 1 - i})
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= min_gap_atr * atr:
            top, bottom = float(l[i - 2]), float(h[i])
            highest = bottom
            for k in range(i + 1, n):
                highest = max(highest, h[k])
                if highest >= top:
                    break
            if highest >= top:
                continue
            remaining_bottom = max(bottom, highest)
            if top - remaining_bottom < 0.1 * atr:
                continue
            out.append({'type': 'BEARISH_FVG', 'top': top, 'bottom': remaining_bottom, 'mid': (top + remaining_bottom) / 2.0,
                        'touches': 1 if highest > bottom else 0, 'i': i, 't': d.index[i], 'age': n - 1 - i})
    out.sort(key=lambda z: z['i'], reverse=True)
    return out[:max_keep * 2]

def find_liquidity_pools(pivots, atr, tol_atr=0.2, max_pivots=10):
    """Equal highs / equal lows (2+ un-swept pivots within tolerance) = resting stop liquidity."""
    result = {'eqh': [], 'eql': []}
    for ptype, key in (('H', 'eqh'), ('L', 'eql')):
        pts = [p for p in pivots if p['type'] == ptype and not p.get('swept')][-max_pivots:]
        used = set()
        for a in range(len(pts)):
            if a in used:
                continue
            group = [a]
            for b in range(a + 1, len(pts)):
                if b not in used and abs(pts[b]['price'] - pts[a]['price']) <= tol_atr * atr:
                    group.append(b)
            if len(group) >= 2:
                used.update(group)
                prices = [pts[g]['price'] for g in group]
                result[key].append({'level': max(prices) if ptype == 'H' else min(prices), 'count': len(group)})
    return result

def summarize_liquidity_context(snaps, levels, price):
    """Summarize observed sweeps and nearby unswept liquidity without implying order-book data."""
    sweeps, above, below = [], [], []

    def add_pool(collection, kind, timeframe, level, count=1):
        level = float(level)
        collection.append({
            'kind': kind, 'timeframe': timeframe, 'level': level,
            'distance': round(abs(level - float(price)), 6), 'count': int(count),
        })

    for timeframe in ('H4', 'H1'):
        snap = snaps.get(timeframe)
        if not snap:
            continue
        for pivot in snap.get('pivots') or []:
            collection = above if pivot['type'] == 'H' else below
            if pivot.get('swept'):
                age_bars = len(snap.get('df', [])) - int(pivot.get('i', 0))
                if age_bars <= 20:
                    sweeps.append({
                        'timeframe': timeframe,
                        'side': 'buy-side' if pivot['type'] == 'H' else 'sell-side',
                        'level': float(pivot['price']),
                        'time': pivot.get('swept_at'),
                        'reclaimed': bool(pivot.get('sweep_reclaimed')),
                    })
            elif (pivot['type'] == 'H' and pivot['price'] > price) or (pivot['type'] == 'L' and pivot['price'] < price):
                add_pool(collection, 'swing high' if pivot['type'] == 'H' else 'swing low',
                         timeframe, pivot['price'])
        for pool in (snap.get('liquidity') or {}).get('eqh') or []:
            if pool['level'] > price:
                add_pool(above, 'equal highs', timeframe, pool['level'], pool['count'])
        for pool in (snap.get('liquidity') or {}).get('eql') or []:
            if pool['level'] < price:
                add_pool(below, 'equal lows', timeframe, pool['level'], pool['count'])

    for name in ('PDH', 'PWH'):
        if levels.get(name) is not None and levels[name] > price:
            add_pool(above, name, 'prior period', levels[name])
    for name in ('PDL', 'PWL'):
        if levels.get(name) is not None and levels[name] < price:
            add_pool(below, name, 'prior period', levels[name])

    sweeps.sort(
        key=lambda item: parse_ts(item.get('time')).value if parse_ts(item.get('time')) is not None else -1,
        reverse=True,
    )
    above.sort(key=lambda item: item['distance'])
    below.sort(key=lambda item: item['distance'])
    return {'recent_sweeps': sweeps[:8], 'potential_above': above[:8], 'potential_below': below[:8]}

def dealing_range(d, pivots, atr):
    highs = [p['price'] for p in pivots if p['type'] == 'H'][-2:]
    lows = [p['price'] for p in pivots if p['type'] == 'L'][-2:]
    if highs and lows:
        hi, lo = max(highs), min(lows)
    else:
        hi, lo = float(d['High'].tail(100).max()), float(d['Low'].tail(100).min())
    hi = max(hi, float(d['High'].tail(3).max()))
    lo = min(lo, float(d['Low'].tail(3).min()))
    if hi - lo < 2.0 * atr:
        hi, lo = float(d['High'].tail(100).max()), float(d['Low'].tail(100).min())
    rng = max(hi - lo, 1e-9)
    return {
        'high': float(hi), 'low': float(lo), 'eq': float((hi + lo) / 2.0),
        'ote_buy': (float(hi - 0.79 * rng), float(hi - 0.62 * rng)),    # (bottom, top) retracement 62-79% from the high
        'ote_sell': (float(lo + 0.62 * rng), float(lo + 0.79 * rng)),   # (bottom, top) retracement 62-79% from the low
    }

def range_pos(rng, price):
    try:
        span = rng['high'] - rng['low']
        return (float(price) - rng['low']) / span if span > 0 else 0.5
    except Exception:
        return 0.5

def classify_candles(d, lookback=10):
    """Per-candle pattern read (STRONG_BULLISH/BEARISH, DOJI, REJECTION_HIGH/LOW, HAMMER/
    INVERTED_HAMMER, SHOOTING_STAR/HANGING_MAN) over the last `lookback` CLOSED candles. Used
    only as an LTF confirmation input (is a pullback actually reversing right now) — it has no
    vote on HTF direction."""
    if d is None or len(d) < 3:
        return []
    o = d['Open'].to_numpy(dtype=float)
    h = d['High'].to_numpy(dtype=float)
    l = d['Low'].to_numpy(dtype=float)
    c = d['Close'].to_numpy(dtype=float)
    n = len(d)
    out = []
    for i in range(max(0, n - lookback), n):
        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        upper = h[i] - max(o[i], c[i])
        lower = min(o[i], c[i]) - l[i]
        body_ratio, upper_ratio, lower_ratio = body / rng, upper / rng, lower / rng
        ctype = 'BULLISH' if c[i] > o[i] else 'BEARISH' if c[i] < o[i] else 'DOJI'
        if body_ratio > 0.7 and ctype != 'DOJI':
            pattern = 'STRONG_' + ctype
        elif body_ratio < 0.3:
            pattern = 'DOJI'
        elif upper_ratio > 0.6:
            pattern = 'REJECTION_HIGH'
        elif lower_ratio > 0.6:
            pattern = 'REJECTION_LOW'
        elif upper_ratio > 0.4 and body_ratio < 0.4:
            pattern = 'SHOOTING_STAR' if ctype == 'BEARISH' else 'HANGING_MAN'
        elif lower_ratio > 0.4 and body_ratio < 0.4:
            pattern = 'HAMMER' if ctype == 'BULLISH' else 'INVERTED_HAMMER'
        else:
            pattern = 'NORMAL'
        out.append({'t': d.index[i], 'type': ctype, 'pattern': pattern,
                    'body_ratio': round(body_ratio, 2), 'upper_wick_ratio': round(upper_ratio, 2),
                    'lower_wick_ratio': round(lower_ratio, 2), 'close': float(c[i])})
    return out

def candle_pattern_signal(direction, candles, max_pts=2.0):
    """Does the most recent CLOSED candle actually support this direction right now? Wick-ratio
    based (robust) with the named pattern kept for the human-readable explanation. Returns a
    score in [0, max_pts] plus a one-line detail string for transparency in the reasoning/notes."""
    if not candles:
        return {'score': max_pts * 0.4, 'detail': None}
    last = candles[-1]
    buy = direction == 'BUY'
    wick_support = last['lower_wick_ratio'] if buy else last['upper_wick_ratio']
    wick_oppose = last['upper_wick_ratio'] if buy else last['lower_wick_ratio']
    strong_support = last['pattern'] == ('STRONG_BULLISH' if buy else 'STRONG_BEARISH')
    strong_oppose = last['pattern'] == ('STRONG_BEARISH' if buy else 'STRONG_BULLISH')
    if strong_support or wick_support >= 0.5:
        return {'score': max_pts, 'detail': f"last candle {last['pattern']} supports {direction} (wick {wick_support:.0%})"}
    if strong_oppose or wick_oppose >= 0.5:
        return {'score': 0.0, 'detail': f"last candle {last['pattern']} contradicts {direction} (wick {wick_oppose:.0%})"}
    return {'score': max_pts * 0.4, 'detail': f"last candle {last['pattern']} is neutral"}

def analyze_structure(df, label, left=3, right=3, leg_atr=1.0, ob_disp_atr=1.0, fvg_min_atr=0.25, liq_tol_atr=0.2):
    """One consistent structural snapshot for a timeframe, built from CLOSED candles only."""
    d = closed_candles(df)
    if d is None or len(d) < 40:
        return None
    try:
        d = d.tail(600).copy()
        atr = calculate_atr(d)
        if not atr or atr <= 0:
            return None
        piv = _zigzag(find_pivots(d, left, right), atr * leg_atr)
        piv = _mark_swept(d, piv)
        trend, pattern = classify_structure(piv)
        breaks = detect_structure_breaks(d, piv, right)
        return {
            'label': label, 'df': d, 'atr': atr, 'close': float(d['Close'].iloc[-1]),
            'pivots': piv, 'trend': trend, 'pattern': pattern, 'breaks': breaks,
            'order_blocks': find_order_blocks(d, atr, disp_atr=ob_disp_atr),
            'fvgs': find_fvgs(d, atr, min_gap_atr=fvg_min_atr),
            'liquidity': find_liquidity_pools(piv, atr, tol_atr=liq_tol_atr),
            'breakers': find_breakers(d, atr),
            'ifvgs': find_ifvgs(d, atr),
            'bprs': find_bprs(d, atr),
            'impulse_ote': impulse_ote_zone(d, piv, breaks, atr),
            'sweeps': detect_sweeps(d, piv, atr),
            'ema': ema_trend(d, atr),
            'rsi': compute_rsi_last(d['Close']),
            'range': dealing_range(d, piv, atr),
            'micro': calculate_microstructure(d),
            'candles': classify_candles(d),
        }
    except Exception as exc:
        print(f"⚠️ analyze_structure({label}) failed: {exc}")
        traceback.print_exc()
        return None

def prior_period_levels(h1_df):
    """Previous-day and previous-week high/low from H1 — the levels the market reliably reacts to."""
    levels = {}
    try:
        d = closed_candles(h1_df)
        if d is None or len(d) < 30:
            return levels
        idx = d.index.tz_convert('UTC') if d.index.tz is not None else d.index.tz_localize('UTC')
        days = d.groupby(idx.normalize())
        keys = sorted(days.groups.keys())
        if len(keys) >= 2:
            prev = days.get_group(keys[-2])
            levels['PDH'], levels['PDL'] = float(prev['High'].max()), float(prev['Low'].min())
        weeks = d.groupby(idx.tz_localize(None).to_period('W'))
        wkeys = sorted(weeks.groups.keys())
        if len(wkeys) >= 2:
            prev = weeks.get_group(wkeys[-2])
            levels['PWH'], levels['PWL'] = float(prev['High'].max()), float(prev['Low'].min())
    except Exception as exc:
        print(f"⚠️ prior_period_levels failed: {exc}")
    return levels

def compute_dxy_context(all_data):
    """DXY direction from H1 + H4 EMA trend (replaces the cumulative-VWAP read)."""
    try:
        dxy = all_data.get('DXY', {}) or {}
        h1 = closed_candles(dxy.get('H1'))
        h4 = closed_candles(ensure_h4(dxy.get('H1'), dxy.get('H4')))
        states = []
        for frame in (h1, h4):
            if frame is not None and not frame.empty and len(frame) >= 60:
                states.append(ema_trend(frame, calculate_atr(frame) or 1.0)['state'])
        if not states:
            return {'direction': 'NEUTRAL', 'detail': 'DXY data unavailable'}
        if all(s == 'BULLISH' for s in states):
            direction = 'BULLISH'
        elif all(s == 'BEARISH' for s in states):
            direction = 'BEARISH'
        else:
            direction = 'NEUTRAL'
        last = float(h1['Close'].iloc[-1]) if h1 is not None and not h1.empty else None
        return {'direction': direction, 'detail': f"DXY last {last} | H1/H4 EMA trend: {', '.join(states)}"}
    except Exception:
        return {'direction': 'NEUTRAL', 'detail': 'DXY data unavailable'}

def dxy_relation(symbol, direction, dxy):
    if symbol not in ('XAUUSD', 'EURUSD', 'BTCUSD') or not dxy:
        return 'NEUTRAL'
    d = dxy.get('direction')
    if d == 'NEUTRAL':
        return 'NEUTRAL'
    supportive = (direction == 'BUY' and d == 'BEARISH') or (direction == 'SELL' and d == 'BULLISH')
    return 'CONFIRMING' if supportive else 'CONTRADICTING'


# =============================================================================
# ── V3 CORE: PAIR CONFIG ────────────────────────────────────────────────────
# =============================================================================
def get_pair_config(symbol):
    """Entry band, stop and target rules are now sized from the H1 ATR (the timeframe the thesis
    lives on). The old band (max ~0.85% / 450pts on BTC, 0.9 ATR of M15) rejected almost every
    genuine HTF zone and pushed entries onto whatever M15 candle had just printed."""
    base = {
        'digits': 2, 'tick_size': 0.01,
        'min_rr': 1.5, 'max_rr': 4.0,
        'htf_min_gap_atr': 0.15, 'htf_max_gap_atr': 3.0, 'htf_max_gap_pct': 0.012,
        'min_stop_atr': 0.8, 'max_stop_atr': 3.0, 'max_risk_pct': 0.012,
        'stop_buffer_atr': 0.30, 'tp_buffer_atr': 0.15,
        'plan_expiry_hours': None,
        'ob_disp_atr': 1.0, 'fvg_min_atr': 0.25, 'liq_tol_atr': 0.2,
        'min_dist_pct': 0.0015,
        'score_floor': MINIMUM_CONFLUENCE_SCORE,
    }
    overrides = {
        'XAUUSD': {'htf_max_gap_pct': 0.012, 'max_risk_pct': 0.012},
        'EURUSD': {'digits': 5, 'tick_size': 0.00001, 'htf_max_gap_pct': 0.007, 'max_risk_pct': 0.006, 'min_dist_pct': 0.0008},
        'BTCUSD': {'htf_max_gap_pct': 0.025, 'max_risk_pct': 0.03},
        'US30': {'digits': 1, 'tick_size': 0.1, 'htf_max_gap_pct': 0.012, 'max_risk_pct': 0.012},
    }
    return {**base, **overrides.get(symbol, {})}

def htf_entry_gap_bounds(price, atr_h1, cfg):
    min_gap = max(float(cfg['tick_size']) * 5.0, float(atr_h1) * float(cfg['htf_min_gap_atr']), float(price) * 0.0002)
    max_gap = min(float(atr_h1) * float(cfg['htf_max_gap_atr']), float(price) * float(cfg['htf_max_gap_pct']))
    if max_gap <= min_gap:
        max_gap = min_gap * 3.0
    return min_gap, max_gap

# =============================================================================
# ── V3 CORE: HTF BIAS (H4 + H1 ONLY) WITH PERSISTENT HYSTERESIS ─────────────
# The LTFs (M10/M15/M30) have NO vote in direction any more. The old MTF score gave M10/M15/M30
# a combined weight of 3.5 vs 5.0 for H1/H4, so ten-minute noise regularly out-voted the
# structure that actually matters — that is how a BUY at 20:53 became a SELL at 00:03.
# =============================================================================
# =============================================================================
# ── V4 CORE: NEW ICT DETECTORS (closed candles only) ────────────────────────
# Breaker blocks, inversion FVGs, balanced price ranges, impulse-leg OTE,
# explicit sweep list and session ranges. All feed collect_entry_zones() and
# the phase classifier; none can move SL/TP away from structure.
# =============================================================================
def _ob_candidates(d, atr, disp_atr=1.0, impulse_lookback=5, max_age=250):
    """Every displacement order-block origin (mitigated or not) as raw dicts."""
    o = d['Open'].to_numpy(dtype=float); h = d['High'].to_numpy(dtype=float)
    l = d['Low'].to_numpy(dtype=float); c = d['Close'].to_numpy(dtype=float)
    n = len(d); out = []
    if not atr or atr <= 0:
        return out
    for i in range(max(impulse_lookback + 1, n - max_age), n):
        body = abs(c[i] - o[i])
        if body < disp_atr * atr:
            continue
        prev_hi = h[i - impulse_lookback:i].max(); prev_lo = l[i - impulse_lookback:i].min()
        zone = None
        if c[i] > o[i] and c[i] > prev_hi:
            for k in range(i - 1, i - impulse_lookback - 1, -1):
                if c[k] < o[k]:
                    zone = {'type': 'BULLISH_OB', 'top': float(h[k]), 'bottom': float(l[k]), 'j': k, 'i': i}
                    break
        elif c[i] < o[i] and c[i] < prev_lo:
            for k in range(i - 1, i - impulse_lookback - 1, -1):
                if c[k] > o[k]:
                    zone = {'type': 'BEARISH_OB', 'top': float(h[k]), 'bottom': float(l[k]), 'j': k, 'i': i}
                    break
        if zone is None:
            continue
        if zone['top'] - zone['bottom'] > 2.0 * atr:
            jj = zone['j']
            zone['top'], zone['bottom'] = float(max(o[jj], c[jj])), float(min(o[jj], c[jj]))
        if zone['top'] > zone['bottom']:
            out.append(zone)
    return out

def find_breakers(d, atr, max_keep=4):
    """A bullish OB that later CLOSES through its distal edge flips to a bearish breaker
    (resistance); mirror for bearish OBs. Dropped if price closes back through the whole
    zone after the violation (breaker failed/reclaimed)."""
    o = d['Open'].to_numpy(dtype=float); h = d['High'].to_numpy(dtype=float)
    l = d['Low'].to_numpy(dtype=float); c = d['Close'].to_numpy(dtype=float)
    n = len(d); out = []
    for z in _ob_candidates(d, atr):
        i = z['i']; top, bottom = z['top'], z['bottom']
        violated_at = None
        for k in range(i + 1, min(n, i + 81)):
            if z['type'] == 'BULLISH_OB' and c[k] < bottom:
                violated_at = k; break
            if z['type'] == 'BEARISH_OB' and c[k] > top:
                violated_at = k; break
        if violated_at is None:
            continue
        reclaimed = any((c[k] > top) if z['type'] == 'BULLISH_OB' else (c[k] < bottom)
                        for k in range(violated_at + 1, n))
        if reclaimed:
            continue
        flipped = 'BEARISH_BREAKER' if z['type'] == 'BULLISH_OB' else 'BULLISH_BREAKER'
        out.append({'type': flipped, 'top': top, 'bottom': bottom, 'mid': (top + bottom) / 2.0,
                    'touches': 0, 'j': z['j'], 't': d.index[z['j']], 'violated_at': d.index[violated_at],
                    'age': n - 1 - z['j']})
    out.sort(key=lambda x: x['j'], reverse=True)
    kept = []
    for z in out:
        if any(k['type'] == z['type'] and _overlap_ratio(z['top'], z['bottom'], k['top'], k['bottom']) > 0.5 for k in kept):
            continue
        kept.append(z)
    return kept[:max_keep * 2]

def find_ifvgs(d, atr, min_gap_atr=0.25, max_age=250, max_keep=6):
    """Inversion FVG: a normal FVG that price CLOSES fully through flips role. A bullish FVG
    violated by a close below its bottom becomes a bearish IFVG (entry zone for shorts)."""
    h = d['High'].to_numpy(dtype=float); l = d['Low'].to_numpy(dtype=float)
    c = d['Close'].to_numpy(dtype=float); n = len(d); out = []
    if not atr or atr <= 0:
        return out
    for i in range(max(2, n - max_age), n):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= min_gap_atr * atr:
            bottom, top, flip = float(h[i - 2]), float(l[i]), 'BEARISH_IFVG'
            violated_at = next((k for k in range(i + 1, n) if c[k] < bottom), None)
            if violated_at is None:
                continue
            if any(c[k] > top for k in range(violated_at + 1, n)):
                continue
            out.append({'type': flip, 'top': top, 'bottom': bottom, 'mid': (top + bottom) / 2.0,
                        'touches': 0, 'i': i, 't': d.index[i], 'violated_at': d.index[violated_at], 'age': n - 1 - i})
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= min_gap_atr * atr:
            top, bottom, flip = float(l[i - 2]), float(h[i]), 'BULLISH_IFVG'
            violated_at = next((k for k in range(i + 1, n) if c[k] > top), None)
            if violated_at is None:
                continue
            if any(c[k] < bottom for k in range(violated_at + 1, n)):
                continue
            out.append({'type': flip, 'top': top, 'bottom': bottom, 'mid': (top + bottom) / 2.0,
                        'touches': 0, 'i': i, 't': d.index[i], 'violated_at': d.index[violated_at], 'age': n - 1 - i})
    out.sort(key=lambda x: x['i'], reverse=True)
    return out[:max_keep * 2]

def find_bprs(d, atr, max_keep=4):
    """Balanced price range: overlap of a live bullish FVG and a live bearish FVG."""
    bulls = [f for f in find_fvgs(d, atr) if f['type'] == 'BULLISH_FVG']
    bears = [f for f in find_fvgs(d, atr) if f['type'] == 'BEARISH_FVG']
    out = []
    for b in bulls:
        for s in bears:
            top = min(b['top'], s['top']); bottom = max(b['bottom'], s['bottom'])
            if top > bottom:
                out.append({'type': 'BPR', 'top': float(top), 'bottom': float(bottom),
                            'mid': (top + bottom) / 2.0, 'touches': 0,
                            't': max(b['t'], s['t']), 'age': min(b['age'], s['age'])})
    out.sort(key=lambda x: x['age'])
    return out[:max_keep]

def impulse_ote_zone(d, pivots, breaks, atr):
    """OTE (62-79%, sweet spot 70.5%) anchored to the last BOS impulse leg, not the whole
    dealing range. Returns None until a close-based BOS exists."""
    try:
        events = (breaks or {}).get('events') or []
        if not events:
            return None
        ev = events[-1]; bi = int(ev['i'])
        lo_i = max(0, bi - 80)
        leg = d.iloc[lo_i:bi + 1]
        if len(leg) < 5:
            return None
        leg_lo = float(pd.to_numeric(leg['Low'], errors='coerce').min())
        leg_hi = float(pd.to_numeric(leg['High'], errors='coerce').max())
        span = leg_hi - leg_lo
        if span <= 0:
            return None
        if ev['dir'] == 'BULLISH':
            return {'type': 'IMPULSE_OTE_BUY', 'bottom': leg_hi - 0.79 * span, 'top': leg_hi - 0.62 * span,
                    'mid': leg_hi - 0.705 * span, 't': ev['t'], 'age': len(d) - 1 - bi}
        return {'type': 'IMPULSE_OTE_SELL', 'bottom': leg_lo + 0.62 * span, 'top': leg_lo + 0.79 * span,
                'mid': leg_lo + 0.705 * span, 't': ev['t'], 'age': len(d) - 1 - bi}
    except Exception:
        return None

def detect_sweeps(d, pivots, atr):
    """Explicit sweep list (level, time, reclaimed?, depth beyond level in ATR)."""
    if d is None or len(d) == 0:
        return []
    highs = d['High'].to_numpy(dtype=float); lows = d['Low'].to_numpy(dtype=float)
    idx_pos = {ts: pos for pos, ts in enumerate(d.index)}
    out = []
    for p in pivots or []:
        if not p.get('swept'):
            continue
        swept_at = p.get('swept_at')
        si = idx_pos.get(swept_at)
        if si is None:
            continue
        if p['type'] == 'H':
            depth = (float(highs[p['i'] + 1:si + 1].max()) - p['price']) if si > p['i'] else 0.0
            side = 'buy-side'
        else:
            depth = (p['price'] - float(lows[p['i'] + 1:si + 1].min())) if si > p['i'] else 0.0
            side = 'sell-side'
        out.append({'side': side, 'level': float(p['price']), 't': swept_at,
                    'reclaimed': bool(p.get('sweep_reclaimed')), 'pivot_i': p['i'],
                    'age_bars': len(d) - 1 - si,
                    'depth_atr': round(depth / atr, 2) if atr else None})
    out.sort(key=lambda x: x['age_bars'])
    return out[:8]

def session_range_levels(df):
    """Today's Asia (00-07 UTC) / London (07-12) / New York (12-21) extremes from closed
    intraday candles. These are observed traded ranges, useful liquidity markers."""
    out = {}
    try:
        d = closed_candles(df)
        if d is None or len(d) < 10:
            return out
        idx = d.index.tz_convert('UTC') if d.index.tz is not None else d.index.tz_localize('UTC')
        today = idx[-1].normalize()
        day = d[idx.normalize() == today]
        if day.empty:
            return out
        hours = day.index.hour.to_numpy()
        for name, lo_h, hi_h in (('ASIA', 0, 7), ('LONDON', 7, 12), ('NEWYORK', 12, 21)):
            mask = (hours >= lo_h) & (hours < hi_h)
            if mask.sum() >= 2:
                seg = day.iloc[np.flatnonzero(mask)]
                out[f'{name}_H'] = float(seg['High'].max())
                out[f'{name}_L'] = float(seg['Low'].min())
    except Exception:
        pass
    return out

def _snap_bias_score(snap):
    """-100..+100 directional score for one HTF snapshot, plus the evidence behind it."""
    if not snap:
        return 0.0, []
    label = snap['label']
    score, notes = 0.0, []
    if snap['trend'] == 'BULLISH':
        score += 20
        notes.append(f"{label} structure {snap['pattern']}")
    elif snap['trend'] == 'BEARISH':
        score -= 20
        notes.append(f"{label} structure {snap['pattern']}")
    else:
        notes.append(f"{label} structure ranging ({snap['pattern']})")
    state = snap['breaks']['state']
    if state == 'BULLISH':
        score += 14
    elif state == 'BEARISH':
        score -= 14
    last = snap['breaks']['last']
    if last:
        notes.append(f"{label} last close-based break: {last['kind']} {last['dir'].lower()} at {last['level']:.5g} ({last['age']} bars ago)")
        if last['kind'] == 'CHOCH' and last['age'] <= 24:
            score += 6 if last['dir'] == 'BULLISH' else -6
    ema_state = snap['ema']['state']
    if ema_state == 'BULLISH':
        score += 12
        notes.append(f"{label} price>EMA21>EMA50")
    elif ema_state == 'BEARISH':
        score -= 12
        notes.append(f"{label} price<EMA21<EMA50")
    rsi = snap.get('rsi')
    if rsi is not None:
        if rsi > 55:
            score += 6
        elif rsi < 45:
            score -= 6
        notes.append(f"{label} RSI {rsi}")
    return score / 58.0 * 100.0, notes

def _opposing_break_since(snaps, dir_word, since):
    for label in ('H1', 'H4'):
        snap = snaps.get(label)
        last = ((snap or {}).get('breaks') or {}).get('last')
        if last and last['dir'] == dir_word:
            ts = parse_ts(last['t'])
            if ts is not None and since is not None and ts > since:
                return f"{label} {last['kind']} ({dir_word.lower()})"
    return None

def resolve_htf_bias(symbol, snaps, dxy, persist=True):
    h4, h1 = snaps.get('H4'), snaps.get('H1')
    s4, n4 = _snap_bias_score(h4)
    s1, n1 = _snap_bias_score(h1)
    if h4 and h1:
        agg = (1.5 * s4 + 1.0 * s1) / 2.5
    elif h1:
        agg = s1
    elif h4:
        agg = s4
    else:
        agg = 0.0
    dxy_adj = 0.0
    if symbol in ('XAUUSD', 'EURUSD', 'BTCUSD') and dxy:
        dxy_adj = -6.0 if dxy.get('direction') == 'BULLISH' else (6.0 if dxy.get('direction') == 'BEARISH' else 0.0)
    agg = max(-100.0, min(100.0, agg + dxy_adj))
    raw = 'BUY' if agg >= BIAS_DIRECTIONAL_THRESHOLD else ('SELL' if agg <= -BIAS_DIRECTIONAL_THRESHOLD else None)
    aligned = bool(h4 and h1 and s4 * s1 > 0 and abs(s4) >= 20 and abs(s1) >= 20)

    state = load_state()
    prev = state['bias'].get(symbol)
    now = utc_now()
    notes = []
    held = False
    low_conviction = False
    direction = None
    since = now
    if prev and prev.get('direction') in ('BUY', 'SELL'):
        prev_since = parse_ts(prev.get('since')) or now
        hours = (now - prev_since).total_seconds() / 3600.0
        since = prev_since
        if raw is None:
            direction, held = prev['direction'], True
            notes.append(f"HTF read is mixed ({agg:+.0f}); holding the standing {prev['direction']} bias set {prev_since.strftime('%d %b %H:%M')} UTC")
        elif raw == prev['direction']:
            direction = raw
        else:
            dir_word = 'BULLISH' if raw == 'BUY' else 'BEARISH'
            evidence = _opposing_break_since(snaps, dir_word, prev_since)
            if abs(agg) >= BIAS_FLIP_THRESHOLD and evidence and hours >= BIAS_MIN_HOLD_HOURS:
                direction, since = raw, now
                notes.append(f"BIAS FLIPPED {prev['direction']} -> {raw}: score {agg:+.0f} and {evidence}")
            else:
                direction, held = prev['direction'], True
                why = []
                if abs(agg) < BIAS_FLIP_THRESHOLD:
                    why.append(f"score {agg:+.0f} is short of the ±{BIAS_FLIP_THRESHOLD:.0f} flip threshold")
                if not evidence:
                    why.append('no opposing H1/H4 close-based structure break yet')
                if hours < BIAS_MIN_HOLD_HOURS:
                    why.append(f"bias is only {hours:.1f}h old (minimum {BIAS_MIN_HOLD_HOURS:.0f}h)")
                notes.append(f"Opposing {raw} read rejected as noise ({'; '.join(why)}) - standing {direction} bias retained")
    else:
        if raw:
            direction = raw
        else:
            low_conviction = True
            if abs(s4) > 1e-9:
                direction = 'BUY' if s4 > 0 else 'SELL'
                notes.append('HTF mixed; tie-broken by the H4 macro read (low conviction)')
            elif abs(s1) > 1e-9:
                direction = 'BUY' if s1 > 0 else 'SELL'
                notes.append('HTF mixed; tie-broken by the H1 read (low conviction)')
            else:
                ref = (h4 or h1 or {}).get('range')
                pos = range_pos(ref, (h1 or h4)['close']) if ref else 0.5
                direction = 'SELL' if pos >= 0.5 else 'BUY'
                notes.append('HTF flat; tie-broken by premium/discount location (low conviction)')
    if direction is None:
        direction = 'BUY'
    if persist and direction:
        state['bias'][symbol] = {'direction': direction, 'since': since.isoformat(), 'score': round(agg, 1), 'updated': now.isoformat()}
    return {
        'direction': direction, 'raw_direction': raw, 'score': round(agg, 1),
        'h4_score': round(s4, 1), 'h1_score': round(s1, 1), 'aligned': aligned, 'held': held,
        'low_conviction': low_conviction, 'since': since.isoformat(), 'dxy_adj': dxy_adj,
        'evidence': n4 + n1, 'notes': notes,
        'word': 'BULLISH' if direction == 'BUY' else 'BEARISH',
    }

# =============================================================================
# ── V3 CORE: HTF ENTRY ZONES -> BEST LIMIT PRICE ────────────────────────────
# =============================================================================
# =============================================================================
# ── V4 CORE: MARKET PHASE, TRAP RISK, MTF HARMONISATION, ORDER BUILDERS ─────
# Phase is classified BEFORE entries are chosen. LTFs time and refine; they
# never out-vote HTF direction (that was the V2/V3 flip-flop root cause).
# =============================================================================
def _word_of(direction):
    return 'BULLISH' if direction == 'BUY' else 'BEARISH'

def _max_body_atr(d, atr, lookback=6):
    try:
        t = d.tail(lookback)
        bodies = (pd.to_numeric(t['Close'], errors='coerce') - pd.to_numeric(t['Open'], errors='coerce')).abs()
        return round(float(bodies.max()) / atr, 2) if atr and len(bodies) else 0.0
    except Exception:
        return 0.0

def _recent_sweeps(snaps, want_side=None, reclaimed=None, max_age_h1=48):
    hits = []
    for label, limit in (('H1', max_age_h1), ('H4', 30)):
        snap = snaps.get(label)
        for sw in ((snap or {}).get('sweeps') or []):
            if want_side and sw['side'] != want_side:
                continue
            if reclaimed is not None and bool(sw['reclaimed']) != bool(reclaimed):
                continue
            if sw.get('age_bars') is not None and sw['age_bars'] <= limit:
                hits.append({**sw, 'timeframe': label})
    return hits

def classify_market_phase(direction, snaps, levels, price, atr_h1, regime):
    """Expansion vs continuation-pullback vs reversal-after-sweep vs range vs mixed.
    Deterministic from CLOSED candles; wide thresholds with an equilibrium band so
    small live-price moves cannot flip the phase minute-to-minute."""
    buy = direction == 'BUY'; word = _word_of(direction)
    h4, h1 = snaps.get('H4'), snaps.get('H1')
    ref = (h4 or h1 or {}).get('range')
    pos = range_pos(ref, price) if ref else 0.5
    pd_label = 'discount' if pos <= 0.42 else 'premium' if pos >= 0.58 else 'equilibrium'
    aligned = bool(h4 and h1 and h4.get('trend') == word and h1.get('trend') == word)
    h1_break = ((h1 or {}).get('breaks') or {}).get('last')
    fresh_bos = bool(h1_break and h1_break.get('dir') == word and h1_break.get('kind') == 'BOS'
                     and (h1_break.get('age') or 999) <= 24)
    disp = _max_body_atr(h1['df'], atr_h1) if h1 and h1.get('df') is not None else 0.0
    m15 = snaps.get('M15')
    m15_break = ((m15 or {}).get('breaks') or {}).get('last')
    m15_choch = bool(m15_break and m15_break.get('dir') == word and m15_break.get('kind') == 'CHOCH'
                     and (m15_break.get('age') or 999) <= 80)
    sweep_side = 'sell-side' if buy else 'buy-side'
    sweeps_dir = _recent_sweeps(snaps, want_side=sweep_side, reclaimed=True)
    sweep_recent = bool(sweeps_dir)
    e50 = ((h1 or {}).get('ema') or {}).get('e50')
    extended = bool(e50 is not None and atr_h1 and abs(float(price) - float(e50)) > EXTENSION_CHASE_ATR * atr_h1)
    trending = ((regime or {}).get('regime') == 'TRENDING')
    reasons = []
    reversal_pts = 0
    if sweep_recent:
        reversal_pts += 2; reasons.append(f"reclaimed {sweep_side} liquidity sweep on H1/H4 within lookback")
    if m15_choch:
        reversal_pts += 2; reasons.append('M15 CHOCH/MSS in trade direction after the sweep')
    if (buy and pos <= 0.65) or ((not buy) and pos >= 0.35):
        reversal_pts += 1; reasons.append(f"price in the {pd_label} half of the dealing range (pos {pos:.2f})")
    expansion_pts = 0
    if fresh_bos:
        expansion_pts += 2; reasons.append(f"fresh H1 {h1_break['kind']} ({h1_break.get('age')} bars ago) in trade direction")
    if disp >= 1.2:
        expansion_pts += 2; reasons.append(f"displacement present (max body last 6 H1 candles {disp:.2f} ATR)")
    elif disp >= 0.8:
        expansion_pts += 1; reasons.append(f"moderate displacement ({disp:.2f} ATR)")
    if trending:
        expansion_pts += 1; reasons.append('H1 ADX regime TRENDING')
    if not extended:
        expansion_pts += 1; reasons.append('not extended versus H1 EMA50')
    dol = None
    try:
        targets = collect_targets(direction, float(price), snaps, levels, atr_h1)
        if targets:
            dol = {'price': float(targets[0]['price']), 'kind': targets[0]['kind']}
    except Exception:
        dol = None
    if reversal_pts >= 4 and sweep_recent and not aligned:
        phase, setup_type, hint = 'REVERSAL_AFTER_SWEEP', 'reversal', ('MARKET' if m15_choch else 'LIMIT')
    elif expansion_pts >= 4 and fresh_bos and not extended:
        phase, setup_type, hint = 'EXPANSION_BREAKOUT', 'expansion', 'STOP'
    elif aligned:
        phase, setup_type, hint = 'TREND_CONTINUATION_PULLBACK', 'continuation', 'LIMIT'
        reasons.append('H4+H1 aligned; trade the pullback into HTF zones, do not chase')
    elif h4 and h1 and h4.get('trend') == 'RANGE' and h1.get('trend') == 'RANGE':
        phase, setup_type, hint = 'RANGE', 'range_fade', 'LIMIT'
        reasons.append('H4+H1 ranging; only range-edge fades with structure are considered')
    else:
        phase, setup_type, hint = 'MIXED', 'mixed', 'LIMIT'
        reasons.append('HTF reads conflict; lowest-conviction phase, quality gate decides')
    return {'phase': phase, 'setup_type': setup_type, 'direction': direction, 'order_hint': hint,
            'reasons': reasons, 'dol': dol, 'range_pos': round(pos, 2), 'premium_discount': pd_label,
            'displacement_atr': disp, 'bos_age': (h1_break.get('age') if h1_break else None),
            'aligned': aligned, 'sweep_recent': sweep_recent, 'm15_choch': m15_choch,
            'fresh_bos': fresh_bos, 'extended': extended,
            'expansion_score': expansion_pts, 'reversal_score': reversal_pts}

def assess_trap_risk(direction, snaps, price, atr_h1, phase_info):
    """False-breakout / falling-knife / chasing detector. HIGH blocks STOP and MARKET."""
    buy = direction == 'BUY'; word = _word_of(direction)
    h1 = snaps.get('H1'); flags = []; score = 0
    e50 = ((h1 or {}).get('ema') or {}).get('e50')
    if e50 is not None and atr_h1 and abs(float(price) - float(e50)) > EXTENSION_CHASE_ATR * atr_h1:
        score += 25; flags.append('extended/chasing: price is more than 2.5 H1-ATR from EMA50')
    adverse_side = 'sell-side' if buy else 'buy-side'
    adverse = _recent_sweeps(snaps, want_side=adverse_side, reclaimed=False, max_age_h1=24)
    if adverse:
        score += 30; flags.append(f"unreclaimed {adverse_side} sweep is recent (possible falling knife / trap)")
    h1_break = ((h1 or {}).get('breaks') or {}).get('last')
    if h1_break and h1_break.get('dir') == word and (h1_break.get('age') or 999) <= 8 and h1 and h1.get('df') is not None:
        try:
            closes = pd.to_numeric(h1['df']['Close'], errors='coerce').tail(3)
            net2 = float(closes.iloc[-1] - closes.iloc[-3]) if len(closes) >= 3 else 0.0
            against = (net2 < -0.8 * atr_h1) if buy else (net2 > 0.8 * atr_h1)
            if against:
                score += 25; flags.append('fresh breakout immediately failing (last 2 H1 closes against direction)')
        except Exception:
            pass
        if (phase_info or {}).get('displacement_atr', 0) < 0.8:
            score += 15; flags.append('structure break without displacement (wicky/false-break risk)')
    if (phase_info or {}).get('setup_type') == 'continuation':
        pos = (phase_info or {}).get('range_pos', 0.5)
        if 0.45 <= pos <= 0.55:
            score += 20; flags.append('continuation idea priced at dealing-range equilibrium (mid-range)')
    m15 = snaps.get('M15')
    if m15:
        cp = candle_pattern_signal(direction, m15.get('candles'), max_pts=2.0)
        if cp['score'] <= 0.0:
            score += 10; flags.append(f"M15 last candle contradicts direction ({(m15.get('candles') or [{}])[-1].get('pattern', 'n/a')})")
    score = max(0, min(100, score))
    level = 'HIGH' if score >= TRAP_HIGH_SCORE else 'MEDIUM' if score >= TRAP_MEDIUM_SCORE else 'LOW'
    return {'trap_risk': level, 'trap_score': score, 'trap_flags': flags}

def harmonize_mtf(direction, snaps, price, atr_h1):
    """Role-based MTF synthesis: H4 regime, H1 setup, M30 pullback maturity, M15 trigger,
    M10/M5 timing. LTF opposing during an HTF pullback is EXPECTED, not a conflict."""
    buy = direction == 'BUY'; word = _word_of(direction)
    h4, h1, m30, m15 = snaps.get('H4'), snaps.get('H1'), snaps.get('M30'), snaps.get('M15')
    ref = (h4 or h1 or {}).get('range'); pos = range_pos(ref, price) if ref else 0.5
    roles = {
        'H4_regime': f"{(h4 or {}).get('trend', 'n/a')} ({(h4 or {}).get('pattern', 'n/a')})",
        'H1_setup': f"{(h1 or {}).get('trend', 'n/a')} ({(h1 or {}).get('pattern', 'n/a')}) at range pos {pos:.2f}",
        'M30_pullback': f"{(m30 or {}).get('trend', 'n/a')}, EMA {(m30 or {}).get('ema', {}).get('state', 'n/a')}",
        'M15_trigger': 'n/a', 'M10_timing': 'n/a',
    }
    conflicts = []; score = 0.0
    if h4 and h4.get('trend') == word:
        score += 30
    elif h4 and h4.get('trend') == 'RANGE':
        score += 10; conflicts.append('H4 ranging: regime is neutral, H1 must carry the setup')
    elif h4:
        conflicts.append('H4 opposing: HTF veto caps harmonisation')
    if h1 and h1.get('trend') == word:
        score += 25
    elif h1 and h1.get('trend') == 'RANGE':
        score += 8
    elif h1:
        conflicts.append('H1 opposing: setup timeframe disagrees with bias direction')
    if h4 and h1 and h4.get('trend') == word and h1.get('trend') == word:
        score += 10
    ltf_part = 0.0
    in_zone_now = (buy and pos <= 0.62) or ((not buy) and pos >= 0.38)
    if m30:
        if m30.get('trend') == word:
            ltf_part += 8
        elif in_zone_now:
            ltf_part += 6; roles['M30_pullback'] += ' — opposing LTF trend inside HTF zone is the expected pullback, not a conflict'
        else:
            ltf_part -= 8; conflicts.append('M30 opposing while price is NOT in an HTF favourable zone')
    m15_break = ((m15 or {}).get('breaks') or {}).get('last')
    if m15_break:
        roles['M15_trigger'] = f"{m15_break['kind']} {m15_break['dir']} ({m15_break.get('age')} bars ago)"
        if m15_break.get('dir') == word:
            ltf_part += 10
    if m15:
        cp = candle_pattern_signal(direction, m15.get('candles'), max_pts=2.0)
        if cp['score'] >= 2.0:
            ltf_part += 5
        elif cp['score'] <= 0.0:
            ltf_part -= 5
    m10_snap = snaps.get('M10')
    micro = (m10_snap or {}).get('micro') or (snaps.get('_micro_m10') or {})
    mom = micro.get('momentum')
    candles10 = (m10_snap or {}).get('candles') or snaps.get('_candles_m10') or []
    pat10 = candles10[-1]['pattern'] if candles10 else 'n/a'
    roles['M10_timing'] = f"momentum {mom}, last closed candle {pat10}, price vs VWAP {micro.get('price_vs_vwap', 'n/a')}"
    if mom == ('BULLISH' if buy else 'BEARISH'):
        ltf_part += 3
    elif mom in ('BULLISH', 'BEARISH'):
        ltf_part -= 3
    ltf_part = max(-15.0, min(15.0, ltf_part))
    score += ltf_part
    score = max(0.0, min(100.0, score))
    if h4 and h4.get('trend') not in (word, 'RANGE'):
        score = min(score, 45.0)
    narrative = (f"H4 {roles['H4_regime']} sets the regime; H1 is {roles['H1_setup']}; "
                 f"M30 shows {roles['M30_pullback']}; M15 trigger: {roles['M15_trigger']}; "
                 f"M10 timing: {roles['M10_timing']}.")
    return {'score': round(score, 1), 'narrative': narrative, 'conflicts': conflicts, 'roles': roles}

def build_expansion_plan(direction, price, snaps, levels, atr_h1, cfg, phase_info):
    """STOP-order expansion candidate: entry triggers on a re-break of the last M15/M30 swing
    in the bias direction. Only valid while the trigger is still ahead of price."""
    buy = direction == 'BUY'
    trigger_snap = trigger_label = trigger_price = origin_price = None
    for label in ('M15', 'M30', 'H1'):
        snap = snaps.get(label)
        if not snap:
            continue
        want_t = 'H' if buy else 'L'; orig_t = 'L' if buy else 'H'
        trig = [p for p in snap['pivots'] if p['type'] == want_t]
        orig = [p for p in snap['pivots'] if p['type'] == orig_t]
        if trig:
            trigger_snap, trigger_label = snap, label
            trigger_price = float(trig[-1]['price'])
            origin_price = float(orig[-1]['price']) if orig else None
            break
    if trigger_snap is None or trigger_price is None:
        return None, 'no M15/M30 trigger swing for an expansion stop order'
    buffer = max(EXPANSION_STOP_BUFFER_ATR * atr_h1, float(cfg['tick_size']) * 3.0)
    entry_raw = trigger_price + buffer if buy else trigger_price - buffer
    entry = round_price(entry_raw, cfg)
    if entry is None:
        return None, 'expansion trigger price could not be rounded'
    if (buy and entry <= price) or ((not buy) and entry >= price):
        return None, 'expansion trigger already passed (a STOP entry must sit ahead of live price; do not chase)'
    if abs(entry - price) > EXPANSION_STOP_MAX_GAP_ATR * atr_h1:
        return None, 'expansion trigger is too far ahead of live price for a stop order'
    want_fvg = 'BULLISH_FVG' if buy else 'BEARISH_FVG'
    fvg = next((f for f in trigger_snap['fvgs'] if f['type'] == want_fvg), None)
    if buy:
        zone_bottom = float(fvg['bottom']) if fvg else (origin_price if origin_price is not None else trigger_price - atr_h1)
        zone = {'kind': f'{trigger_label} expansion origin (STOP)', 'tf': trigger_label,
                'top': float(trigger_price), 'bottom': float(min(zone_bottom, trigger_price)), 'mid': (float(trigger_price) + float(min(zone_bottom, trigger_price))) / 2.0,
                'weight': 2.0, 'touches': 0}
    else:
        zone_top = float(fvg['top']) if fvg else (origin_price if origin_price is not None else trigger_price + atr_h1)
        zone = {'kind': f'{trigger_label} expansion origin (STOP)', 'tf': trigger_label,
                'top': float(max(zone_top, trigger_price)), 'bottom': float(trigger_price), 'mid': (float(trigger_price) + float(max(zone_top, trigger_price))) / 2.0,
                'weight': 2.0, 'touches': 0}
    plan, reason = build_plan_for_entry(direction, entry, zone, snaps, levels, atr_h1, cfg,
                                        ltf_names=[f'{trigger_label} swing re-break trigger'], order_type='STOP')
    if plan is not None:
        plan['trigger_level'] = trigger_price
        plan['trigger_tf'] = trigger_label
    return plan, reason

def build_reversal_market_plan(direction, price, snaps, levels, atr_h1, cfg, phase_info):
    """MARKET-order reversal candidate: only after a reclaimed HTF sweep AND an M15/M30
    structure shift (MSS/CHOCH) with a supporting last closed candle."""
    buy = direction == 'BUY'; word = _word_of(direction)
    sweep_side = 'sell-side' if buy else 'buy-side'
    sweeps = _recent_sweeps(snaps, want_side=sweep_side, reclaimed=True, max_age_h1=60)
    if not sweeps:
        return None, 'no reclaimed sweep in the reversal direction'
    extreme = min(float(s['level']) for s in sweeps) if buy else max(float(s['level']) for s in sweeps)
    trig_snap = trig_label = None
    for label in ('M15', 'M30'):
        snap = snaps.get(label)
        brk = ((snap or {}).get('breaks') or {}).get('last')
        if brk and brk.get('dir') == word and brk.get('kind') == 'CHOCH' and (brk.get('age') or 999) <= 80:
            trig_snap, trig_label = snap, label
            break
    if trig_snap is None:
        return None, 'no M15/M30 CHOCH/MSS confirmation after the sweep (reversal not yet triggered)'
    cp = candle_pattern_signal(direction, trig_snap.get('candles'), max_pts=2.0)
    if cp['score'] <= 0.0:
        return None, f"last {trig_label} closed candle contradicts the reversal ({cp.get('detail')})"
    if atr_h1 and abs(float(price) - float(trig_snap['close'])) > 1.5 * atr_h1:
        return None, 'live price is too far from the trigger candle close to take market (chase risk)'
    if buy:
        zone = {'kind': 'Reversal sweep extreme + MSS retest (MARKET)', 'tf': trig_label,
                'top': float(max(price, extreme + 0.25 * atr_h1)), 'bottom': float(extreme),
                'mid': (float(max(price, extreme + 0.25 * atr_h1)) + float(extreme)) / 2.0, 'weight': 2.0, 'touches': 0}
    else:
        zone = {'kind': 'Reversal sweep extreme + MSS retest (MARKET)', 'tf': trig_label,
                'top': float(extreme), 'bottom': float(min(price, extreme - 0.25 * atr_h1)),
                'mid': (float(extreme) + float(min(price, extreme - 0.25 * atr_h1))) / 2.0, 'weight': 2.0, 'touches': 0}
    plan, reason = build_plan_for_entry(direction, float(price), zone, snaps, levels, atr_h1, cfg,
                                        ltf_names=[f'{trig_label} CHOCH/MSS', 'sweep reclaim'], order_type='MARKET')
    if plan is not None:
        plan['sweep_extreme'] = extreme
        plan['trigger_tf'] = trig_label
    return plan, reason

def _zone(kind, tf, top, bottom, weight, touches=0):
    top, bottom = float(max(top, bottom)), float(min(top, bottom))
    return {'kind': kind, 'tf': tf, 'top': top, 'bottom': bottom, 'mid': (top + bottom) / 2.0,
            'weight': float(weight), 'touches': int(touches)}

def collect_entry_zones(direction, snaps, levels, atr_h1, cfg):
    """Every HTF point of interest on the correct side of price that a limit order could rest in."""
    buy = direction == 'BUY'
    want_ob = 'BULLISH_OB' if buy else 'BEARISH_OB'
    want_fvg = 'BULLISH_FVG' if buy else 'BEARISH_FVG'
    word = 'demand' if buy else 'supply'
    zones = []
    for label, tfw in (('H4', 3.0), ('H1', 2.0)):
        snap = snaps.get(label)
        if not snap:
            continue
        for ob in snap['order_blocks']:
            if ob['type'] == want_ob:
                w = tfw * (1.25 if ob['strength'] == 'STRONG' else 1.0)
                zones.append(_zone(f"{label} {word} OB", label, ob['top'], ob['bottom'], w, ob['touches']))
        for fvg in snap['fvgs']:
            if fvg['type'] == want_fvg:
                zones.append(_zone(f"{label} FVG", label, fvg['top'], fvg['bottom'], tfw * 0.75, fvg['touches']))
        volume_frame = (snaps.get('_volume_frames') or {}).get(label) or {}
        profile = (((volume_frame.get('micro') or {}).get('volume_analysis') or {}).get('profile') or {})
        poc = profile.get('poc')
        if poc is not None:
            poc_half_width = max(0.05 * atr_h1, float(profile.get('bin_width') or 0.0) / 2.0)
            zones.append(_zone(f"{label} estimated volume POC retest", label, float(poc) + poc_half_width,
                               float(poc) - poc_half_width, tfw * 0.55, 0))
        lo, hi = snap['range']['ote_buy'] if buy else snap['range']['ote_sell']
        zones.append(_zone(f"{label} OTE 62-79%", label, hi, lo, tfw * 0.7, 0))
        # V4: breaker blocks, inversion FVGs, BPRs and impulse-leg OTE
        want_breaker = 'BULLISH_BREAKER' if buy else 'BEARISH_BREAKER'
        for br in snap.get('breakers') or []:
            if br['type'] == want_breaker:
                zones.append(_zone(f"{label} breaker block", label, br['top'], br['bottom'], tfw * 0.8, br.get('touches', 0)))
        want_ifvg = 'BULLISH_IFVG' if buy else 'BEARISH_IFVG'
        for iv in snap.get('ifvgs') or []:
            if iv['type'] == want_ifvg:
                zones.append(_zone(f"{label} inversion FVG", label, iv['top'], iv['bottom'], tfw * 0.85, iv.get('touches', 0)))
        for bp in snap.get('bprs') or []:
            zones.append(_zone(f"{label} balanced price range", label, bp['top'], bp['bottom'], tfw * 0.5, bp.get('touches', 0)))
        iote = snap.get('impulse_ote')
        if iote and iote['type'] == ('IMPULSE_OTE_BUY' if buy else 'IMPULSE_OTE_SELL'):
            zones.append(_zone(f"{label} impulse-leg OTE 62-79%", label, iote['top'], iote['bottom'], tfw * 0.75, 0))
        want_type = 'L' if buy else 'H'
        live = [p for p in snap['pivots'] if p['type'] == want_type and not p.get('swept')][-3:]
        for p in live:
            zones.append(_zone(f"{label} swing {'low' if buy else 'high'}", label, p['price'] + 0.15 * atr_h1, p['price'] - 0.15 * atr_h1, tfw * 0.5, 0))
    for key, w in (('PDL' if buy else 'PDH', 1.0), ('PWL' if buy else 'PWH', 1.3)):
        if key in levels:
            zones.append(_zone(f"{key} liquidity", 'H1', levels[key] + 0.10 * atr_h1, levels[key] - 0.25 * atr_h1, w, 0))
    return zones

def _entry_point_in_zone(direction, zone, price, min_gap):
    """Mean-threshold (50%) of the zone, pulled inside the zone/gap rules when price is close."""
    entry = zone['mid']
    if direction == 'BUY':
        if entry > price - min_gap:
            entry = min(zone['top'], price - min_gap)
            if entry < zone['bottom']:
                return None
    else:
        if entry < price + min_gap:
            entry = max(zone['bottom'], price + min_gap)
            if entry > zone['top']:
                return None
    return float(entry)

def rank_entry_zones(direction, price, zones, snaps, atr_h1, cfg):
    min_gap, max_gap = htf_entry_gap_bounds(price, atr_h1, cfg)
    buy = direction == 'BUY'
    ref = (snaps.get('H4') or snaps.get('H1'))['range']
    ranked = []
    for z in zones:
        entry = _entry_point_in_zone(direction, z, price, min_gap)
        if entry is None:
            continue
        dist = (price - entry) if buy else (entry - price)
        if dist < min_gap * 0.999 or dist > max_gap:
            continue
        overlaps = [o for o in zones if o is not z and _overlap_or_near(z, o, 0.25 * atr_h1)]
        conf_w = sum(o['weight'] for o in overlaps) * 0.5
        fresh = 1.0 if z['touches'] == 0 else (0.8 if z['touches'] == 1 else 0.55)
        pos = range_pos(ref, entry)
        location_bonus = 0.0
        if (buy and pos <= 0.5) or ((not buy) and pos >= 0.5):
            location_bonus += 1.5
        lo, hi = ref['ote_buy'] if buy else ref['ote_sell']
        if lo - 0.1 * atr_h1 <= entry <= hi + 0.1 * atr_h1:
            location_bonus += 1.0
        dist_atr = dist / atr_h1 if atr_h1 else 0.0
        # V4 STABILITY: bucket the distance (0.5-ATR steps) so a live-price wiggle of a few
        # minutes cannot reshuffle zones that are effectively equidistant. Zone quality and
        # HTF weight dominate; distance only breaks ties within a bucket.
        dist_bucket = int(dist_atr / 0.5)
        penalty = 0.35 * dist_bucket
        total = (z['weight'] + conf_w) * fresh + location_bonus - penalty
        ranked.append({**z, 'entry': float(entry), 'dist': float(dist), 'dist_atr': round(dist_atr, 2),
                       'confluence': sorted({o['kind'] for o in overlaps}), 'zone_score': round(total, 2),
                       'range_pos': round(pos, 2)})
    ranked.sort(key=lambda r: r['zone_score'], reverse=True)
    dedup = []
    for r in ranked:
        if any(abs(r['entry'] - k['entry']) < 0.2 * atr_h1 for k in dedup):
            continue
        dedup.append(r)
    return dedup

def _overlap_or_near(a, b, tol):
    return (a['bottom'] - tol) <= b['top'] and (b['bottom'] - tol) <= a['top']

def refine_entry_with_ltf(direction, zone, ltf_snaps, atr_h1, price, min_gap):
    """Inside the chosen HTF zone, snap the limit to a genuine M30/M15 level (OB/FVG/swing) if one
    exists — the 'compare HTF entry with LTF' step. LTF can only refine WITHIN the zone; it can't
    move the order outside it."""
    lo, hi = zone['bottom'], zone['top']
    tol = 0.1 * atr_h1
    buy = direction == 'BUY'
    want_ob = 'BULLISH_OB' if buy else 'BEARISH_OB'
    want_fvg = 'BULLISH_FVG' if buy else 'BEARISH_FVG'
    want_piv = 'L' if buy else 'H'
    cands = []
    for label, snap in ltf_snaps:
        if not snap:
            continue
        for ob in snap['order_blocks']:
            if ob['type'] == want_ob and ob['bottom'] <= hi + tol and ob['top'] >= lo - tol:
                cands.append((min(max(ob['mid'], lo), hi), f"{label} OB"))
        for fvg in snap['fvgs']:
            if fvg['type'] == want_fvg and fvg['bottom'] <= hi + tol and fvg['top'] >= lo - tol:
                cands.append((min(max(fvg['mid'], lo), hi), f"{label} FVG"))
        for p in snap['pivots']:
            if p['type'] == want_piv and not p.get('swept') and lo - tol <= p['price'] <= hi + tol:
                cands.append((min(max(p['price'], lo), hi), f"{label} swing"))
    if not cands:
        return None, []
    ref_price, _ = min(cands, key=lambda c: abs(c[0] - zone['mid']))
    dist = (price - ref_price) if buy else (ref_price - price)
    if dist < min_gap:
        return None, []
    near = sorted({name for p, name in cands if abs(p - ref_price) <= 0.15 * atr_h1})
    return float(ref_price), near

def collect_targets(direction, entry, snaps, levels, atr_h1):
    """Opposing HTF liquidity/zones ahead of entry, nearest first."""
    buy = direction == 'BUY'
    out = []
    for label in ('H1', 'H4'):
        snap = snaps.get(label)
        if not snap:
            continue
        for ob in snap['order_blocks']:
            if buy and ob['type'] == 'BEARISH_OB' and ob['bottom'] > entry:
                out.append({'price': ob['bottom'], 'kind': f"{label} supply OB"})
            if (not buy) and ob['type'] == 'BULLISH_OB' and ob['top'] < entry:
                out.append({'price': ob['top'], 'kind': f"{label} demand OB"})
        for fvg in snap['fvgs']:
            if buy and fvg['type'] == 'BEARISH_FVG' and fvg['bottom'] > entry:
                out.append({'price': fvg['bottom'], 'kind': f"{label} bearish FVG"})
            if (not buy) and fvg['type'] == 'BULLISH_FVG' and fvg['top'] < entry:
                out.append({'price': fvg['top'], 'kind': f"{label} bullish FVG"})
        for p in snap['pivots']:
            if p.get('swept'):
                continue
            if buy and p['type'] == 'H' and p['price'] > entry:
                out.append({'price': p['price'], 'kind': f"{label} swing high"})
            if (not buy) and p['type'] == 'L' and p['price'] < entry:
                out.append({'price': p['price'], 'kind': f"{label} swing low"})
        pool = snap['liquidity']['eqh' if buy else 'eql']
        for item in pool:
            if (buy and item['level'] > entry) or ((not buy) and item['level'] < entry):
                out.append({'price': item['level'], 'kind': f"{label} equal {'highs' if buy else 'lows'}"})
        rng = snap['range']
        edge = rng['high'] if buy else rng['low']
        if (buy and edge > entry) or ((not buy) and edge < entry):
            out.append({'price': edge, 'kind': f"{label} range {'high' if buy else 'low'}"})
    for key in (('PDH', 'PWH') if buy else ('PDL', 'PWL')):
        if key in levels and ((buy and levels[key] > entry) or ((not buy) and levels[key] < entry)):
            out.append({'price': levels[key], 'kind': key})
    out.sort(key=lambda t: abs(t['price'] - entry))
    merged = []
    for t in out:
        if merged and abs(t['price'] - merged[-1]['price']) < 0.2 * atr_h1:
            if t['kind'] not in merged[-1]['kind']:
                merged[-1]['kind'] += f" + {t['kind']}"
            continue
        merged.append(dict(t))
    return merged

def build_plan_for_entry(direction, entry, zone, snaps, levels, atr_h1, cfg, ltf_names=None, order_type='LIMIT'):
    """SL beyond the zone's distal edge (and any live H1/H4 swing just beyond it) + ATR buffer;
    TP1 = first opposing HTF level that pays >= min_rr; TP2 = the next one."""
    buy = direction == 'BUY'
    tick = float(cfg['tick_size'])
    buffer = max(atr_h1 * float(cfg['stop_buffer_atr']), tick * 3.0)
    tp_buffer = max(atr_h1 * float(cfg['tp_buffer_atr']), tick * 2.0)
    min_risk = max(entry * float(cfg['min_dist_pct']), atr_h1 * float(cfg['min_stop_atr']))
    max_risk = min(entry * float(cfg['max_risk_pct']), atr_h1 * float(cfg['max_stop_atr']))
    if max_risk < min_risk:
        max_risk = min_risk * 1.5
    anchor = min(zone['bottom'], entry) if buy else max(zone['top'], entry)
    anchor_note = f"{zone['kind']} distal edge"
    want_type = 'L' if buy else 'H'
    near = []
    for label in ('H1', 'H4'):
        snap = snaps.get(label)
        for p in ((snap or {}).get('pivots') or []):
            if p['type'] == want_type and not p.get('swept'):
                if buy and anchor - 0.6 * atr_h1 <= p['price'] < anchor:
                    near.append(p['price'])
                if (not buy) and anchor < p['price'] <= anchor + 0.6 * atr_h1:
                    near.append(p['price'])
    if near:
        anchor = min(near) if buy else max(near)
        anchor_note = f"live H1/H4 swing {'low' if buy else 'high'} just beyond the zone"
    sl = anchor - buffer if buy else anchor + buffer
    risk = (entry - sl) if buy else (sl - entry)
    if risk < min_risk:
        sl = entry - min_risk if buy else entry + min_risk
        risk = min_risk
        anchor_note += ' (widened to the minimum HTF-ATR stop)'
    if risk > max_risk:
        return None, f"stop needs {risk:.5g} risk, above the {max_risk:.5g} cap"
    targets = collect_targets(direction, entry, snaps, levels, atr_h1)
    min_rr, max_rr = float(cfg['min_rr']), float(cfg['max_rr'])
    tp1 = tp1_kind = tp2 = tp2_kind = None
    idx_used = None
    for n, t in enumerate(targets):
        price = t['price'] - tp_buffer if buy else t['price'] + tp_buffer
        reward = (price - entry) if buy else (entry - price)
        if reward / risk >= min_rr:
            tp1, tp1_kind, idx_used = price, t['kind'], n
            break
    tp_structural = True
    if tp1 is None:
        reward = risk * min_rr * 1.15
        tp1 = entry + reward if buy else entry - reward
        tp1_kind, tp_structural = 'RR projection (no HTF level pays the minimum R:R)', False
    else:
        rr1 = abs(tp1 - entry) / risk
        if rr1 > max_rr:
            tp1 = entry + risk * max_rr if buy else entry - risk * max_rr
            tp1_kind += ' (capped at max R:R)'
    tp2_structural = False
    if idx_used is not None:
        for t in targets[idx_used + 1:]:
            price = t['price'] - tp_buffer if buy else t['price'] + tp_buffer
            if (buy and price > tp1 + 0.2 * atr_h1) or ((not buy) and price < tp1 - 0.2 * atr_h1):
                tp2, tp2_kind, tp2_structural = price, t['kind'], True
                break
    if tp2 is None:
        extra = risk * max(abs(tp1 - entry) / risk + 1.0, 3.0)
        extra = min(extra, risk * (max_rr + 1.0))
        tp2 = entry + extra if buy else entry - extra
        tp2_kind = 'R-multiple projection'
    rr = abs(tp1 - entry) / risk
    plan = {
        'direction': direction,
        'entry': round_price(entry, cfg), 'stop_loss': round_price(sl, cfg),
        'take_profit': [round_price(tp1, cfg), round_price(tp2, cfg)],
        'rr_ratio': round(rr, 2), 'risk': float(risk),
        'sl_anchor': anchor_note, 'tp1_kind': tp1_kind, 'tp2_kind': tp2_kind,
        'tp1_structural': tp_structural, 'tp2_structural': tp2_structural,
        'ltf_refs': ltf_names or [],
        'order_type': order_type or 'LIMIT',
    }
    return plan, 'ok'

def score_plan(direction, plan, zone, bias, snaps, dxy_rel, regime, ltf_snaps, price, atr_h1):
    """100-point transparent score. Every component is reported so a low score is explainable."""
    buy = direction == 'BUY'
    b = {}
    dir_norm = bias['score'] if buy else -bias['score']
    align = 25.0 * max(0.0, min(1.0, dir_norm / 60.0))
    if not bias['aligned']:
        align *= 0.7
    if bias['held']:
        align *= 0.6
    if bias['low_conviction']:
        align *= 0.4
    b['HTF alignment (H4+H1)'] = round(align, 1)
    b['Zone quality & confluence'] = round(min(20.0, zone.get('zone_score', 0) * 3.2), 1)
    ref = (snaps.get('H4') or snaps.get('H1'))['range']
    pos = range_pos(ref, plan['entry'])
    depth = pos if buy else 1.0 - pos
    b['Premium/discount location'] = 12.0 if depth <= 0.35 else 9.0 if depth <= 0.5 else 5.0 if depth <= 0.62 else 2.0
    volume_zone = dict(zone)
    volume_zone['entry'] = plan['entry']
    volume_frames = snaps.get('_volume_frames') or {'H1': snaps.get('H1')}
    volume_score, volume_detail, volume_metrics = score_multi_timeframe_volume_zone(volume_frames, volume_zone, direction, atr_h1)
    b['Multi-timeframe zone volume & flow'] = round(volume_score, 1)
    volume_evidence = {'score': round(volume_score, 1), 'detail': volume_detail, **volume_metrics}
    ltf = 0.0
    candle_notes = []
    if plan.get('ltf_refs'):
        ltf += 4.0
    m15 = next((s for lbl, s in ltf_snaps if lbl == 'M15' and s), None)
    if m15:
        e21 = m15['ema'].get('e21')
        if e21 is not None:
            pulling = (m15['close'] < e21) if buy else (m15['close'] > e21)
            if pulling and abs(price - plan['entry']) <= 2.0 * atr_h1:
                ltf += 2.0
        rv = (m15.get('micro') or {}).get('rvol', 1.0)
        if rv <= 2.5:
            ltf += 1.0
        m15_cp = candle_pattern_signal(direction, m15.get('candles'), max_pts=2.0)
        ltf += m15_cp['score']
        if m15_cp['detail']:
            candle_notes.append(f"M15 {m15_cp['detail']}")
    m10_candles = snaps.get('_candles_m10')
    if m10_candles:
        m10_cp = candle_pattern_signal(direction, m10_candles, max_pts=1.0)
        ltf += m10_cp['score']
        if m10_cp['detail']:
            candle_notes.append(f"M10 {m10_cp['detail']}")
    b['LTF confirmation'] = round(min(10.0, ltf), 1)
    b['Risk:reward'] = round(min(10.0, 4.0 + max(0.0, plan['rr_ratio'] - 1.5) * 4.0), 1)
    macro = {'CONFIRMING': 5.0, 'NEUTRAL': 3.0, 'CONTRADICTING': 0.0}.get(dxy_rel, 3.0)
    reg = (regime or {}).get('regime')
    want_mom = 'BULLISH' if buy else 'BEARISH'
    if reg == 'TRENDING':
        macro += 5.0 if (regime or {}).get('trend_direction') == want_mom else 1.0
    elif reg == 'TRANSITIONAL':
        macro += 3.0
    else:
        macro += 2.0
    b['Macro (DXY) & regime'] = round(macro, 1)
    b['Structural targets'] = (3.0 if plan.get('tp1_structural') else 0.0) + (2.0 if plan.get('tp2_structural') else 0.0)
    # ── V4 phase / trap / harmonisation adjustment (attached by select_best_plan_v4) ──
    _pc = plan.get('phase_context') or {}
    _phase, _setup, _otype = _pc.get('phase'), _pc.get('setup_type'), plan.get('order_type', 'LIMIT')
    _fit = 0.0
    if _setup == 'continuation' and _otype == 'LIMIT':
        _fit = 8.0
    elif _setup == 'expansion' and _otype == 'STOP':
        _fit = 8.0
    elif _setup == 'reversal' and _otype == 'MARKET':
        _fit = 7.0
    elif _setup == 'reversal' and _otype == 'LIMIT':
        _fit = 5.0
    elif _setup == 'range_fade' and _otype == 'LIMIT':
        _fit = 5.0
    elif _phase == 'MIXED':
        _fit = 2.0
    else:
        _fit = -6.0
    _trap_pen = {'LOW': 0.0, 'MEDIUM': -5.0, 'HIGH': -12.0}.get(str(_pc.get('trap_risk', 'LOW')).upper(), 0.0)
    _harm_adj = max(-4.0, min(4.0, round((float(_pc.get('mtf_score', 60.0)) - 60.0) / 10.0)))
    b['V4 phase/order fit'] = _fit
    b['V4 trap-risk adjustment'] = _trap_pen
    b['V4 MTF harmonisation adjustment'] = _harm_adj
    total = int(round(sum(b.values())))
    return max(0, min(100, total)), b, candle_notes, volume_evidence

def grade_for(score):
    return 'A' if score >= 85 else 'B' if score >= 75 else 'C' if score >= 65 else 'D'

def confidence_for(score):
    return 'HIGH' if score >= 82 else 'MEDIUM' if score >= 72 else 'LOW'

def signal_quality_warnings(plan, bias, minimum_score=MINIMUM_CONFLUENCE_SCORE):
    """Report quality concerns without suppressing a calculable trade plan."""
    warnings = []
    if bias.get('low_conviction') or not bias.get('aligned'):
        warnings.append('H4 and H1 are not fully aligned; directional bias is lower conviction')
    if plan.get('source') != 'HTF_STRUCTURE':
        warnings.append('Plan is not anchored to a ranked higher-timeframe zone')
    if not plan.get('tp1_structural'):
        warnings.append('TP1 is an R-multiple projection rather than a structural target')
    python_score = int(plan.get('python_score', plan.get('score', 0)) or 0)
    if python_score < int(minimum_score):
        warnings.append(f"Python score {python_score} is below the high-confidence reference of {minimum_score}")
    if int(plan.get('score') or 0) < int(minimum_score):
        warnings.append(f"Final score {plan.get('score', 0)} is below the high-confidence reference of {minimum_score}")
    volume = plan.get('volume_confirmation') or {}
    aligned = int(volume.get('aligned_timeframes') or 0)
    opposing = int(volume.get('opposing_timeframes') or 0)
    if int(volume.get('unique_source_intervals') or 0) < MINIMUM_ALIGNED_VOLUME_INTERVALS:
        warnings.append('Volume history is limited across distinct bar intervals')
    if opposing > 0 and opposing >= aligned:
        warnings.append(f"Volume pressure conflicts with the setup ({aligned} aligned, {opposing} opposing intervals)")
    elif aligned < MINIMUM_ALIGNED_VOLUME_INTERVALS:
        warnings.append(f"Volume pressure is not independently confirmed across {MINIMUM_ALIGNED_VOLUME_INTERVALS} intervals")
    trap_risk = str(plan.get('trap_risk') or '').upper()
    if trap_risk == 'HIGH':
        warnings.append('HIGH trap risk: possible false breakout / falling knife — STOP and MARKET execution blocked')
    elif trap_risk == 'MEDIUM':
        warnings.append('MEDIUM trap risk: treat breakouts/sweeps with extra confirmation')
    if plan.get('order_type') in ('STOP', 'MARKET'):
        warnings.append(f"Non-limit execution ({plan.get('order_type')}): requires the phase trigger to still be valid — do not chase if it has passed")
    return warnings

def select_best_plan(direction, price, snaps, levels, atr_h1, cfg, bias, dxy_rel, regime, max_eval=None):
    """Rank HTF zones, refine each with LTF, build SL/TP, score, and return the best VALID plan
    plus a full audit trail of every candidate (so you can see why one zone beat the others)."""
    zones = collect_entry_zones(direction, snaps, levels, atr_h1, cfg)
    ranked = rank_entry_zones(direction, price, zones, snaps, atr_h1, cfg)
    min_gap, _ = htf_entry_gap_bounds(price, atr_h1, cfg)
    ltf_snaps = [('M30', snaps.get('M30')), ('M15', snaps.get('M15'))]
    audit, valid = [], []
    candidates_to_evaluate = ranked if max_eval is None else ranked[:max_eval]
    for z in candidates_to_evaluate:
        entry, names = z['entry'], []
        refined, ref_names = refine_entry_with_ltf(direction, z, ltf_snaps, atr_h1, price, min_gap)
        if refined is not None:
            entry, names = refined, ref_names
        plan, reason = build_plan_for_entry(direction, entry, z, snaps, levels, atr_h1, cfg, ltf_names=names)
        row = {'kind': z['kind'], 'tf': z['tf'], 'bottom': z['bottom'], 'top': z['top'], 'entry': round_price(entry, cfg),
               'zone_score': z['zone_score'], 'dist_atr': z['dist_atr'], 'touches': z['touches'], 'confluence': z['confluence'],
               'valid': plan is not None, 'reason': reason}
        volume_zone = dict(z)
        volume_zone['entry'] = entry
        _, _, row['volume_confirmation'] = score_multi_timeframe_volume_zone(
            snaps.get('_volume_frames') or {'H1': snaps.get('H1')}, volume_zone, direction, atr_h1)
        row['volume_score'] = row['volume_confirmation'].get('score', 4.0)
        if plan is not None:
            score, breakdown, candle_notes, volume_evidence = score_plan(direction, plan, z, bias, snaps, dxy_rel, regime, ltf_snaps, price, atr_h1)
            plan['zone'] = {'kind': z['kind'], 'tf': z['tf'], 'top': z['top'], 'bottom': z['bottom'],
                            'touches': z['touches'], 'confluence': z['confluence'], 'zone_score': z['zone_score'],
                            'dist_atr': z['dist_atr']}
            plan['score'], plan['score_breakdown'], plan['candle_notes'] = score, breakdown, candle_notes
            plan['volume_confirmation'] = volume_evidence
            row['score'] = score
            valid.append(plan)
        audit.append(row)
    if valid:
        best = max(
            valid,
            key=lambda p: (
                p['score'],
                (p.get('volume_confirmation') or {}).get('score', 4.0),
                p['zone']['zone_score'],
                -float(p['zone'].get('dist_atr', 0.0)),
                p['zone']['tf'],
                p['zone']['kind'],
                -float(p['entry']),
            ),
        )
        best['source'] = 'HTF_STRUCTURE'
        return best, audit
    return None, audit

# =============================================================================
# ── V4 CORE: BEST-PLAN SELECTOR (pullback LIMIT vs expansion STOP vs reversal MARKET) ──
# The phase classifier proposes; the builders dispose. Every candidate is scored
# with the same transparent 100-point model (score_plan reads plan['phase_context']),
# then the highest score wins with deterministic tie-breaks. Alternatives stay in
# the audit trail so you can see exactly why the losing order types were rejected.
# =============================================================================
def select_best_plan_v4(direction, price, snaps, levels, atr_h1, cfg, bias, dxy_rel, regime, max_eval=None):
    phase_info = classify_market_phase(direction, snaps, levels, float(price), atr_h1, regime)
    trap = assess_trap_risk(direction, snaps, float(price), atr_h1, phase_info)
    harm = harmonize_mtf(direction, snaps, float(price), atr_h1)
    context = {
        'phase': phase_info.get('phase'), 'setup_type': phase_info.get('setup_type'),
        'order_hint': phase_info.get('order_hint'), 'reasons': phase_info.get('reasons'),
        'dol': phase_info.get('dol'), 'range_pos': phase_info.get('range_pos'),
        'premium_discount': phase_info.get('premium_discount'),
        'displacement_atr': phase_info.get('displacement_atr'), 'bos_age': phase_info.get('bos_age'),
        'aligned': phase_info.get('aligned'), 'sweep_recent': phase_info.get('sweep_recent'),
        'm15_choch': phase_info.get('m15_choch'), 'fresh_bos': phase_info.get('fresh_bos'),
        'trap_risk': trap.get('trap_risk'), 'trap_score': trap.get('trap_score'),
        'trap_flags': trap.get('trap_flags'), 'mtf_score': harm.get('score'),
    }
    ltf_snaps = [('M30', snaps.get('M30')), ('M15', snaps.get('M15'))]
    audit, candidates = [], []

    def _attach(plan):
        plan['phase_context'] = context
        plan['market_phase_detail'] = phase_info
        plan['trap_risk'] = trap.get('trap_risk'); plan['trap_score'] = trap.get('trap_score')
        plan['trap_flags'] = trap.get('trap_flags'); plan['mtf_harmonisation'] = harm
        plan['dol'] = phase_info.get('dol'); plan['setup_type'] = phase_info.get('setup_type')
        plan['phase'] = phase_info.get('phase')
        zone = plan.get('zone') or {}
        try:
            sc, bd, cn, ve = score_plan(plan['direction'], plan, zone, bias, snaps, dxy_rel, regime, ltf_snaps, price, atr_h1)
            plan['score'], plan['score_breakdown'], plan['candle_notes'], plan['volume_confirmation'] = sc, bd, cn, ve
        except Exception:
            pass
        return plan

    def _audit_row(kind, tf, bottom, top, entry, zone_score, valid, reason, order_type):
        dist_atr = round(abs(float(price) - float(entry)) / atr_h1, 2) if (entry is not None and atr_h1) else None
        return {'kind': kind, 'tf': tf or 'H1', 'bottom': bottom, 'top': top, 'entry': entry,
                'zone_score': zone_score, 'dist_atr': dist_atr, 'touches': 0, 'confluence': [],
                'valid': bool(valid), 'reason': reason, 'order_type': order_type,
                'phase_context': context, 'volume_confirmation': {}, 'volume_score': 4.0}

    # 1) Continuation / range pullback -> LIMIT (the V3 engine, rescored with V4 context)
    pull_plan, pull_audit = select_best_plan(direction, price, snaps, levels, atr_h1, cfg, bias, dxy_rel, regime, max_eval=max_eval)
    for row in pull_audit:
        row.setdefault('order_type', 'LIMIT')
        row['phase_context'] = context
        audit.append(row)
    if pull_plan is not None:
        candidates.append(_attach(pull_plan))

    # 2) Expansion re-break -> STOP (only while the trigger is still ahead of price)
    want_expansion = (
        phase_info.get('phase') == 'EXPANSION_BREAKOUT'
        or (trap.get('trap_risk') == 'LOW' and phase_info.get('fresh_bos')
            and (phase_info.get('displacement_atr') or 0) >= 1.2)
    )
    if want_expansion and trap.get('trap_risk') != 'HIGH':
        exp_plan, exp_reason = build_expansion_plan(direction, float(price), snaps, levels, atr_h1, cfg, phase_info)
        if exp_plan is not None:
            z = exp_plan.get('zone') or {}
            exp_plan['zone'] = {'kind': z.get('kind', 'Expansion origin'), 'tf': z.get('tf', 'M15'),
                                'top': z.get('top'), 'bottom': z.get('bottom'), 'touches': 0,
                                'confluence': [], 'zone_score': z.get('weight', 2.0),
                                'dist_atr': round(abs(float(price) - float(exp_plan['entry'])) / atr_h1, 2) if atr_h1 else None}
            _attach(exp_plan)
            candidates.append(exp_plan)
            audit.append(_audit_row(exp_plan['zone']['kind'], exp_plan['zone']['tf'], exp_plan['zone']['bottom'],
                                    exp_plan['zone']['top'], exp_plan['entry'], exp_plan['zone'].get('zone_score'),
                                    True, 'expansion STOP candidate', 'STOP'))
            audit[-1]['score'] = exp_plan.get('score'); audit[-1]['volume_confirmation'] = exp_plan.get('volume_confirmation') or {}
        else:
            audit.append(_audit_row('Expansion STOP attempt', 'M15', float(price), float(price), None, 0.0,
                                    False, exp_reason, 'STOP'))
    elif want_expansion:
        audit.append(_audit_row('Expansion STOP attempt', 'M15', float(price), float(price), None, 0.0,
                                False, f"blocked by HIGH trap risk: {'; '.join(trap.get('trap_flags') or [])}", 'STOP'))

    # 3) Reversal after sweep + MSS -> MARKET (triggered only; never anticipated)
    want_reversal = (
        phase_info.get('phase') == 'REVERSAL_AFTER_SWEEP'
        or (phase_info.get('sweep_recent') and phase_info.get('m15_choch'))
    )
    if want_reversal and trap.get('trap_risk') != 'HIGH':
        rev_plan, rev_reason = build_reversal_market_plan(direction, float(price), snaps, levels, atr_h1, cfg, phase_info)
        if rev_plan is not None:
            z = rev_plan.get('zone') or {}
            rev_plan['zone'] = {'kind': z.get('kind', 'Reversal sweep extreme'), 'tf': z.get('tf', 'M15'),
                                'top': z.get('top'), 'bottom': z.get('bottom'), 'touches': 0,
                                'confluence': [], 'zone_score': z.get('weight', 2.0),
                                'dist_atr': 0.0}
            _attach(rev_plan)
            candidates.append(rev_plan)
            audit.append(_audit_row(rev_plan['zone']['kind'], rev_plan['zone']['tf'], rev_plan['zone']['bottom'],
                                    rev_plan['zone']['top'], rev_plan['entry'], rev_plan['zone'].get('zone_score'),
                                    True, 'reversal MARKET candidate', 'MARKET'))
            audit[-1]['score'] = rev_plan.get('score'); audit[-1]['volume_confirmation'] = rev_plan.get('volume_confirmation') or {}
        else:
            audit.append(_audit_row('Reversal MARKET attempt', 'M15', float(price), float(price), None, 0.0,
                                    False, rev_reason, 'MARKET'))
    elif want_reversal:
        audit.append(_audit_row('Reversal MARKET attempt', 'M15', float(price), float(price), None, 0.0,
                                False, f"blocked by HIGH trap risk: {'; '.join(trap.get('trap_flags') or [])}", 'MARKET'))

    if not candidates:
        return None, audit
    _pref = {'LIMIT': 2, 'STOP': 1, 'MARKET': 0}
    best = max(
        candidates,
        key=lambda p: (
            int(p.get('score', 0)),
            float((p.get('volume_confirmation') or {}).get('score', 4.0)),
            -int(p.get('trap_score') or 0),
            _pref.get(p.get('order_type', 'LIMIT'), 1),
            float((p.get('zone') or {}).get('zone_score', 0) or 0),
            p.get('zone', {}).get('tf', ''),
            p.get('zone', {}).get('kind', ''),
            -float(p.get('entry', 0) or 0),
        ),
    )
    best['source'] = 'HTF_STRUCTURE'
    return best, audit

def build_entry_watchlist(plan, audit, direction, cfg, limit=10):
    """Keep alternative entry locations visible alongside the selected executable plan."""
    watchlist = []
    seen = set()

    def add_candidate(kind, timeframe, bottom, top, entry, zone_score, valid, reason, volume, order_type='LIMIT'):
        if entry is None or bottom is None or top is None:
            return
        key = (kind, round(float(entry), int(cfg.get('digits', 2))))
        if key in seen:
            return
        seen.add(key)
        watchlist.append({
            'direction': direction,
            'kind': kind,
            'timeframe': timeframe,
            'zone_bottom': float(min(bottom, top)),
            'zone_top': float(max(bottom, top)),
            'entry': float(entry),
            'zone_score': zone_score,
            'trade_plan_valid': bool(valid),
            'candidate_status': 'structural candidate' if valid else 'watch only',
            'candidate_note': reason or '',
            'order_type': order_type or 'LIMIT',
            'volume_pressure': volume.get('volume_pressure', 'UNAVAILABLE'),
            'net_volume_proxy_pct': volume.get('net_volume_proxy_pct'),
            'buy_volume_proxy_pct': volume.get('buy_volume_proxy_pct'),
            'sell_volume_proxy_pct': volume.get('sell_volume_proxy_pct'),
            'aligned_intervals': volume.get('aligned_timeframes', 0),
            'opposing_intervals': volume.get('opposing_timeframes', 0),
        })

    if plan:
        zone = plan.get('zone') or {}
        add_candidate(
            zone.get('kind', plan.get('source', 'Entry candidate')),
            zone.get('tf', 'H1'),
            zone.get('bottom'),
            zone.get('top'),
            plan.get('entry'),
            zone.get('zone_score'),
            plan.get('source') == 'HTF_STRUCTURE',
            None if plan.get('source') == 'HTF_STRUCTURE' else 'ATR fallback; no ranked HTF zone was available',
            plan.get('volume_confirmation') or {},
            plan.get('order_type', 'LIMIT'),
        )

    for row in audit or []:
        add_candidate(
            row.get('kind', 'HTF zone'),
            row.get('tf', 'H1'),
            row.get('bottom'),
            row.get('top'),
            row.get('entry'),
            row.get('zone_score'),
            row.get('valid', False),
            row.get('reason') if not row.get('valid') else None,
            row.get('volume_confirmation') or {},
            row.get('order_type', 'LIMIT'),
        )
        if len(watchlist) >= limit:
            break
    return watchlist[:limit]


# =============================================================================
# ── V3 CORE: PLAN LIFECYCLE & PLAN LOCK ─────────────────────────────────────
# A plan is created ONCE and then managed until it fills+resolves, is missed, its pending zone is
# invalidated, or the HTF bias genuinely flips. Re-running the analysis returns the SAME plan instead
# of inventing a new one — this is what ends the "BUY now, SELL 30 minutes later" behaviour.
# =============================================================================
def _close_plan(plan, outcome, ts, events, ledger=True):
    plan['status'] = outcome
    plan['closed_at'] = (ts if isinstance(ts, str) else pd.Timestamp(ts).isoformat())
    plan['outcome'] = outcome
    if outcome == 'TP_HIT':
        r = float(plan.get('rr_ratio') or 0.0)
    elif outcome == 'SL_HIT':
        r = -1.0
    else:
        r = 0.0
    plan['r_multiple'] = r
    events.append({'type': outcome, 'time': plan['closed_at']})
    if not ledger:
        return
    state = load_state()
    state['ledger'].append({
        'symbol': plan.get('symbol'), 'direction': plan.get('direction'), 'entry': plan.get('entry'),
        'stop_loss': plan.get('stop_loss'), 'tp1': (plan.get('take_profit') or [None])[0], 'rr': plan.get('rr_ratio'),
        'score': plan.get('score'), 'grade': plan.get('grade'), 'created_at': plan.get('created_at'),
        'filled_at': plan.get('filled_at'), 'closed_at': plan['closed_at'], 'outcome': outcome, 'r': r,
        'zone': (plan.get('zone') or {}).get('kind'),
    })
    if len(state['ledger']) > MAX_LEDGER:
        state['ledger'] = state['ledger'][-MAX_LEDGER:]

def evaluate_plan_lifecycle(plan, price_df, live_price=None, now=None):
    """Walk every candle since the plan was created (pessimistic on same-candle SL/TP ambiguity)."""
    events = []
    if not plan or plan.get('status') not in LIVE_PLAN_STATUSES:
        return events
    now = now or utc_now()
    created = parse_ts(plan.get('created_at'))
    if created is None:
        return events
    buy = plan['direction'] == 'BUY'
    entry, sl = float(plan['entry']), float(plan['stop_loss'])
    tp1 = float(plan['take_profit'][0])
    path = []
    if price_df is not None and not price_df.empty:
        window = price_df[price_df.index > created]
        for ts, row in window.iterrows():
            path.append((ts, float(row['High']), float(row['Low'])))
    if live_price:
        path.append((pd.Timestamp(now), float(live_price), float(live_price)))
    order_type = str(plan.get('order_type') or 'LIMIT').upper()
    for ts, hi, lo in path:
        if plan['status'] == 'PENDING':
            if order_type == 'MARKET':
                # Market plans are filled at creation; a legacy pending market plan fills immediately.
                plan['status'] = 'FILLED'
                plan['filled_at'] = pd.Timestamp(created).isoformat()
                events.append({'type': 'FILLED', 'time': plan['filled_at']})
            elif order_type == 'STOP':
                triggered = (hi >= entry) if buy else (lo <= entry)
                invalidated_first = (lo <= sl) if buy else (hi >= sl)
                ran = (hi >= tp1) if buy else (lo <= tp1)
                if invalidated_first and not triggered:
                    plan['cancel_reason'] = 'STOP order never triggered; the invalidation (SL) level traded first'
                    _close_plan(plan, 'CANCELLED', ts, events)
                    break
                if triggered and not invalidated_first:
                    plan['status'] = 'FILLED'
                    plan['filled_at'] = pd.Timestamp(ts).isoformat()
                    events.append({'type': 'FILLED', 'time': plan['filled_at']})
                elif triggered and invalidated_first:
                    # Same-candle ambiguity: pessimistically assume invalidation came first.
                    plan['cancel_reason'] = 'STOP trigger and invalidation printed in the same candle (assumed stopped first)'
                    _close_plan(plan, 'CANCELLED', ts, events)
                    break
                elif ran:
                    _close_plan(plan, 'MISSED', ts, events)
                    break
                else:
                    continue
            else:  # LIMIT (default, V3 behaviour preserved)
                filled = (lo <= entry) if buy else (hi >= entry)
                ran = ((hi >= tp1) if buy else (lo <= tp1)) and not filled
                if filled:
                    plan['status'] = 'FILLED'
                    plan['filled_at'] = pd.Timestamp(ts).isoformat()
                    events.append({'type': 'FILLED', 'time': plan['filled_at']})
                elif ran:
                    _close_plan(plan, 'MISSED', ts, events)
                    break
                else:
                    continue
        if plan['status'] == 'FILLED':
            sl_hit = (lo <= sl) if buy else (hi >= sl)
            tp_hit = (hi >= tp1) if buy else (lo <= tp1)
            if sl_hit:
                _close_plan(plan, 'SL_HIT', ts, events)
                break
            if tp_hit:
                _close_plan(plan, 'TP_HIT', ts, events)
                break
    expiry_hours = plan.get('expiry_hours')
    if plan.get('status') == 'PENDING' and expiry_hours is not None:
        age_h = (now - created).total_seconds() / 3600.0
        if age_h > float(expiry_hours):
            _close_plan(plan, 'EXPIRED', now.isoformat(), events)
    return events

def pending_plan_invalidation_reason(plan, h1_df):
    """A pending zone is invalid only after a fully closed H1 candle settles through its far edge."""
    if not plan or plan.get('status') != 'PENDING' or h1_df is None or h1_df.empty:
        return None
    if str(plan.get('order_type') or 'LIMIT').upper() == 'MARKET':
        return None  # filled at creation; the SL/TP lifecycle owns it from here
    zone = plan.get('zone') or {}
    if zone.get('bottom') is None or zone.get('top') is None:
        return None
    created = parse_ts(plan.get('created_at'))
    if created is None:
        return None
    candles = closed_candles(h1_df)
    if candles is None or candles.empty:
        return None
    bar_minutes = infer_bar_minutes(candles) or 60
    for ts, row in candles.iterrows():
        opened_at = parse_ts(ts)
        if opened_at is None or opened_at + pd.Timedelta(minutes=bar_minutes) <= created:
            continue
        close = float(row['Close'])
        if plan.get('direction') == 'BUY' and close < float(zone['bottom']):
            return f"H1 closed below the locked demand zone at {zone['bottom']}."
        if plan.get('direction') == 'SELL' and close > float(zone['top']):
            return f"H1 closed above the locked supply zone at {zone['top']}."
    return None

def existing_plan_action(plan, direction, force_new=False, bias_flip_confirmed=False):
    """Keep pending plans stable until an explicit override or confirmed HTF bias flip."""
    if not plan or plan.get('status') not in LIVE_PLAN_STATUSES:
        return 'NEW'
    if plan.get('status') == 'FILLED':
        return 'REUSED' if plan.get('direction') == direction else 'OPEN_TRADE_CONFLICT'
    if force_new or (plan.get('direction') != direction and bias_flip_confirmed):
        return 'NEW'
    return 'REUSED'

def describe_plan_event(plan, ev):
    sym, side = plan.get('symbol'), plan.get('direction')
    entry, sl = plan.get('entry'), plan.get('stop_loss')
    tp1 = (plan.get('take_profit') or [None])[0]
    kind = ev['type']
    if kind == 'FILLED':
        return 'success', f"✅ {sym} {side} {plan.get('order_type', 'LIMIT')} FILLED at {entry}. SL {sl} | TP1 {tp1}. The trade is now live."
    if kind == 'TP_HIT':
        return 'success', f"🎯 {sym} {side} hit TP1 {tp1} (+{plan.get('r_multiple')}R)."
    if kind == 'SL_HIT':
        return 'warning', f"🛑 {sym} {side} stopped out at {sl} (-1R)."
    if kind == 'MISSED':
        return 'info', f"⏭ {sym} {side}: price reached TP1 {tp1} without filling {entry}. Plan closed (missed) — a new plan will be built on the next run."
    if kind == 'EXPIRED':
        return 'info', f"⌛ {sym} {side} {plan.get('order_type', 'LIMIT')} {entry} expired unfilled after {plan.get('expiry_hours', 18)}h."
    if kind == 'CANCELLED':
        return 'warning', f"⛔ {sym} {side} {plan.get('order_type', 'LIMIT')} {entry} cancelled: {plan.get('cancel_reason', 'HTF bias flipped')}."
    if kind == 'STALE':
        return 'info', f"↔ {sym} {side} LIMIT {entry} went stale (price ran too far from the level). Re-planning."
    return 'info', f"{sym} {side}: {kind}"

def push_plan_events(symbol, plan, events):
    for ev in events:
        note_type, text = describe_plan_event(plan, ev)
        add_notification(note_type, text, symbol=symbol, signal=plan.get('direction'))
        if st.session_state.get('notify_plan_events', True) and ev['type'] in ('FILLED', 'TP_HIT', 'SL_HIT', 'CANCELLED', 'MISSED', 'EXPIRED'):
            send_telegram_message(f"📌 <b>DER-AI PLAN UPDATE</b>\n{_escape_telegram_html(text)}")

def get_plan_stats():
    ledger = load_state().get('ledger', [])
    tp = [x for x in ledger if x.get('outcome') == 'TP_HIT']
    sl = [x for x in ledger if x.get('outcome') == 'SL_HIT']
    resolved = len(tp) + len(sl)
    total_r = sum(float(x.get('r') or 0) for x in tp + sl)
    return {
        'total_closed': len(ledger), 'wins': len(tp), 'losses': len(sl),
        'missed': sum(1 for x in ledger if x.get('outcome') == 'MISSED'),
        'expired': sum(1 for x in ledger if x.get('outcome') == 'EXPIRED'),
        'cancelled': sum(1 for x in ledger if x.get('outcome') in ('CANCELLED', 'STALE')),
        'win_rate': (len(tp) / resolved * 100.0) if resolved else None,
        'total_r': round(total_r, 2), 'avg_r': round(total_r / resolved, 2) if resolved else None,
    }

def refresh_live_plans(all_data, symbols=None):
    """Re-check every live plan against the latest candles + live quote (no new signals)."""
    state = load_state(force=True)
    changed = []
    for symbol, plan in list(state['plans'].items()):
        if symbols and symbol not in symbols:
            continue
        if plan.get('status') not in LIVE_PLAN_STATUSES:
            continue
        data = all_data.get(symbol, {}) or {}
        finest = data.get('M10') if data.get('M10') is not None and not data.get('M10').empty else data.get('M15')
        snap = get_live_market_snapshot(symbol, YFINANCE_MAP.get(symbol, symbol), fallback_df=finest)
        events = evaluate_plan_lifecycle(plan, finest, live_price=snap.get('price'))
        if events:
            push_plan_events(symbol, plan, events)
            changed.append(symbol)
    save_state()
    return changed

def mark_plan_sent(symbol):
    state = load_state()
    plan = state['plans'].get(symbol)
    if plan:
        plan['sent'] = True
        save_state()

# =============================================================================
# ── V3 CORE: TEXT BUILDERS ──────────────────────────────────────────────────
# =============================================================================
def _fmt(v, cfg=None):
    if v is None:
        return 'n/a'
    try:
        digits = int((cfg or {}).get('digits', 2))
        return f"{float(v):,.{digits}f}"
    except Exception:
        return str(v)

def describe_snapshot(snap, cfg):
    if not snap:
        return 'data unavailable'
    last = snap['breaks']['last']
    brk = f"{last['kind']} {last['dir'].lower()} ({last['age']} bars ago)" if last else 'no break'
    obs = '; '.join(f"{o['type'].replace('_OB', '')} OB {_fmt(o['bottom'], cfg)}-{_fmt(o['top'], cfg)}" for o in snap['order_blocks'][:3]) or 'none'
    fvg = '; '.join(f"{f['type'].replace('_FVG', '')} FVG {_fmt(f['bottom'], cfg)}-{_fmt(f['top'], cfg)}" for f in snap['fvgs'][:2]) or 'none'
    hs = [p['price'] for p in snap['pivots'] if p['type'] == 'H' and not p.get('swept')][-2:]
    ls = [p['price'] for p in snap['pivots'] if p['type'] == 'L' and not p.get('swept')][-2:]
    rng = snap['range']
    last_candle = snap.get('candles') or []
    cndl = last_candle[-1]['pattern'] if last_candle else 'n/a'
    expansion = 'n/a'
    d = snap.get('df')
    atr = snap.get('atr')
    if d is not None and len(d) >= 3 and atr:
        last_range = float(d['High'].iloc[-1] - d['Low'].iloc[-1])
        prior_ranges = (pd.to_numeric(d['High'], errors='coerce') - pd.to_numeric(d['Low'], errors='coerce')).iloc[-21:-1]
        median_range = float(prior_ranges.median()) if not prior_ranges.empty else 0.0
        expansion = f"last range {last_range / atr:.2f} ATR, {last_range / median_range:.2f}x prior-20 median" if median_range > 0 else f"last range {last_range / atr:.2f} ATR"
    swept = [p for p in snap['pivots'] if p.get('swept')][-2:]
    sweep_text = ', '.join(
        f"{p['type']} {_fmt(p['price'], cfg)} ({p.get('swept_at', 'time n/a')})" for p in swept
    ) or 'none recently confirmed'
    return (f"structure={snap['trend']} ({snap['pattern']}), last break={brk}, EMA={snap['ema']['state']}, RSI={snap['rsi']}, last candle={cndl}, "
            f"expansion evidence={expansion}, confirmed sweeps=[{sweep_text}], "
            f"unmitigated OBs=[{obs}], open FVGs=[{fvg}], live swing highs={[_fmt(x, cfg) for x in hs]}, live swing lows={[_fmt(x, cfg) for x in ls]}, "
            f"dealing range {_fmt(rng['low'], cfg)}-{_fmt(rng['high'], cfg)}")

def build_plan_reasoning(symbol, plan, bias, cfg, live_price):
    z = plan['zone']
    side = plan['direction']
    tps = plan['take_profit']
    move = 'sell-off' if side == 'SELL' else 'rally'
    invalidation_edge = z['top'] if side == 'SELL' else z['bottom']
    bias_txt = f"HTF bias is {bias['word']} (score {bias['score']:+.0f}; H4 {bias['h4_score']:+.0f}, H1 {bias['h1_score']:+.0f}; {'H4 and H1 aligned' if bias['aligned'] else 'H4/H1 not fully aligned'})"
    if bias['held']:
        bias_txt += ' - standing bias retained'
    conf = f", stacked with {', '.join(z['confluence'][:3])}" if z.get('confluence') else ''
    ltf = f" Refined on {', '.join(plan['ltf_refs'])} inside the zone." if plan.get('ltf_refs') else ' No sharper M30/M15 level inside the zone, so the zone mean-threshold is used.'
    _pc = plan.get('phase_context') or {}
    _phase_txt = ''
    if _pc.get('phase'):
        _why = '; '.join((_pc.get('reasons') or [])[:3])
        _phase_txt = (f" V4 phase: {_pc['phase']} ({_pc.get('setup_type', '')}) via {plan.get('order_type', 'LIMIT')} order"
                      + (f" — {_why}" if _why else '')
                      + (f" Trap risk {_pc.get('trap_risk', 'n/a')}." if _pc.get('trap_risk') else '')
                      + (f" Draw on liquidity: {(_pc.get('dol') or {}).get('kind', 'n/a')} at {_fmt((_pc.get('dol') or {}).get('price'), cfg)}." if _pc.get('dol') else ''))
    _otype = plan.get('order_type', 'LIMIT')
    if _otype == 'STOP':
        _entry_txt = f"the {z['kind']} is the expansion origin; the {_otype} order triggers only on a re-break through {_fmt(plan.get('trigger_level', plan['entry']), cfg)}"
    elif _otype == 'MARKET':
        _entry_txt = f"the reversal is already triggered (sweep reclaim + M15/M30 structure shift), so entry is at market near {_fmt(live_price, cfg)} with invalidation beyond the sweep extreme"
    else:
        _entry_txt = f"the {z['kind']} ({_fmt(z['bottom'], cfg)}-{_fmt(z['top'], cfg)}{conf}) is a candidate re-entry area if price pulls back before the {move}"
    return (
        f"{bias_txt}. At {_fmt(live_price, cfg)}, {_entry_txt}."
        f"{_phase_txt}{ltf} Entry {_fmt(plan['entry'], cfg)}; SL {_fmt(plan['stop_loss'], cfg)} beyond {plan['sl_anchor']}; "
        f"TP1 {_fmt(tps[0], cfg)} ({plan['tp1_kind']}, {plan['rr_ratio']}R), TP2 {_fmt(tps[1], cfg)} ({plan['tp2_kind']}). "
        f"Price may continue without retesting this area; do not chase. Before entry, the idea is invalidated by an H1 close beyond the zone edge at {_fmt(invalidation_edge, cfg)} or a confirmed opposing H1/H4 structure break. After entry, the stop loss remains the trade invalidation."
    )

# =============================================================================
# ── V4 CORE: AI AUDITOR PROMPT (phase / order-type / trap / DOL aware) ───────
# The Python engine owns direction and every price level. The AI's job is to
# audit the CHOSEN candidate against the full packet: verify the market-phase
# call, challenge the order type (LIMIT vs STOP vs MARKET), hunt for traps,
# check premium/discount discipline and draw-on-liquidity, and score-adjust
# by at most ±6. It must never invent prices or flip direction.
# =============================================================================
def build_ai_audit_prompt_v4(symbol, plan, bias, audit, snaps, cfg, live_price, dxy, dxy_rel, levels):
    cand_lines = []
    for n, row in enumerate(audit[:12], 1):
        vol = row.get('volume_confirmation') or {}
        cand_lines.append(
            f"{n}. [{row.get('order_type', 'LIMIT')}] {row.get('kind')} {_fmt(row.get('bottom'), cfg)}-{_fmt(row.get('top'), cfg)}"
            f" -> entry {_fmt(row.get('entry'), cfg)}, zone score {row.get('zone_score')}, dist {row.get('dist_atr')} ATR, "
            f"score {row.get('score', 'n/a')}, volume {vol.get('score', row.get('volume_score', 'n/a'))}/8 "
            f"({vol.get('volume_pressure', 'n/a')}, net {vol.get('net_volume_proxy_pct', 'n/a')}%), "
            f"{'VALID' if row.get('valid') else 'rejected: ' + str(row.get('reason', ''))}"
        )
    lv = ', '.join(f"{k} {_fmt(v, cfg)}" for k, v in levels.items()) or 'n/a'
    pc = plan.get('phase_context') or {}
    harm = plan.get('mtf_harmonisation') or {}
    trap_flags = plan.get('trap_flags') or pc.get('trap_flags') or []

    def _detector_lines(label):
        snap = snaps.get(label) or {}
        def _fmt_zones(items, fmt):
            return '; '.join(fmt(x) for x in (items or [])[:3]) or 'none'
        brk = _fmt_zones(snap.get('breakers'), lambda x: f"{x['type']} {_fmt(x['bottom'], cfg)}-{_fmt(x['top'], cfg)}")
        ifv = _fmt_zones(snap.get('ifvgs'), lambda x: f"{x['type']} {_fmt(x['bottom'], cfg)}-{_fmt(x['top'], cfg)}")
        bpr = _fmt_zones(snap.get('bprs'), lambda x: f"BPR {_fmt(x['bottom'], cfg)}-{_fmt(x['top'], cfg)}")
        swp = _fmt_zones(snap.get('sweeps'), lambda x: f"{x['side']} {_fmt(x['level'], cfg)} depth {x.get('depth_atr')}ATR reclaimed={x.get('reclaimed')} age={x.get('age_bars')}bars")
        iote = snap.get('impulse_ote')
        iote_txt = f"{iote['type']} {_fmt(iote['bottom'], cfg)}-{_fmt(iote['top'], cfg)} (mid {_fmt(iote['mid'], cfg)})" if iote else 'none'
        return (f"{label} DETECTORS: breakers=[{brk}] | IFVGs=[{ifv}] | BPR=[{bpr}] | impulse-OTE={iote_txt} | sweeps=[{swp}]")

    structure_lines = '\n'.join(
        f"{label}: {describe_snapshot(snaps.get(label), cfg)}"
        for label in ('H4', 'H1', 'M30', 'M15', 'M10', 'M5')
    )
    detector_lines = '\n'.join(_detector_lines(lb) for lb in ('H4', 'H1', 'M15', 'M30'))
    volume_frames = snaps.get('_volume_frames') or {}
    volume_lines = []
    for label in ('M10', 'M15', 'M30', 'H1', 'H4'):
        frame = volume_frames.get(label) or {}
        metrics = ((frame.get('micro') or {}).get('volume_analysis') or {})
        if not metrics.get('available'):
            volume_lines.append(f"{label}: OHLCV volume unavailable on this feed")
            continue
        profile = metrics.get('profile') or {}
        volume_lines.append(
            f"{label}: pressure proxy {metrics.get('net_volume_proxy_side')} {metrics.get('net_volume_proxy_pct')}%, "
            f"OBV {metrics.get('obv_trend_pct')}%, CMF20 {metrics.get('cmf20_pct')}%, MFI {metrics.get('mfi14')}, "
            f"RVOL {metrics.get('rvol')}, VWAP {(frame.get('micro') or {}).get('price_vs_vwap', 'n/a')}, "
            f"POC/VAL/VAH {_fmt(profile.get('poc'), cfg)}/{_fmt(profile.get('val'), cfg)}/{_fmt(profile.get('vah'), cfg)}"
        )
    setup_reason = '; '.join((pc.get('reasons') or [])[:5]) or 'not supplied by engine'
    body = f"""You are the senior top-down market-structure auditor for an institutional trading desk. A deterministic Python engine has already classified the market phase, ranked HTF zones, chosen ONE candidate plan (direction, order type, entry, SL, TP1, TP2) and scored it out of 100. Your job is to AUDIT that exact candidate against the full evidence packet below — not to invent a new setup.

HARD RULES (violating any of these fails the audit):
1. You must NEVER change direction, order type, entry, SL or targets, and NEVER invent a price, level, zone or timeframe reading that is not in this packet. Quote levels exactly as given.
2. You must NEVER recommend chasing price, never call OHLCV volume proxies "real order flow" or "institutional orders", and never present the Python score as a calibrated probability of winning.
3. Missing/unavailable data is NOT confirmation. If a feed, timeframe or detector is absent, say so explicitly in missing_confirmations.
4. H4 sets regime, H1 sets the setup location, M30 shows pullback maturity, M15 is the trigger timeframe, M10/M5 are timing only. Lower timeframes can NEVER out-vote a confirmed H4/H1 structure; an LTF move against bias while price sits in an HTF zone is the normal pullback, not a conflict.

SYMBOL: {symbol} | LIVE PRICE: {_fmt(live_price, cfg)}
LOCKED CANDIDATE: {plan['direction']} {plan.get('order_type', 'LIMIT')} | entry {_fmt(plan['entry'], cfg)} | SL {_fmt(plan['stop_loss'], cfg)} | TP1 {_fmt(plan['take_profit'][0], cfg)} ({plan['tp1_kind']}) | TP2 {_fmt(plan['take_profit'][1], cfg)} ({plan['tp2_kind']}) | R:R {plan['rr_ratio']}
CHOSEN ZONE/ORIGIN: {plan['zone']['kind']} {_fmt(plan['zone']['bottom'], cfg)}-{_fmt(plan['zone']['top'], cfg)}; confluence: {', '.join(plan['zone'].get('confluence') or []) or 'none'}; LTF refinement: {', '.join(plan.get('ltf_refs') or []) or 'none'}
ENGINE PHASE CALL: phase={pc.get('phase', 'n/a')}, setup={pc.get('setup_type', 'n/a')}, order_hint={pc.get('order_hint', 'n/a')}, premium/discount={pc.get('premium_discount', 'n/a')} (range pos {pc.get('range_pos', 'n/a')}), displacement={pc.get('displacement_atr', 'n/a')} ATR, fresh BOS age={pc.get('bos_age', 'n/a')} H1 bars, sweep_recent={pc.get('sweep_recent', 'n/a')}, M15 CHOCH={pc.get('m15_choch', 'n/a')}
ENGINE REASONS FOR PHASE: {setup_reason}
DRAW ON LIQUIDITY (engine DOL target in trade direction): {json.dumps(pc.get('dol') or plan.get('dol') or {}, default=str)}
TRAP RISK (engine): {plan.get('trap_risk', pc.get('trap_risk', 'n/a'))} (score {plan.get('trap_score', pc.get('trap_score', 'n/a'))}/100); flags: {'; '.join(str(x) for x in trap_flags) or 'none'}
MTF HARMONISATION (engine, score {harm.get('score', 'n/a')}/100): {harm.get('narrative', 'unavailable')} Conflicts: {'; '.join(harm.get('conflicts') or []) or 'none reported'}
PYTHON SCORE: {plan['score']}/100 -> {json.dumps(plan['score_breakdown'])}
HTF BIAS ({bias['word']}, score {bias['score']:+.0f}): {' | '.join(bias['evidence'][:8])}. {' '.join(bias['notes'])}
MULTI-TIMEFRAME STRUCTURE (closed candles only):
{structure_lines}
DETECTORS (breakers / inversion FVGs / BPR / impulse OTE / sweeps):
{detector_lines}
VOLUME EVIDENCE (estimates unless signed prints are stated; never consolidated flow):
{chr(10).join(volume_lines) or 'unavailable'}
KEY LEVELS (prior day/week + today session ranges where available): {lv}
DXY: {dxy.get('detail')} -> relation to this trade: {dxy_rel}
ALL CANDIDATES THE ENGINE COMPARED (audit trail — the locked candidate was picked from these):
{chr(10).join(cand_lines) or 'none'}

AUDIT TASKS — answer each from the packet only:
1. PHASE VERDICT: independently classify the phase (continuation_pullback / expansion_breakout / reversal_after_sweep / range / mixed) from H4+H1 structure, displacement and range position. State whether you AGREE with the engine phase and why, citing the specific BOS/CHOCH, displacement (ATR) and premium/discount evidence.
2. ORDER-TYPE VERDICT: is LIMIT / STOP / MARKET the right execution for this phase? LIMIT requires price to still be heading INTO an HTF zone; STOP requires a genuine displacement + structure break with the trigger still ahead of price (never chase a passed trigger); MARKET requires a completed sweep->reclaim->MSS/CHOCH trigger sequence. Flag any mismatch explicitly.
3. TRAP HUNT: actively look for false-breakout/wick-only breaks, unreclaimed sweeps, failing breakouts, entries at equilibrium mid-range, and chasing beyond EMA50. Give trap_risk LOW/MEDIUM/HIGH with packet evidence for each reason.
4. LIQUIDITY & DOL: where is price actually drawn to next (nearest opposing pool: equal highs/lows, PDH/PDL, PWH/PWL, session extremes, opposing OB/FVG)? Are TP1/TP2 aimed at real pools or at empty space? Is any pool between entry and TP1 likely to trap the trade?
5. PREMIUM/DISCOUNT DISCIPLINE: flag buying in premium or selling in discount for continuation ideas. Reversal fades at extremes are a different model — judge them as reversals, not continuations.
6. SWEEP->DISPLACEMENT->MSS SEQUENCE (reversals) or BOS->displacement->retracement (continuations/expansions): state which steps are COMPLETE, which are merely anticipated, and which are missing. Anticipated steps are risks, not confirmations.
7. INVALIDATION & TARGETS: is SL beyond the level that actually invalidates the thesis (zone distal/sweep extreme), and is TP1 a structural pool paying the stated R:R? Say if either looks arbitrary.
8. MTF SYNTHESIS: one concise paragraph using the fixed TF roles above. Name every conflict and every missing/duplicated input. Do not count agreeing timeframes as independent votes.
9. WHAT WOULD CHANGE YOUR MIND: the single next closed-candle event (specific level + timeframe) that would upgrade, downgrade or kill this candidate.
10. VERDICT: agree=true unless there is a MATERIAL structural conflict (wrong phase, wrong order type for the evidence, HIGH trap risk, or targets into empty space). score_adjustment must be an integer in [-6, +6]: +6 only for exceptional multi-evidence alignment, negative for every material concern, -6 if you flag HIGH trap risk. List up to 3 specific risk_flags. Reasoning: 4-6 sentences maximum, every claim tied to a packet level/reading, ending with the invalidation statement.

Output complete valid JSON only (no markdown, no code fences):
{{"agree": true, "score_adjustment": 0, "market_phase": "mixed", "phase_agreement": "agree/disagree + why", "order_type_agreement": "agree/disagree + why", "trap_risk": "LOW", "trap_reasons": [], "dol_read": "...", "premium_discount_check": "...", "liquidity_sweep_read": "...", "displacement_read": "...", "mtf_alignment": "...", "htf_bias_basis": "...", "ltf_entry_basis": "...", "invalidation_check": "...", "target_realism": "...", "missing_confirmations": [], "what_would_change_my_mind": "...", "risk_flags": [], "next_level_watch": "...", "visual_levels": "...", "microstructure_read": "...", "reasoning": "..."}}"""
    return body

def build_ai_audit_prompt(symbol, plan, bias, audit, snaps, cfg, live_price, dxy, dxy_rel, levels):
    cand_lines = []
    for n, row in enumerate(audit[:10], 1):
        volume_evidence = row.get('volume_confirmation') or {}
        cand_lines.append(f"{n}. {row['kind']} {_fmt(row['bottom'], cfg)}-{_fmt(row['top'], cfg)} -> entry {_fmt(row['entry'], cfg)}, zone score {row['zone_score']}, "
                          f"{row['dist_atr']} ATR away, volume {row.get('volume_score', 'n/a')}/8, "
                          f"zone pressure {volume_evidence.get('volume_pressure', 'UNAVAILABLE')} "
                          f"(net {volume_evidence.get('net_volume_proxy_pct', 'n/a')}%, "
                          f"buy/sell proxy {volume_evidence.get('buy_volume_proxy_pct', 'n/a')}/{volume_evidence.get('sell_volume_proxy_pct', 'n/a')}%), "
                          f"{volume_evidence.get('aligned_timeframes', 0)} aligned/{volume_evidence.get('opposing_timeframes', 0)} opposing source intervals, "
                          f"{'VALID' if row['valid'] else 'rejected: ' + row['reason']}")
    lv = ', '.join(f"{k} {_fmt(v, cfg)}" for k, v in levels.items()) or 'n/a'
    m10 = snaps.get('_micro_m10') or {}
    volume_frames = snaps.get('_volume_frames') or {}
    volume_lines = []
    for label in ('M5', 'M10', 'M15', 'M30', 'H1', 'H4'):
        frame = volume_frames.get(label) or {}
        micro = frame.get('micro') or {}
        metrics = micro.get('volume_analysis') or {}
        trade_delta = metrics.get('trade_delta') or {}
        trade_delta_text = (
            f"signed trade delta {trade_delta.get('delta_pct')}% across {trade_delta.get('trade_count')} prints/"
            f"{trade_delta.get('covered_bars')} covered bars ({trade_delta.get('source')})"
            if trade_delta.get('available') else f"signed trade delta unavailable ({trade_delta.get('source', 'no verified feed')})"
        )
        if not metrics.get('available'):
            volume_lines.append(f"{label}: OHLCV volume unavailable; {trade_delta_text}")
            continue
        profile = metrics.get('profile') or {}
        hvn_text = ', '.join(
            f"{_fmt(node['price'], cfg)} ({node['volume_share_pct']}% estimated profile share)"
            for node in profile.get('hvn_levels', [])
        ) or 'none identified'
        volume_lines.append(
            f"{label} ({metrics.get('bar_minutes', '?')}m bars; source {frame.get('instrument', 'unknown')}): global pressure proxy {metrics.get('net_volume_proxy_side')} {metrics.get('net_volume_proxy_pct')}%, "
            f"body pressure {metrics.get('body_pressure_pct')}%, OBV trend {metrics.get('obv_trend_pct')}%, CMF20 {metrics.get('cmf20_pct')}%, "
            f"MFI14 {metrics.get('mfi14')}, delta trend {metrics.get('delta_trend_pct')}%, RVOL {metrics.get('rvol')}, "
            f"{trade_delta_text}, "
            f"VWAP {micro.get('price_vs_vwap', 'n/a')}, POC/VAL/VAH {profile.get('poc')}/{profile.get('val')}/{profile.get('vah')}, estimated HVNs [{hvn_text}]"
        )
    m10_candles = snaps.get('_candles_m10') or []
    m10_pattern = m10_candles[-1]['pattern'] if m10_candles else 'n/a'
    structure_lines = '\n'.join(
        f"{label}: {describe_snapshot(snaps.get(label), cfg)}"
        for label in ('H4', 'H1', 'M30', 'M15', 'M10', 'M5')
    )
    body = f"""You are the cross-timeframe market-structure auditor. The deterministic Python engine has already ranked structural zones and locked one candidate plan. Synthesize the evidence from H4, H1, M30, M15, M10 and M5 into one coherent assessment of that exact candidate. Do not invent a second setup or change direction, entry, stop or target; the engine owns those levels. H4/H1 establish regime and directional context, M30/M15 locate the execution area, and M10/M5 assess timing. Do not let several noisy lower-timeframe signals outvote a confirmed higher-timeframe structure.

SYMBOL: {symbol} | LIVE PRICE: {_fmt(live_price, cfg)}
LOCKED PLAN: {plan['direction']} LIMIT | entry {_fmt(plan['entry'], cfg)} | SL {_fmt(plan['stop_loss'], cfg)} | TP1 {_fmt(plan['take_profit'][0], cfg)} ({plan['tp1_kind']}) | TP2 {_fmt(plan['take_profit'][1], cfg)} | R:R {plan['rr_ratio']}
CHOSEN ZONE: {plan['zone']['kind']} {_fmt(plan['zone']['bottom'], cfg)}-{_fmt(plan['zone']['top'], cfg)}; confluence: {', '.join(plan['zone'].get('confluence') or []) or 'none'}; LTF refinement: {', '.join(plan.get('ltf_refs') or []) or 'none'}
CHOSEN ZONE VOLUME CONFIRMATION: {json.dumps(plan.get('volume_confirmation') or {})}
PYTHON SCORE: {plan['score']}/100 -> {json.dumps(plan['score_breakdown'])}
QUALITY RULE: Audit the selected highest-ranked executable candidate and say whether the evidence is aligned, mixed, or materially conflicting. H4/H1 alignment, structural entry/target, score, and volume evidence affect its quality and risk warnings; never imply that the score is a calibrated probability. Missing or duplicated data is not confirmation. Price and volume are feed-specific; distinguish signed exchange prints from OHLCV pressure estimates.
HTF BIAS ({bias['word']}, score {bias['score']:+.0f}): {' | '.join(bias['evidence'][:8])}. {' '.join(bias['notes'])}
MULTI-TIMEFRAME STRUCTURE (closed candles only):
{structure_lines}
M10 MICRO: VWAP {m10.get('vwap', 'n/a')} | price vs VWAP {m10.get('price_vs_vwap', 'n/a')} | RVOL {m10.get('rvol', 'n/a')} | momentum {m10.get('momentum', 'n/a')} | last candle {m10_pattern}
MULTI-TIMEFRAME VOLUME INDICATORS:
{chr(10).join(volume_lines)}
VOLUME DATA LIMIT: OHLCV pressure, OBV, MFI, and volume-at-price are estimates; the profile distributes each bar's volume uniformly across its high-low range. Signed Bitfinex prints are actual signed trades on that one venue only, never consolidated market-wide delta. Yahoo/OTC FX and index references may have no meaningful centralized volume. A POC/HVN is historical traded-volume concentration, not proof of resting orders or participant identity. Interpret missing intervals explicitly and do not call a proxy verified aggressor flow.
KEY LEVELS: {lv}
DXY: {dxy.get('detail')} -> relation to this trade: {dxy_rel}
RANKED HTF ENTRY CANDIDATES:
{chr(10).join(cand_lines) or 'none'}

TASKS:
1. Assign market_phase one of continuation, expansion, early_reversal, range, or mixed. Expansion requires a closed-bar range/structure break with participation evidence; do not label a lone spike an expansion.
2. Assess early_reversal evidence using a confirmed liquidity sweep/rejection and opposing structure shift; treat an unconfirmed lower-timeframe reversal as a risk, not an H4/H1 bias flip.
3. Give mtf_alignment as a concise H4-to-M5 synthesis. State conflicts and missing/duplicated inputs; do not use a simple timeframe vote.
4. Audit the locked setup and assign agree=false only for a material structural conflict. Give score_adjustment between -6 and +6 and up to 3 specific risk_flags.
5. Give htf_bias_basis, ltf_entry_basis, next_level_watch, visual_levels (or "unavailable" without a screenshot), microstructure_read, and a concise 3-4 sentence reasoning. Include invalidation and target context.
6. Describe a re-entry only as a ranked candidate zone. Never invent prices, predict an exact pullback, or imply price must retrace.
Output complete valid JSON only (no markdown, no code fences):
{{"agree": true, "score_adjustment": 0, "market_phase": "mixed", "mtf_alignment": "...", "expansion_reversal_read": "...", "htf_bias_basis": "...", "ltf_entry_basis": "...", "risk_flags": [], "next_level_watch": "...", "visual_levels": "...", "microstructure_read": "...", "reasoning": "..."}}"""
    return body

def build_telegram_signal_message(symbol, result):
    cfg = get_pair_config(symbol)
    tps = result.get('take_profit') or []
    tp1 = _fmt(tps[0], cfg) if tps else 'N/A'
    tp2 = _fmt(tps[1], cfg) if len(tps) > 1 else None
    signal = _escape_telegram_html(normalize_ai_signal(result.get('signal')))
    order_type = _escape_telegram_html(result.get('order_type', 'LIMIT'))
    zone = result.get('zone') or {}
    bias = result.get('htf_bias') or {}
    reasoning = str(result.get('reasoning') or '')
    if len(reasoning) > 1100:
        reasoning = reasoning[:1097] + '...'
    lines = [
        "🌍 <b>DER-AI MARKET SIGNAL</b>",
        f"📊 <b>{_escape_telegram_html(symbol)}</b> - {signal} {order_type} | Grade {_escape_telegram_html(result.get('grade', '-'))}",
        f"🧭 HTF Bias: {_escape_telegram_html(bias.get('word', 'n/a'))} (score {bias.get('score', 0):+.0f}{', H4+H1 aligned' if bias.get('aligned') else ''})",
    ]
    _phase_ctx = result.get('phase_context') or {}
    if result.get('engine_phase') or _phase_ctx.get('phase'):
        lines.append(
            f"🧭 Phase: {_escape_telegram_html(result.get('engine_phase') or _phase_ctx.get('phase', 'n/a'))}"
            f" ({_escape_telegram_html(_phase_ctx.get('setup_type', ''))})"
            f" | Trap risk: {_escape_telegram_html(result.get('trap_risk') or 'n/a')}"
            f" | Order: {order_type}"
        )
    market_data = result.get('market_data') or {}
    if market_data.get('instrument'):
        lines.append(
            f"💹 Feed: {_escape_telegram_html(market_data['instrument'])} "
            f"({_escape_telegram_html(market_data.get('source', 'unknown'))})"
        )
    if market_data.get('quote_time'):
        quote_time = str(market_data['quote_time'])[:19].replace('T', ' ')
        quote_age = market_data.get('quote_age_seconds')
        lines.append(
            f"🕒 Live reference {_fmt(market_data.get('price'), cfg)} at {quote_time} UTC"
            + (f" ({quote_age}s old)" if quote_age is not None else '')
        )
    if market_data.get('provider') in ('gold_api', 'gold_api_basis_estimate'):
        basis = market_data.get('analysis_candle_basis_adjustment')
        lines.append(
            "📈 Historical candle prices use Bitfinex XAUT/USD with a spot-basis shift of "
            f"{_fmt(basis, cfg) if basis is not None else 'unavailable'}."
        )
    elif market_data.get('provider') == 'bitfinex_basis_estimate':
        lines.append('📈 Live Gold-API spot quote converted to the Bitfinex XAUT/USD candle basis (estimate).')
    if zone:
        lines.append(f"📍 Zone: {_escape_telegram_html(zone.get('kind'))} {_fmt(zone.get('bottom'), cfg)}-{_fmt(zone.get('top'), cfg)}")
    if symbol == 'XAUUSD':
        lines.append('⚠️ Public gold proxy feed; may differ from your broker spot/CFD quote.')
        reference = market_data.get('reference_quote') or {}
        if reference.get('price') is not None:
            lines.append(
                f"🔎 Yahoo GC=F futures reference: {_fmt(reference['price'], cfg)} "
                f"(primary/reference {market_data.get('reference_difference_pct', 'n/a')}%)"
            )
    lines.append(f"🤖 Model: {_escape_telegram_html(result.get('model_used', 'Unknown'))} | 📈 Score: {result.get('confluence_score', 0)}/100 | 🔋 Tokens: {result.get('total_tokens', 'N/A')}")
    lines.append(f"🧾 Order: {_escape_telegram_html(result.get('order_type', 'LIMIT'))}")
    tp_txt = f"🎯 TP1: {tp1}" + (f" | TP2: {tp2}" if tp2 else '')
    lines.append(f"💰 Entry: {_fmt(result.get('entry'), cfg)} | 🛑 SL: {_fmt(result.get('stop_loss'), cfg)} | {tp_txt}")
    lines.append(f"📐 R:R {result.get('rr_ratio')} | ⏳ Valid until the entry zone is invalidated or an opposing HTF bias flip is confirmed")
    lines.append(f"📈 DXY: {_escape_telegram_html(result.get('dxy_correlation'))}")
    lines.append(f"🎚️ Confidence: {_escape_telegram_html(result.get('confidence', 'n/a'))} | confluence score {result.get('confluence_score', 0)}/100")
    volume = result.get('volume_confirmation') or {}
    lines.append(
        f"📊 Volume proxy: {_escape_telegram_html(volume.get('volume_pressure', 'UNAVAILABLE'))} | "
        f"net {_escape_telegram_html(volume.get('net_volume_proxy_pct', 'n/a'))}% | "
        f"buy/sell {_escape_telegram_html(volume.get('buy_volume_proxy_pct', 'n/a'))}%/"
        f"{_escape_telegram_html(volume.get('sell_volume_proxy_pct', 'n/a'))}%"
    )
    warnings = result.get('quality_warnings') or []
    if warnings:
        lines.append("⚠️ <b>Quality risks:</b> " + _escape_telegram_html('; '.join(warnings[:3])))
    if result.get('risk_flags'):
        lines.append("⚠️ " + _escape_telegram_html('; '.join(str(x) for x in result['risk_flags'][:3])))
    lines.append(f"🧠 {_escape_telegram_html(reasoning)}")
    return '\n'.join(lines)

# =============================================================================
# ── V3 CORE: ORCHESTRATOR ───────────────────────────────────────────────────
# =============================================================================
def _plan_side_ok(direction, entry, price, min_gap):
    return (price - entry) >= min_gap * 0.999 if direction == 'BUY' else (entry - price) >= min_gap * 0.999

def detect_market_closed(symbol, df):
    """Non-crypto symbols close on weekends/holidays; a plan is still built, but not pushed."""
    if symbol == 'BTCUSD':
        return False
    try:
        mins = infer_bar_minutes(df) or 15
        last_open = df.index[-1]
        last_open = last_open.tz_localize('UTC') if last_open.tzinfo is None else last_open.tz_convert('UTC')
        idle = (utc_now() - last_open.to_pydatetime()).total_seconds() / 60.0
        return idle > max(3 * mins, 90)
    except Exception:
        return False

def _finalize_result(symbol, plan, bias, audit, cfg, live_price, ai, dxy, dxy_rel, snaps, levels, regime, market_closed, atr_h1):
    score = int(plan['score'])
    ai_used = bool(ai and ai.get('api_status') in ('SUCCESS', 'SUCCESS_EXTRACTED'))
    notes = []
    notes.extend(bias['notes'])
    notes.extend(plan.get('candle_notes') or [])
    ai_text = ''
    risk_flags = []
    if ai_used:
        try:
            adj = int(max(-6, min(6, round(float(ai.get('score_adjustment', 0) or 0)))))
        except Exception:
            adj = 0
        agree = ai.get('agree')
        if agree is False:
            adj = min(adj, -4)
            notes.append('AI auditor DISAGREED with the plan (direction and levels unchanged; conviction reduced).')
        if str(ai.get('trap_risk') or '').upper().startswith('HIGH'):
            adj = min(adj, -6)
            notes.append('AI auditor flagged HIGH trap risk (score reduced; direction and levels unchanged).')
        if str(ai.get('order_type_agreement') or '').lower().startswith('disagree'):
            adj = min(adj, -3)
            notes.append('AI auditor disagreed with the chosen order type for this phase (levels unchanged).')
        score = max(0, min(100, score + adj))
        ai_text = str(ai.get('reasoning') or '').strip()
        risk_flags = [str(x) for x in (ai.get('risk_flags') or []) if x][:3]
    py_reason = build_plan_reasoning(symbol, plan, bias, cfg, live_price)
    reasoning = py_reason + (f" Auditor: {ai_text}" if ai_text else '')
    volume_frames = snaps.get('_volume_frames') or {}
    zone_volume_by_tf = (plan.get('volume_confirmation') or {}).get('timeframes') or {}
    volume_analysis_by_tf = {}
    for label, frame in volume_frames.items():
        micro = frame.get('micro') or {}
        metrics = micro.get('volume_analysis') or {}
        trade_delta = metrics.get('trade_delta') or {}
        if metrics.get('available') or trade_delta.get('available'):
            volume_analysis_by_tf[label] = {
                **metrics, 'vwap': micro.get('vwap'), 'price_vs_vwap': micro.get('price_vs_vwap'),
                'zone': zone_volume_by_tf.get(label, {}), 'instrument': frame.get('instrument', 'unknown')
            }
    result = {
        'symbol': symbol, 'signal': plan['direction'], 'bias': bias['word'],
        'confluence_score': score, 'confidence': confidence_for(score), 'grade': grade_for(score),
        'dxy_correlation': dxy_rel, 'reasoning': reasoning, 'python_reasoning': py_reason,
        'entry': plan['entry'], 'stop_loss': plan['stop_loss'], 'take_profit': plan['take_profit'],
        'rr_ratio': plan['rr_ratio'], 'order_type': plan.get('order_type', 'LIMIT'), 'exhaustion_target': plan['take_profit'][0],
        'expiry_hours': cfg['plan_expiry_hours'],
        'order_expiry': 'until the entry zone is invalidated or an opposing HTF bias flip is confirmed',
        'invalidation': f"H1 close beyond the {plan['direction'].lower()} zone edge or a confirmed opposing H1/H4 structure break",
        'order_description': (f"{plan['direction']} {plan.get('order_type', 'LIMIT')} {_fmt(plan['entry'], cfg)} | SL {_fmt(plan['stop_loss'], cfg)} | "
                              f"TP1 {_fmt(plan['take_profit'][0], cfg)} | TP2 {_fmt(plan['take_profit'][1], cfg)} | valid until structural invalidation."),
        'zone': plan['zone'], 'htf_bias': bias, 'score_breakdown': plan['score_breakdown'],
        'python_score': int(plan['score']), 'candidates': audit[:6], 'levels_source': plan.get('source', 'HTF_STRUCTURE'),
        'entry_candidates': build_entry_watchlist(plan, audit, plan['direction'], cfg),
        'tp1_structural': plan.get('tp1_structural'), 'tp2_structural': plan.get('tp2_structural'),
        'sl_anchor': plan['sl_anchor'], 'tp1_kind': plan['tp1_kind'], 'tp2_kind': plan['tp2_kind'], 'ltf_refs': plan.get('ltf_refs', []),
        'python_validation_notes': notes, 'risk_flags': risk_flags, 'market_closed': market_closed,
        'quality_warnings': signal_quality_warnings({
            **plan, 'python_score': plan.get('score'), 'score': score
        }, bias),
        'regime': (regime or {}).get('regime'), 'atr': atr_h1, 'live_price': live_price,
        'dxy_summary': dxy.get('detail'), 'ai_used': ai_used,
        'volume_analysis': ((snaps.get('H1') or {}).get('micro') or {}).get('volume_analysis') or {},
        'volume_analysis_by_tf': volume_analysis_by_tf,
        'volume_confirmation': plan.get('volume_confirmation') or {},
        'liquidity_context': summarize_liquidity_context(snaps, levels, live_price),
        'microstructure_read': (ai.get('microstructure_read') if ai_used and ai.get('microstructure_read') else
                                'VWAP {} | RVOL {} | momentum {} | last candle {}'.format(
                                    *[(snaps.get('_micro_m10') or {}).get(k, 'n/a') for k in ('price_vs_vwap', 'rvol', 'momentum')],
                                    ((snaps.get('_candles_m10') or [{}])[-1] or {}).get('pattern', 'n/a'))),
        'visual_levels': (ai.get('visual_levels') if ai_used else 'unavailable'),
        'next_level_watch': (ai.get('next_level_watch') if ai_used and ai.get('next_level_watch') else
                             f"Beyond TP2 the next liquidity to watch is the {'H4 range high' if plan['direction'] == 'BUY' else 'H4 range low'} at "
                             f"{_fmt((snaps.get('H4') or snaps.get('H1'))['range']['high' if plan['direction'] == 'BUY' else 'low'], cfg)}."),
        'htf_bias_basis': (ai.get('htf_bias_basis') if ai_used else None), 'ltf_entry_basis': (ai.get('ltf_entry_basis') if ai_used else None),
        'market_phase': (ai.get('market_phase') if ai_used else (plan.get('phase') or (regime or {}).get('regime', 'mixed').lower())),
        'engine_phase': plan.get('phase'), 'setup_type': plan.get('setup_type'),
        'phase_context': plan.get('phase_context') or {}, 'market_phase_detail': plan.get('market_phase_detail') or {},
        'trap_risk': plan.get('trap_risk'), 'trap_score': plan.get('trap_score'), 'trap_flags': plan.get('trap_flags') or [],
        'mtf_harmonisation': plan.get('mtf_harmonisation') or {}, 'dol': plan.get('dol'),
        'trigger_level': plan.get('trigger_level'), 'sweep_extreme': plan.get('sweep_extreme'),
        'mtf_alignment': (ai.get('mtf_alignment') if ai_used else None),
        'expansion_reversal_read': (ai.get('expansion_reversal_read') if ai_used else None),
        'ai_phase_agreement': (ai.get('phase_agreement') if ai_used else None),
        'ai_order_type_agreement': (ai.get('order_type_agreement') if ai_used else None),
        'ai_trap_risk': (ai.get('trap_risk') if ai_used else None),
        'ai_dol_read': (ai.get('dol_read') if ai_used else None),
        'ai_missing_confirmations': ((ai.get('missing_confirmations') or []) if ai_used else []),
        'model_used': (ai.get('model_used') if ai_used else 'Python structure engine (AI auditor unavailable)'),
        'api_status': (ai.get('api_status') if ai_used else 'ENGINE_ONLY'),
        'total_tokens': (ai.get('total_tokens', 0) if ai else 0), 'prompt_tokens': (ai.get('prompt_tokens', 0) if ai else 0),
        'completion_tokens': (ai.get('completion_tokens', 0) if ai else 0),
        'model_attempts': (ai.get('model_attempts') if ai else None),
        'market_state': 'continuation' if bias['aligned'] else 'coiling',
    }
    if ai and not ai_used:
        result['groq_failure'] = ai.get('rejection_reason')
        result['groq_api_status'] = ai.get('api_status')
    return result

def build_wait_result(symbol, direction, price, audit, bias, snaps, levels, market_data, market_closed):
    """Return watch-only zones when no valid structural limit plan is available."""
    candidates = build_entry_watchlist(None, audit, direction, get_pair_config(symbol))
    return {
        'symbol': symbol, 'signal': 'WAIT', 'bias': bias.get('word'),
        'confluence_score': 0, 'confidence': confidence_for(0), 'grade': grade_for(0),
        'reasoning': 'No valid H1/H4 structural entry zone currently supports an executable limit setup. Do not substitute an ATR-only price; monitor the listed zones and liquidity levels for a confirmed reaction.',
        'python_reasoning': 'No valid H1/H4 structural entry zone currently supports an executable limit setup.',
        'no_trade_reason': 'No valid higher-timeframe structural zone is available at an acceptable distance with a valid structural stop and target.',
        'live_price': price, 'entry_candidates': candidates,
        'candidates': audit[:6], 'levels_source': 'NONE',
        'htf_bias': bias, 'volume_confirmation': {},
        'liquidity_context': summarize_liquidity_context(snaps, levels, price),
        'market_data': dict(market_data), 'market_closed': market_closed,
        'phase_context': ((audit[0].get('phase_context') if audit else None) or {}),
        'engine_phase': ((audit[0].get('phase_context') or {}).get('phase') if audit else None),
        'plan_state': 'WAIT', 'plan_status': 'NO_SETUP',
        'model_used': 'Python structure engine (no executable plan)',
        'api_status': 'ENGINE_ONLY', 'ai_used': False,
        'quality_warnings': ['No structural setup passed plan validation'],
        'risk_flags': [], 'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

def analyze_symbol_premium(symbol, all_data, image_b64=None, image_mime_type='image/png', force_new=False, use_ai=True):
    try:
        state = load_state()
        data = all_data.get(symbol, {}) or {}
        m10 = data.get('M10', pd.DataFrame())
        yf_symbol = YFINANCE_MAP.get(symbol, symbol)
        live_snapshot = get_live_market_snapshot(symbol, yf_symbol, fallback_df=m10)
        if m10 is None or m10.empty:
            return {"error": f"Failed to fetch market data for {symbol}. The data source may be rate-limiting your IP. Wait a few minutes and try again."}
        refreshed = refresh_symbol_data_if_stale(symbol, yf_symbol, live_snapshot, data)
        if refreshed is not data:
            data = refreshed
            all_data[symbol] = data
            m10 = data.get('M10', pd.DataFrame())
            if m10 is None or m10.empty:
                return {"error": f"Fresh market data was unavailable for {symbol}. Please try again."}
        current_price = float(live_snapshot.get('price') or m10['Close'].iloc[-1])
        if symbol == 'XAUUSD' and not live_snapshot.get('is_live_quote'):
            age = live_snapshot.get('freshness_age_seconds', live_snapshot.get('quote_age_seconds'))
            age_text = live_snapshot.get('freshness_warning') or (
                f"latest source update is {age}s old" if age is not None else "a fresh quote could not be verified"
            )
            return {"error": f"XAUUSD analysis paused: {age_text}. The app will not issue a plan from an unverified/stale gold quote. Try again shortly."}
        data = align_candle_frames_to_spot_reference(data, live_snapshot)
        all_data[symbol] = data
        m10 = data.get('M10', pd.DataFrame())
        cfg = get_pair_config(symbol)
        market_closed = detect_market_closed(symbol, m10)

        # ── 1. Structural snapshots (CLOSED candles only) ────────────────────────────
        h1_raw = data.get('H1', pd.DataFrame())
        h4_raw = ensure_h4(h1_raw, data.get('H4', pd.DataFrame()))
        m5_closed = closed_candles(data.get('M5', pd.DataFrame()))
        m10_closed = closed_candles(m10)
        # V4 STABILITY: H4/H1 structure is cached per closed-H1-candle epoch. Re-running
        # minutes later (same closed H1 candle) reuses the identical HTF snapshots, so
        # bias inputs and ranked HTF zones cannot reshuffle on live-price wiggles alone.
        # LTF snapshots are always rebuilt (M15 triggers must stay fresh). The XAUUSD
        # spot-basis adjustment is part of the key so basis-shifted candles never reuse
        # snapshots computed on a different basis.
        _basis_key = round(float(live_snapshot.get('analysis_candle_basis_adjustment') or 0.0), 5)
        _h1_closed_ep = closed_candles(h1_raw)
        _epoch_key = (symbol, str(_h1_closed_ep.index[-1]) if _h1_closed_ep is not None and len(_h1_closed_ep) else 'none', _basis_key)
        _epoch_cache = st.session_state.setdefault('structure_epoch_cache', {})
        _cached_htf = _epoch_cache.get(_epoch_key) or {}
        snaps = {
            'H4': _cached_htf.get('H4') or analyze_structure(h4_raw, 'H4', left=2, right=2, leg_atr=1.0, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
            'H1': _cached_htf.get('H1') or analyze_structure(h1_raw, 'H1', left=3, right=3, leg_atr=1.0, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
            'M30': analyze_structure(data.get('M30'), 'M30', left=3, right=3, leg_atr=0.8, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
            'M15': analyze_structure(data.get('M15'), 'M15', left=3, right=3, leg_atr=0.8, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
            'M10': analyze_structure(m10_closed, 'M10', left=3, right=3, leg_atr=0.7, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
            'M5': analyze_structure(m5_closed, 'M5', left=3, right=3, leg_atr=0.6, ob_disp_atr=cfg['ob_disp_atr'], fvg_min_atr=cfg['fvg_min_atr'], liq_tol_atr=cfg['liq_tol_atr']),
        }
        if snaps.get('H4') and snaps.get('H1'):
            _epoch_cache[_epoch_key] = {'H4': snaps['H4'], 'H1': snaps['H1']}
            while len(_epoch_cache) > STRUCTURE_EPOCH_CACHE_MAX:
                _epoch_cache.pop(next(iter(_epoch_cache)), None)
        snaps['_micro_m10'] = calculate_microstructure(m10_closed)
        snaps['_candles_m10'] = classify_candles(m10_closed)
        volume_frames = {}
        trade_flow = data.get('TRADE_FLOW', pd.DataFrame(columns=['signed_amount', 'price']))
        frame_data = (
            ('M5', data.get('M5')), ('M10', m10_closed), ('M15', data.get('M15')),
            ('M30', data.get('M30')), ('H1', h1_raw), ('H4', h4_raw),
        )
        for label, raw_frame in frame_data:
            if raw_frame is None or raw_frame.empty:
                continue
            structural_snap = snaps.get(label)
            closed_frame = structural_snap['df'] if structural_snap and structural_snap.get('df') is not None else closed_candles(raw_frame)
            micro = (structural_snap or {}).get('micro') or calculate_microstructure(closed_frame)
            metrics = dict(micro.get('volume_analysis') or {})
            metrics['trade_delta'] = calculate_trade_delta_analysis(trade_flow, closed_frame)
            micro = {**micro, 'volume_analysis': metrics}
            volume_frames[label] = {
                'df': closed_frame,
                'micro': micro,
                'trade_flow': trade_flow,
                'instrument': raw_frame.attrs.get('market_data_instrument') or _market_instrument_label(
                    symbol, raw_frame.attrs.get('market_data_provider', 'unknown')
                ),
            }
        snaps['_micro_m10'] = (volume_frames.get('M10') or {}).get('micro') or snaps['_micro_m10']
        snaps['_volume_frames'] = volume_frames
        if not snaps['H1']:
            return {"error": f"Not enough closed H1 history for {symbol} to build a reliable higher-timeframe structure. Try again shortly."}
        atr_h1 = snaps['H1']['atr']
        levels = prior_period_levels(h1_raw)
        try:
            levels.update(session_range_levels(data.get('M15') or m10))
        except Exception:
            pass
        dxy = compute_dxy_context(all_data)
        regime = classify_market_regime(snaps['H1']['df'])

        # ── 2. Manage any existing plan BEFORE deciding anything new ─────────────────
        events = []
        existing = state['plans'].get(symbol)
        if existing and existing.get('status') in LIVE_PLAN_STATUSES:
            lifecycle_m10 = m10
            if symbol == 'XAUUSD':
                locked_market = ((existing.get('result') or {}).get('market_data') or {})
                locked_basis = locked_market.get('analysis_candle_basis_adjustment')
                current_basis = live_snapshot.get('analysis_candle_basis_adjustment')
                if locked_basis is not None and current_basis is not None:
                    basis_delta = float(locked_basis) - float(current_basis)
                    if basis_delta:
                        lifecycle_m10 = m10.copy()
                        for column in ('Open', 'High', 'Low', 'Close'):
                            if column in lifecycle_m10:
                                lifecycle_m10[column] = pd.to_numeric(
                                    lifecycle_m10[column], errors='coerce'
                                ) + basis_delta
            events += evaluate_plan_lifecycle(existing, lifecycle_m10, live_price=current_price)
            invalidation = pending_plan_invalidation_reason(existing, h1_raw)
            if invalidation:
                existing['cancel_reason'] = invalidation
                _close_plan(existing, 'CANCELLED', utc_now().isoformat(), events)
        if events and existing:
            push_plan_events(symbol, existing, events)

        # ── 3. HTF bias (H4 + H1 only, persistent hysteresis) ────────────────────────
        bias = resolve_htf_bias(symbol, snaps, dxy, persist=True)
        direction = bias['direction']
        dxy_rel = dxy_relation(symbol, direction, dxy)

        live_existing = existing if (existing and existing.get('status') in LIVE_PLAN_STATUSES) else None
        confirmed_bias_flip = any(
            note.startswith('BIAS FLIPPED') for note in bias.get('notes', [])
        )
        plan_state = existing_plan_action(
            live_existing, direction, force_new, bias_flip_confirmed=confirmed_bias_flip
        )
        if live_existing and plan_state == 'NEW':
            if force_new:
                live_existing['cancel_reason'] = 'manual "force fresh plan" override'
                _close_plan(live_existing, 'CANCELLED', utc_now().isoformat(), [], ledger=False)
            else:
                live_existing['cancel_reason'] = f"HTF bias flipped to {direction} ({bias['score']:+.0f})"
                ev = []
                _close_plan(live_existing, 'CANCELLED', utc_now().isoformat(), ev)
                push_plan_events(symbol, live_existing, ev)
            live_existing = None

        def _reuse_result(label):
            result = dict(live_existing.get('result') or {})
            result['plan_state'] = label
            result['plan_status'] = live_existing['status']
            result['live_price'] = current_price
            result['market_data'] = dict(live_snapshot)
            result['htf_bias'] = bias
            result['analyzed_at_live'] = utc_now().isoformat()
            result['expiry_hours'] = None
            result['order_expiry'] = 'until the entry zone is invalidated or an opposing HTF bias flip is confirmed'
            result['order_description'] = (
                f"{live_existing['direction']} {live_existing.get('order_type', 'LIMIT')} {_fmt(live_existing['entry'], cfg)} | "
                f"SL {_fmt(live_existing['stop_loss'], cfg)} | "
                f"TP1 {_fmt((live_existing.get('take_profit') or [None])[0], cfg)} | "
                f"valid until structural invalidation."
            )
            result['gap_to_entry'] = round(abs(current_price - float(live_existing['entry'])), cfg['digits'])
            result['liquidity_context'] = summarize_liquidity_context(snaps, levels, current_price)
            locked_zone = result.get('zone') or live_existing.get('zone') or {}
            if locked_zone.get('bottom') is not None and locked_zone.get('top') is not None:
                result['selection_volume_confirmation'] = result.get('volume_confirmation') or {}
                volume_zone = dict(locked_zone)
                volume_zone['entry'] = float(live_existing['entry'])
                _, _, result['volume_confirmation'] = score_multi_timeframe_volume_zone(
                    snaps.get('_volume_frames') or {}, volume_zone, live_existing['direction'], atr_h1)
                result['entry_candidates'] = build_entry_watchlist({
                    'source': result.get('levels_source', 'HTF_STRUCTURE'),
                    'entry': live_existing['entry'],
                    'zone': locked_zone,
                    'volume_confirmation': result['volume_confirmation'],
                }, result.get('candidates'), live_existing['direction'], cfg)
                result['volume_analysis_by_tf'] = {}
                for timeframe, frame in (snaps.get('_volume_frames') or {}).items():
                    micro = frame.get('micro') or {}
                    metrics = micro.get('volume_analysis') or {}
                    trade_delta = metrics.get('trade_delta') or {}
                    if metrics.get('available') or trade_delta.get('available'):
                        zone_metrics = (result['volume_confirmation'].get('timeframes') or {}).get(timeframe, {})
                        result['volume_analysis_by_tf'][timeframe] = {
                            **metrics, 'vwap': micro.get('vwap'), 'instrument': frame.get('instrument', 'unknown'),
                            'price_vs_vwap': micro.get('price_vs_vwap'), 'zone': zone_metrics
                        }
                result['volume_analysis'] = ((snaps.get('H1') or {}).get('micro') or {}).get('volume_analysis') or {}
                result['volume_context_is_advisory'] = True
            result['quality_warnings'] = signal_quality_warnings({
                'source': result.get('levels_source'),
                'score': result.get('confluence_score') or live_existing.get('score', 0),
                'python_score': result.get('python_score') or result.get('confluence_score') or live_existing.get('score', 0),
                'tp1_structural': result.get('tp1_structural'),
                'volume_confirmation': result.get('volume_confirmation'),
            }, bias)
            if label == 'REUSED' and live_existing.get('direction') != direction:
                result.setdefault('python_validation_notes', [])
                result['python_validation_notes'].append(
                    f"Pending {live_existing['direction']} setup remains locked; current raw HTF read is {direction}, "
                    "but the bias engine has not confirmed a flip."
                )
            if label == 'OPEN_TRADE_CONFLICT':
                result.setdefault('python_validation_notes', [])
                msg = f"HTF bias is now {direction} but the {live_existing['direction']} trade is already FILLED and open — manage it (SL/TP unchanged). A new plan will be built after it closes."
                if msg not in result['python_validation_notes']:
                    result['python_validation_notes'].append(msg)
                if not live_existing.get('flip_warned'):
                    live_existing['flip_warned'] = True
                    add_notification('warning', f"⚠️ {symbol}: {msg}", symbol=symbol)
                    if st.session_state.get('notify_plan_events', True):
                        send_telegram_message(f"⚠️ <b>DER-AI</b>\n{_escape_telegram_html(symbol)}: {_escape_telegram_html(msg)}")
            result['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            result['events'] = events
            save_state()
            return result

        if plan_state in ('REUSED', 'OPEN_TRADE_CONFLICT'):
            return _reuse_result(plan_state)

        # ── 4. Build the best HTF-anchored limit plan ────────────────────────────────
        plan, audit = select_best_plan_v4(direction, current_price, snaps, levels, atr_h1, cfg, bias, dxy_rel, regime)
        if plan is None:
            result = build_wait_result(symbol, direction, current_price, audit, bias, snaps, levels, live_snapshot, market_closed)
            result['events'] = events
            if not save_state():
                return {'error': 'The analysis found no structural setup, but updated plan state could not be saved.'}
            return result

        # ── 5. AI auditor (cannot change direction/levels) ───────────────────────────
        ai = None
        if use_ai and get_secret('GROQ_API_KEY', '').strip():
            prompt_text = build_ai_audit_prompt_v4(symbol, plan, bias, audit, snaps, cfg, current_price, dxy, dxy_rel, levels)
            ai = call_groq(prompt_text, [], estimated_tokens=estimate_analysis_tokens(prompt_text, []), image_b64=image_b64, image_mime_type=image_mime_type)
            st.session_state.last_model_attempts[symbol] = ai.get('model_attempts', [])
        post = get_live_market_snapshot(symbol, yf_symbol, fallback_df=m10)
        if symbol == 'XAUUSD' and not post.get('is_live_quote'):
            age = post.get('freshness_age_seconds', post.get('quote_age_seconds'))
            age_text = post.get('freshness_warning') or (
                f"latest source update is {age}s old" if age is not None else "a fresh quote could not be verified"
            )
            return {"error": f"XAUUSD analysis paused: {age_text} after analysis. No plan was published; please run it again when the feed is current."}
        if post.get('price'):
            if live_snapshot.get('analysis_candle_basis_adjustment') is not None:
                analysis_basis = live_snapshot['analysis_candle_basis_adjustment']
                post['analysis_candle_basis_adjustment'] = analysis_basis
                if live_snapshot.get('provider') == 'gold_api' and post.get('provider') == 'bitfinex':
                    post['price'] = float(post['price']) + analysis_basis
                    post['provider'] = 'gold_api_basis_estimate'
                    post['instrument'] = 'Bitfinex XAUT/USD last trade shifted by the initial Gold-API spot basis (estimate)'
                    post['source'] = f"{post.get('source', 'bitfinex_quote')}_spot_basis_estimate"
                    post['candle_basis_adjustment'] = analysis_basis
                    post['basis_estimated_fallback'] = True
                    post['daily_range_basis'] = 'Bitfinex XAUT/USD range shifted by the initial spot basis (estimate)'
                if post.get('provider') == 'gold_api_basis_estimate':
                    if post.get('venue_daily_high') is not None:
                        post['daily_high'] = post['venue_daily_high'] + analysis_basis
                    elif post.get('daily_high') is not None:
                        post['daily_high'] += analysis_basis
                    if post.get('venue_daily_low') is not None:
                        post['daily_low'] = post['venue_daily_low'] + analysis_basis
                    elif post.get('daily_low') is not None:
                        post['daily_low'] += analysis_basis
                else:
                    if post.get('venue_daily_high') is not None:
                        post['daily_high'] = post['venue_daily_high'] + analysis_basis
                    if post.get('venue_daily_low') is not None:
                        post['daily_low'] = post['venue_daily_low'] + analysis_basis
            elif live_snapshot.get('provider') == 'bitfinex' and post.get('provider') == 'gold_api':
                spot_basis = post.get('candle_basis_adjustment')
                if spot_basis is not None:
                    post['price'] = float(post['price']) - spot_basis
                    post['provider'] = 'bitfinex_basis_estimate'
                    post['instrument'] = 'Gold-API XAU/USD spot converted to Bitfinex XAUT/USD candle basis (estimate)'
                    post['source'] = f"{post.get('source', 'gold_api_quote')}_bitfinex_basis_estimate"
                    post['analysis_candle_basis_adjustment'] = 0.0
                    post['basis_estimated_fallback'] = True
                    post['daily_high'] = post.get('venue_daily_high')
                    post['daily_low'] = post.get('venue_daily_low')
                    post['daily_range_basis'] = 'Bitfinex XAUT/USD venue range'
            if post.get('price') and post.get('last_candle_close'):
                post['candle_price_difference_pct'] = round(
                    (float(post['price']) - float(post['last_candle_close']))
                    / float(post['last_candle_close']) * 100.0,
                    4,
                )
            live_snapshot = post
            new_price = float(post['price'])
            if new_price != current_price:
                previous_price = current_price
                current_price = new_price
                plan, audit = select_best_plan_v4(direction, current_price, snaps, levels, atr_h1, cfg, bias, dxy_rel=dxy_rel, regime=regime)
                if plan is None:
                    result = build_wait_result(symbol, direction, current_price, audit, bias, snaps, levels, live_snapshot, market_closed)
                    result['events'] = events
                    if not save_state():
                        return {'error': 'The final quote left no valid structural setup, and updated plan state could not be saved.'}
                    return result
                plan.setdefault('notes', []).append(
                    f"Rebuilt using the final live quote after price moved from {_fmt(previous_price, cfg)} to {_fmt(new_price, cfg)}."
                )
                ai = None
        result = _finalize_result(symbol, plan, bias, audit, cfg, current_price, ai, dxy, dxy_rel, snaps, levels, regime, market_closed, atr_h1)
        result['market_data'] = dict(live_snapshot)
        result['quality_warnings'] = signal_quality_warnings({
            **plan, 'python_score': plan.get('score'), 'score': result['confluence_score']
        }, bias)
        result['plan_state'] = 'NEW'
        result['plan_status'] = 'FILLED' if plan.get('order_type') == 'MARKET' else 'PENDING'
        result['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        result['events'] = events

        ok, reason = validate_signal_math(result, pair_config=cfg)
        if not ok:
            result['python_validation_notes'].append(f"Math check: {reason}")

        # ── 6. Lock the plan ─────────────────────────────────────────────────────────
        lock_result = to_jsonable({k: v for k, v in result.items() if k not in ('events', 'model_attempts')})
        state['plans'][symbol] = {
            'plan_id': uuid.uuid4().hex[:8], 'symbol': symbol, 'direction': direction,
            'order_type': plan.get('order_type', 'LIMIT'), 'phase': plan.get('phase'),
            'status': ('FILLED' if plan.get('order_type') == 'MARKET' else 'PENDING'),
            'created_at': utc_now().isoformat(), 'entry': plan['entry'], 'stop_loss': plan['stop_loss'],
            'take_profit': plan['take_profit'], 'rr_ratio': plan['rr_ratio'], 'expiry_hours': cfg['plan_expiry_hours'],
            'score': result['confluence_score'], 'grade': result['grade'], 'zone': to_jsonable(plan['zone']),
            'sent': False, 'result': lock_result,
        }
        if state['plans'][symbol].get('status') == 'FILLED':
            state['plans'][symbol]['filled_at'] = state['plans'][symbol].get('created_at')
        if not save_state():
            return {
                'error': 'The setup was calculated but could not be saved as a persistent plan lock. No signal was published; check the app state-file permissions and retry.'
            }
        return result
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e), "api_status": "PYTHON_EXCEPTION"}

def should_send_to_telegram(result):
    if result.get('plan_state') not in ('NEW', 'REPLANNED'):
        return False, 'existing plan unchanged - no new signal to push'
    if result.get('market_closed'):
        return False, 'market appears closed - plan stored but not pushed'
    if result.get('signal') not in ('BUY', 'SELL'):
        return False, 'no directional plan is available'
    blockers = []
    python_score = int(result.get('python_score') or 0)
    final_score = int(result.get('confluence_score') or 0)
    if min(python_score, final_score) < MINIMUM_CONFLUENCE_SCORE:
        blockers.append(f"score below {MINIMUM_CONFLUENCE_SCORE}/100")
    bias = result.get('htf_bias') or {}
    if not bias.get('aligned') or bias.get('low_conviction'):
        blockers.append('H4/H1 bias is not firmly aligned')
    if result.get('levels_source') != 'HTF_STRUCTURE':
        blockers.append('no ranked higher-timeframe entry zone')
    if not result.get('tp1_structural'):
        blockers.append('TP1 is not a structural target')
    volume = result.get('volume_confirmation') or {}
    aligned = int(volume.get('aligned_timeframes') or 0)
    opposing = int(volume.get('opposing_timeframes') or 0)
    if int(volume.get('unique_source_intervals') or 0) < MINIMUM_ALIGNED_VOLUME_INTERVALS:
        blockers.append('insufficient distinct volume intervals')
    if aligned < MINIMUM_ALIGNED_VOLUME_INTERVALS or opposing >= aligned:
        blockers.append('volume proxy does not confirm the direction across independent intervals')
    if blockers:
        return False, 'high-conviction gate: ' + '; '.join(blockers)
    if str(result.get('trap_risk') or '').upper() == 'HIGH':
        return False, 'high-conviction gate: HIGH trap risk (not auto-sent; review manually only)'
    valid, reason = validate_signal_math(result, pair_config=get_pair_config(result.get('symbol', 'XAUUSD')))
    if not valid:
        return False, f"plan failed the execution-math check: {reason}"
    return True, ''

# =============================================================================
# ── V3 CORE: CHART ──────────────────────────────────────────────────────────
# =============================================================================
def plot_plan_chart(h1_df, result, bars=110):
    d = closed_candles(h1_df)
    if d is None or d.empty:
        return None
    d = d.tail(bars)
    fig, (ax, volume_ax) = plt.subplots(2, 1, figsize=(10, 5.7), sharex=True,
                                       gridspec_kw={'height_ratios': [4, 1]})
    o, h, l, c = (d[k].to_numpy(dtype=float) for k in ('Open', 'High', 'Low', 'Close'))
    span = max(float(h.max() - l.min()), 1e-9)
    for i in range(len(d)):
        color = '#10b981' if c[i] >= o[i] else '#ef4444'
        ax.vlines(i, l[i], h[i], color=color, linewidth=0.8)
        ax.add_patch(Rectangle((i - 0.3, min(o[i], c[i])), 0.6, max(abs(c[i] - o[i]), span * 0.0008), color=color))
    ranges = h - l
    pressure_proxy = np.divide(2 * (c - l), ranges, out=np.sign(c - o), where=ranges > 0) - np.where(ranges > 0, 1.0, 0.0)
    volume = pd.to_numeric(d.get('Volume', pd.Series(0.0, index=d.index)), errors='coerce').fillna(0).to_numpy(dtype=float)
    signed_volume_proxy = volume * np.clip(pressure_proxy, -1.0, 1.0)
    proxy_colors = ['#10b981' if value >= 0 else '#ef4444' for value in signed_volume_proxy]
    volume_ax.bar(np.arange(len(d)), signed_volume_proxy, color=proxy_colors, width=0.65, alpha=0.8)
    volume_ax.axhline(0, color='#6b7280', linewidth=0.7)
    volume_ax.set_ylabel('Net vol.\nproxy', fontsize=8)
    volume_ax.grid(axis='y', alpha=0.15)
    volume_ax.tick_params(axis='y', labelsize=7)
    volume_metrics = calculate_volume_analysis(d)
    profile = volume_metrics.get('profile') or {}
    profile_lines = [
        ('POC', profile.get('poc'), '#fbbf24', '-.'),
        ('VAL', profile.get('val'), '#a78bfa', ':'),
        ('VAH', profile.get('vah'), '#a78bfa', ':'),
    ]
    for name, value, color, style in profile_lines:
        if value is not None:
            ax.axhline(float(value), color=color, linestyle=style, linewidth=0.9, alpha=0.9)
            ax.text(len(d) + 0.5, float(value), f' {name}', color=color, fontsize=7, va='center')
    zone = result.get('zone') or {}
    if zone.get('top') is not None:
        ax.axhspan(zone['bottom'], zone['top'], color='#3b82f6', alpha=0.18, label='HTF entry zone')
    tps = result.get('take_profit') or []
    lines = [('Entry', result.get('entry'), '#2563eb', '-'), ('SL', result.get('stop_loss'), '#dc2626', '--')]
    if tps:
        lines.append(('TP1', tps[0], '#059669', '--'))
        if len(tps) > 1:
            lines.append(('TP2', tps[1], '#34d399', ':'))
    lines.append(('Live', result.get('live_price'), '#6b7280', ':'))
    lo_v, hi_v = float(l.min()), float(h.max())
    for name, val, color, style in lines:
        if val is None:
            continue
        val = float(val)
        if name == 'TP2' and (val > hi_v + span * 0.25 or val < lo_v - span * 0.25):
            continue
        ax.axhline(val, color=color, linestyle=style, linewidth=1.1)
        ax.text(len(d) + 0.5, val, f" {name} {val:,.5g}", color=color, fontsize=8, va='center')
        lo_v, hi_v = min(lo_v, val), max(hi_v, val)
    pad = (hi_v - lo_v) * 0.06
    ax.set_ylim(lo_v - pad, hi_v + pad)
    ax.set_xlim(-1, len(d) + 14)
    ax.set_title(f"{result.get('symbol', '')} H1 — {result.get('signal')} {result.get('order_type', 'LIMIT')} plan", fontsize=10)
    ax.grid(alpha=0.15)
    ax.set_xticks([])
    volume_ax.set_xlim(-1, len(d) + 14)
    volume_ax.set_xticks([])
    fig.text(0.99, 0.015, 'Volume pressure is an OHLCV close-location proxy, not bid/ask delta.',
             ha='right', fontsize=7, color='#6b7280')
    fig.tight_layout()
    return fig


# ── UI Layout ──────────────────────────────────────────────────────────────
st.title("📊 Der-AI | Institutional Market Analysis")
st.markdown("**Top-down structure engine | HTF bias with hysteresis | Plan lock | SMC | DXY | AI risk auditor**")

STATE_LABELS = {
    'NEW': '🆕 New plan',
    'REPLANNED': '🔄 Upgraded plan (replaced an unsent low-conviction one)',
    'REUSED': '🔒 Existing plan still valid — locked, no new signal',
    'OPEN_TRADE_CONFLICT': '⚠️ Open trade in progress — HTF bias has since changed',
}

def render_market_data_provenance(result, cfg):
    market_data = result.get('market_data') or {}
    if not market_data:
        return
    details = [
        f"Feed: {market_data.get('instrument', market_data.get('provider', 'unknown'))}",
        f"quote: {market_data.get('source', 'unknown')}",
    ]
    quote_time = market_data.get('quote_time')
    if quote_time:
        details.append(
            f"quote timestamp {str(quote_time)[:19].replace('T', ' ')} UTC"
            + (f" ({market_data['quote_age_seconds']}s old)" if market_data.get('quote_age_seconds') is not None else '')
        )
    else:
        fetched_at = str(market_data.get('fetched_at') or '')
        details.append(
            f"provider quote timestamp unavailable; fetched {fetched_at[:19].replace('T', ' ')} UTC"
            if fetched_at else 'provider quote timestamp unavailable'
        )
    if market_data.get('daily_high') is not None and market_data.get('daily_low') is not None:
        details.append(
            f"{market_data.get('daily_range_basis', 'daily range')} "
            f"{_fmt(market_data['daily_low'], cfg)}–{_fmt(market_data['daily_high'], cfg)}"
        )
    if market_data.get('last_candle_close') is not None:
        candle_time = str(market_data.get('last_candle_time') or '')
        details.append(
            f"latest M10 close {_fmt(market_data['last_candle_close'], cfg)}"
            + (f" at {candle_time[:19].replace('T', ' ')} UTC" if candle_time else '')
        )
        difference = market_data.get('candle_price_difference_pct')
        if difference is not None:
            details.append(f"quote vs M10 close {difference:+.4f}%")
    reference = market_data.get('reference_quote')
    if reference:
        reference_time = str(reference.get('quote_time') or '')
        details.append(
            f"independent {reference.get('instrument')} reference {_fmt(reference.get('price'), cfg)}"
            + (f" at {reference_time[:19].replace('T', ' ')} UTC" if reference_time else '')
            + f"; primary/reference difference {market_data.get('reference_difference_pct', 'n/a')}%"
        )
    if market_data.get('provider') in ('gold_api', 'gold_api_basis_estimate'):
        basis = market_data.get('analysis_candle_basis_adjustment')
        details.append(
            f"Bitfinex XAUT/USD candles shifted by {_fmt(basis, cfg) if basis is not None else 'n/a'} "
            "to match the Gold-API spot reference"
        )
        if market_data.get('basis_estimated_fallback'):
            details[-1] += "; final live quote is a Bitfinex trade on that estimated spot basis"
    elif market_data.get('provider') == 'bitfinex_basis_estimate':
        details.append(
            f"Gold-API spot quote shifted by {_fmt(market_data.get('candle_basis_adjustment'), cfg)} "
            "to match unshifted Bitfinex XAUT/USD candles"
        )
    st.caption(' · '.join(details))
    if market_data.get('source') == 'candle_close_fallback':
        st.warning('Live quote unavailable; the displayed reference price is the latest candle close.')
    elif market_data.get('provider') == 'yahoo' and not market_data.get('is_live_quote'):
        st.warning('The latest Yahoo quote/candle is more than five minutes old; check your broker before execution.')
    if result.get('symbol') == 'XAUUSD':
        if market_data.get('basis_alignment_warning'):
            st.warning(market_data['basis_alignment_warning'])
        if market_data.get('provider') == 'gold_api_basis_estimate':
            st.info("The final XAUUSD price is a fresh Bitfinex XAUT/USD trade shifted by the Gold-API spot basis measured at analysis start. This is an estimate, not a direct broker spot/CFD quote.")
        elif market_data.get('provider') == 'bitfinex_basis_estimate':
            st.info("The final XAUUSD price is a fresh Gold-API spot quote converted to the unshifted Bitfinex XAUT/USD candle basis. This is an estimate, not a direct broker spot/CFD quote.")
        else:
            st.info("XAUUSD uses keyless public feeds. The live reference is Gold-API XAU/USD; its candle history comes from Bitfinex XAUT/USD and is shifted only when a recent Bitfinex trade verifies the spot basis. Otherwise, candles remain unadjusted. This is not an exact spot-candle conversion and can differ from your broker's XAUUSD spot/CFD chart. Yahoo GC=F is a separate COMEX-futures cross-check.")

def render_liquidity_context(result, cfg):
    liquidity = result.get('liquidity_context') or {}
    with st.expander('🧲 Liquidity pools & sweeps'):
        sweeps = liquidity.get('recent_sweeps') or []
        if sweeps:
            st.write('**Recent sweeps:**')
            st.dataframe(pd.DataFrame([{
                'TF': item['timeframe'], 'Liquidity': item['side'],
                'Level': _fmt(item['level'], cfg), 'Time': str(item.get('time') or 'n/a'),
                'Close reclaimed level': 'Yes' if item.get('reclaimed') else 'No',
            } for item in sweeps]), hide_index=True, use_container_width=True)
        else:
            st.caption('No confirmed pivot sweeps were identified in the available closed H1/H4 candles.')
        pools_above = liquidity.get('potential_above') or []
        pools_below = liquidity.get('potential_below') or []
        pool_rows = [
            {'Side': side, 'Pool': item['kind'], 'TF': item['timeframe'],
             'Level': _fmt(item['level'], cfg), 'Distance': _fmt(item['distance'], cfg), 'Cluster count': item['count']}
            for side, pools in (('Buy-side (above)', pools_above), ('Sell-side (below)', pools_below))
            for item in pools
        ]
        if pool_rows:
            st.write('**Potential liquidity targets (not confirmed resting orders):**')
            st.dataframe(pd.DataFrame(pool_rows), hide_index=True, use_container_width=True)
        else:
            st.caption('No unswept swing or equal-high/low pools were found beyond the current price.')
        st.caption("Candle volume and pressure are feed-specific estimates. Signed trade delta is shown only when the source provides timestamped, signed public trades; it remains venue-specific and is not consolidated market flow.")

def render_signal_card(symbol, result, all_data):
    cfg = get_pair_config(symbol)
    sig = result.get('signal')
    if sig == 'WAIT':
        st.markdown(f"### ⏸️ {symbol} — WAIT · Entry watchlist")
        render_market_data_provenance(result, get_pair_config(symbol))
        render_liquidity_context(result, cfg)
        st.info(f"**Trade filter:** {result.get('no_trade_reason', 'The candidate does not currently meet the high-confidence rules.')}")
        st.write(f"**Candidate score:** {result.get('confluence_score', 0)}/100 · **HTF bias:** {(result.get('htf_bias') or {}).get('word', 'n/a')} · **Volume evidence:** {(result.get('volume_confirmation') or {}).get('retest_assessment', 'n/a')}")
        entry_candidates = result.get('entry_candidates') or []
        if entry_candidates:
            st.caption("Watch-only levels, not executable signals. Wait for price action confirmation; OHLCV volume splits are estimates.")
            st.dataframe(pd.DataFrame([{
                'Side': item.get('direction'),
                'Zone': item.get('kind'),
                'TF': item.get('timeframe'),
                'Watch range': f"{_fmt(item.get('zone_bottom'), cfg)}–{_fmt(item.get('zone_top'), cfg)}",
                'Candidate entry': _fmt(item.get('entry'), cfg),
                'Volume proxy': item.get('volume_pressure', 'UNAVAILABLE'),
                'Net volume proxy %': item.get('net_volume_proxy_pct'),
                'Buy / sell proxy %': (
                    f"{item.get('buy_volume_proxy_pct')} / {item.get('sell_volume_proxy_pct')}"
                    if item.get('buy_volume_proxy_pct') is not None else 'n/a'
                ),
                'Aligned / opposing intervals': (
                    f"{item.get('aligned_intervals', 0)} / {item.get('opposing_intervals', 0)}"
                ),
                'Order': item.get('order_type', 'LIMIT'),
                'Status': item.get('candidate_status'),
            } for item in entry_candidates]), hide_index=True, use_container_width=True)
        else:
            st.warning("No candidate levels could be calculated from the available closed-candle data.")
        if result.get('risk_flags'):
            st.warning('⚠️ AI risk flags: ' + '; '.join(result['risk_flags']))
        st.caption("The app can identify candidate areas, but cannot know whether price will revisit them or verify institutional resting orders from candle volume.")
        return
    icon = '🟢' if sig == 'BUY' else '🔴'
    state = result.get('plan_state', 'NEW')
    st.markdown(f"### {icon} {symbol} — {sig} {result.get('order_type', 'LIMIT')} · {result.get('confidence', 'n/a')} confidence · Grade {result.get('grade', '-')} ({result.get('confluence_score', 0)}/100)")
    st.caption(f"{STATE_LABELS.get(state, state)} · plan status: {result.get('plan_status', 'PENDING')} · live price {_fmt(result.get('live_price'), cfg)}")
    render_market_data_provenance(result, cfg)
    if state == 'REUSED':
        if result.get('plan_status') == 'FILLED':
            st.info("The existing trade is still open. Its entry, stop, and targets remain locked; a fresh-plan override cannot replace an open trade.")
        else:
            st.info("This pending setup remains locked across analysis runs, even if it has not been sent. New candles or volume scores alone will not replace it; the lock ends when the setup resolves, its H1 zone is structurally invalidated, a confirmed HTF bias flip occurs, or you explicitly override it.")
    if result.get('market_closed'):
        st.warning("Market appears closed for this symbol — the plan is stored but won't be pushed to Telegram.")
    tps = result.get('take_profit') or [None, None]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Entry ({result.get('order_type', 'LIMIT')})", _fmt(result.get('entry'), cfg))
    c2.metric('Stop loss', _fmt(result.get('stop_loss'), cfg))
    c3.metric('TP1', _fmt(tps[0], cfg))
    c4.metric('TP2', _fmt(tps[1] if len(tps) > 1 else None, cfg))
    c5.metric('R:R (TP1)', result.get('rr_ratio', 'N/A'))
    bias = result.get('htf_bias') or {}
    if bias:
        st.write(f"**🧭 HTF bias:** {bias.get('word')} · score {bias.get('score', 0):+.0f} (H4 {bias.get('h4_score', 0):+.0f} / H1 {bias.get('h1_score', 0):+.0f}) · "
                 f"{'H4+H1 aligned' if bias.get('aligned') else 'H4/H1 not fully aligned'} · since {str(bias.get('since', ''))[:16].replace('T', ' ')} UTC")
    zone = result.get('zone') or {}
    if zone:
        conf = f" — confluence: {', '.join(zone['confluence'])}" if zone.get('confluence') else ''
        st.write(f"**📍 Entry zone:** {zone.get('kind')} {_fmt(zone.get('bottom'), cfg)}–{_fmt(zone.get('top'), cfg)}{conf}")
    _pc_ui = result.get('phase_context') or {}
    if result.get('engine_phase') or _pc_ui.get('phase'):
        _dol_ui = result.get('dol') or _pc_ui.get('dol') or {}
        st.write(
            f"**🧭 V4 phase:** {result.get('engine_phase') or _pc_ui.get('phase')} ({_pc_ui.get('setup_type', result.get('setup_type', ''))})"
            f" via **{result.get('order_type', 'LIMIT')}** · premium/discount: {_pc_ui.get('premium_discount', 'n/a')} (pos {_pc_ui.get('range_pos', 'n/a')})"
            f" · trap risk: **{result.get('trap_risk') or 'n/a'}** ({result.get('trap_score', 'n/a')}/100)"
            + (f" · draw on liquidity: {_dol_ui.get('kind', 'n/a')} {_fmt(_dol_ui.get('price'), cfg)}" if _dol_ui.get('price') is not None else '')
        )
        if result.get('trap_flags'):
            st.caption('Trap flags: ' + '; '.join(str(x) for x in result['trap_flags']))
        _harm_ui = result.get('mtf_harmonisation') or {}
        if _harm_ui.get('narrative'):
            st.caption(f"MTF harmonisation ({_harm_ui.get('score', 'n/a')}/100): {_harm_ui['narrative']}"
                       + (f" Conflicts: {'; '.join(_harm_ui.get('conflicts') or [])}" if _harm_ui.get('conflicts') else ''))
    if result.get('ai_phase_agreement') or result.get('ai_order_type_agreement'):
        st.caption(f"AI audit — phase: {result.get('ai_phase_agreement') or 'n/a'} | order type: {result.get('ai_order_type_agreement') or 'n/a'} | AI trap risk: {result.get('ai_trap_risk') or 'n/a'}")
    if result.get('ai_missing_confirmations'):
        st.caption('AI missing confirmations: ' + '; '.join(str(x) for x in result['ai_missing_confirmations']))
    render_liquidity_context(result, cfg)
    st.write(f"**Stop anchor:** {result.get('sl_anchor')} · **TP1:** {result.get('tp1_kind')} · **TP2:** {result.get('tp2_kind')}")
    if result.get('quality_warnings'):
        st.warning('⚠️ Setup quality: ' + '; '.join(result['quality_warnings']))
    st.write(f"**DXY correlation:** {result.get('dxy_correlation', 'N/A')} · **Regime (H1):** {result.get('regime', 'n/a')} · **Microstructure:** {result.get('microstructure_read', 'N/A')}")
    st.write(f"**AI market phase:** {result.get('market_phase', 'n/a')} · **Multi-timeframe read:** {result.get('mtf_alignment') or 'AI synthesis unavailable'}")
    if result.get('expansion_reversal_read'):
        st.caption(f"Expansion / reversal evidence: {result['expansion_reversal_read']}")
    with st.expander('📊 Volume profile & pressure evidence'):
        volume_by_tf = result.get('volume_analysis_by_tf') or {}
        confirmation = result.get('volume_confirmation') or {}
        selection_confirmation = result.get('selection_volume_confirmation') or {}
        if volume_by_tf:
            if result.get('volume_context_is_advisory'):
                st.caption('Volume context refreshed from current candles; the locked plan levels and original score are unchanged.')
                st.caption(
                    f"Volume evidence when this plan was selected: "
                    f"{(selection_confirmation.get('retest_assessment') or 'not recorded')} "
                    f"(score {selection_confirmation.get('score', 'n/a')}/8)."
                )
            retest_levels = confirmation.get('retest_levels') or {}
            st.write(f"**Potential retracement:** {_fmt(retest_levels.get('zone_bottom'), cfg)}–{_fmt(retest_levels.get('zone_top'), cfg)} · planned LIMIT {_fmt(retest_levels.get('limit_entry'), cfg)}")
            st.write(f"**Reload assessment:** {confirmation.get('retest_assessment', 'n/a')} · score {confirmation.get('score', 0)}/8")
            st.write(
                f"**Zone volume proxy:** {confirmation.get('volume_pressure', 'UNAVAILABLE')} · "
                f"net {confirmation.get('net_volume_proxy_pct', 'n/a')}% · "
                f"estimated buy/sell split {confirmation.get('buy_volume_proxy_pct', 'n/a')}% / "
                f"{confirmation.get('sell_volume_proxy_pct', 'n/a')}%"
            )
            volume_rows = []
            for timeframe in ('M5', 'M10', 'M15', 'M30', 'H1', 'H4'):
                metrics = volume_by_tf.get(timeframe)
                if not metrics:
                    continue
                zone_metrics = metrics.get('zone') or {}
                profile = metrics.get('profile') or {}
                trade_delta = metrics.get('trade_delta') or {}
                volume_rows.append({
                    'TF': timeframe, 'Bar min': metrics.get('bar_minutes'), 'Candle source': metrics.get('instrument', 'unknown'),
                    'TF pressure': metrics.get('net_volume_proxy_side'),
                    'TF OHLCV delta proxy %': metrics.get('net_volume_proxy_pct'),
                    'Reported trade delta %': trade_delta.get('delta_pct') if trade_delta.get('available') else 'n/a',
                    'Trade prints / bars': f"{trade_delta.get('trade_count', 0)} / {trade_delta.get('covered_bars', 0)}" if trade_delta.get('available') else 'n/a',
                    'Estimated HVNs': ', '.join(_fmt(node['price'], cfg) for node in profile.get('hvn_levels', [])) or 'n/a',
                    'Zone control': zone_metrics.get('zone_control', 'n/a'),
                    'Zone delta % (reported if available)': zone_metrics.get('zone_delta_proxy_pct'),
                    'Zone delta source': zone_metrics.get('zone_delta_source', 'OHLCV estimate'),
                    'Participation': zone_metrics.get('zone_volume_intensity', 'n/a'),
                    'Zone volume share %': zone_metrics.get('zone_volume_share_pct'),
                    'Buy volume proxy %': zone_metrics.get('buy_volume_proxy_pct'),
                    'Sell volume proxy %': zone_metrics.get('sell_volume_proxy_pct'),
                    'Reject vol %': zone_metrics.get('directional_rejection_volume_pct'),
                    'Zone RVOL': zone_metrics.get('zone_rvol'),
                    'Pullback/impulse vol': zone_metrics.get('pullback_vs_impulse_volume_ratio'),
                    'Pullback read': zone_metrics.get('pullback_volume_read', 'n/a'),
                    'VWAP': metrics.get('price_vs_vwap', 'n/a'),
                    'Indicator consensus': zone_metrics.get('indicator_consensus', 'n/a'),
                    'OBV %': metrics.get('obv_trend_pct'), 'CMF %': metrics.get('cmf20_pct'),
                    'MFI': metrics.get('mfi14'), 'RVOL': metrics.get('rvol'),
                    'POC': _fmt(zone_metrics.get('poc', profile.get('poc')), cfg),
                    'Value area': zone_metrics.get('profile_relation', 'n/a'),
                })
            st.dataframe(pd.DataFrame(volume_rows), hide_index=True, use_container_width=True)
            st.caption('OHLCV pressure, OBV, CMF, MFI and buy/sell splits are estimates; reported delta uses signed exchange prints only when timestamp coverage is adequate and applies to that venue alone. Zone profiles distribute candle volume uniformly across each high-low range. No feed here represents consolidated OTC FX or index flow, and none verifies resting institutional orders.')
        else:
            st.info('Usable volume data is unavailable for this feed; volume was treated as neutral in candidate scoring.')
    if result.get('order_description'):
        st.write(f"**Execution plan:** {result.get('order_description')}")
    if result.get('invalidation'):
        st.write(f"**Invalidation:** {result.get('invalidation')}")
    if result.get('next_level_watch'):
        st.write(f"**🔭 Next level watch:** {result.get('next_level_watch')}")
    if result.get('risk_flags'):
        st.warning('⚠️ AI risk flags: ' + '; '.join(result['risk_flags']))
    st.write(f"**Reasoning:** {result.get('reasoning')}")
    notes = result.get('python_validation_notes') or []
    if notes:
        st.write('**Engine notes:** ' + ' '.join(notes))
    with st.expander('📊 Score breakdown (why this score)'):
        breakdown = result.get('score_breakdown') or {}
        if breakdown:
            df_bd = pd.DataFrame({'Component': list(breakdown.keys()), 'Points': list(breakdown.values())})
            st.dataframe(df_bd, hide_index=True, use_container_width=True)
        st.caption(f"Python score {result.get('python_score', '-')} → final {result.get('confluence_score')} (AI auditor may adjust ±6; it can never change direction or levels).")
    with st.expander('🔎 Entry candidates the engine compared'):
        rows = result.get('entry_candidates') or []
        if rows:
            st.dataframe(pd.DataFrame([{
                'Zone': r.get('kind'), 'Range': f"{_fmt(r.get('zone_bottom'), cfg)}–{_fmt(r.get('zone_top'), cfg)}",
                'Candidate entry': _fmt(r.get('entry'), cfg), 'Zone score': r.get('zone_score'),
                'Volume pressure': r.get('volume_pressure'), 'Net volume proxy %': r.get('net_volume_proxy_pct'),
                'Buy / sell proxy %': (
                    f"{r.get('buy_volume_proxy_pct')} / {r.get('sell_volume_proxy_pct')}"
                    if r.get('buy_volume_proxy_pct') is not None else 'n/a'
                ),
                'Aligned / opposing intervals': f"{r.get('aligned_intervals', 0)}/{r.get('opposing_intervals', 0)}",
                'Order': r.get('order_type', 'LIMIT'),
                'Result': r.get('candidate_status') + (f": {r.get('candidate_note')}" if r.get('candidate_note') else ''),
            } for r in rows]), hide_index=True, use_container_width=True)
        else:
            st.caption('No candidate entry zones were generated from the available data.')
    try:
        h1_df = (all_data.get(symbol, {}) or {}).get('H1')
        if h1_df is not None and not h1_df.empty:
            fig = plot_plan_chart(h1_df, result)
            if fig is not None:
                st.pyplot(fig)
                plt.close(fig)
    except Exception as exc:
        st.caption(f"Chart unavailable: {exc}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Market Analysis", "📜 Signal History", "🧭 Plan Tracker", "🔔 Notifications", "⚙️ Settings"])

with tab1:
    st.header("🚀 Run AI Market Analysis")
    selected_symbols = st.multiselect("Select Symbols to Analyse", SYMBOLS, default=['XAUUSD', 'EURUSD', 'BTCUSD'])
    opt1, opt2 = st.columns(2)
    force_new = opt1.checkbox("Force fresh plan (override pending plan lock)", value=False,
                              help="This deliberately cancels a pending setup and builds a different one. It cannot replace an already-filled trade.")
    use_ai = opt2.checkbox("Use AI risk auditor (Groq)", value=True,
                           help="The Python engine decides direction and levels. The AI only audits, flags risks, reads your screenshot and adjusts the score by at most ±6.")
    uploaded_file = st.file_uploader("📸 Attach Market Chart Screenshot (Optional - the AI auditor will read it)", type=["png", "jpg", "jpeg"])

    image_b64 = None
    image_mime_type = 'image/png'
    if uploaded_file is not None:
        image_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
        image_mime_type = uploaded_file.type or image_mime_type
        st.image(uploaded_file, caption="Uploaded Chart Snapshot", width=400)

    if st.button("🧠 Analyse Market Now", type="primary"):
        if use_ai and not get_secret("GROQ_API_KEY"):
            st.warning("GROQ_API_KEY is not set — running on the Python structure engine alone (direction and levels are unaffected; only the AI audit is skipped).")
        load_state(force=True)
        with st.spinner("Fetching market data and running top-down structure analysis..."):
            fetch_all_data.clear()
            fetch_ohlcv.clear()
            all_data = fetch_all_data()
            st.session_state.cached_market_data = all_data
            for symbol in selected_symbols:
                st.info(f"Analysing {symbol}...")
                result = analyze_symbol_premium(symbol, all_data, image_b64=image_b64, image_mime_type=image_mime_type, force_new=force_new, use_ai=use_ai)
                if 'error' in result:
                    st.error(f"❌ {symbol}: {result['error']}")
                    add_notification('warning', f"❌ {symbol}: {result['error']}", symbol=symbol)
                    continue

                api_status = result.get('api_status', 'UNKNOWN')
                model_used = result.get('model_used', 'Unknown')
                if api_status == 'ENGINE_ONLY':
                    if result.get('plan_state') in ('REUSED', 'OPEN_TRADE_CONFLICT'):
                        st.markdown("**🤖 Analysis:** existing locked plan re-checked against live price (no new AI call needed).")
                    else:
                        st.markdown(f"**🤖 Analysis:** `{model_used}`" + (f" — Groq unavailable ({result.get('groq_api_status')}): {result.get('groq_failure')}" if result.get('groq_failure') else ''))
                else:
                    primary_ok = model_used == GROQ_MODELS[0]
                    badge = "🥇 primary" if primary_ok else ("⬇️ fallback model" if model_used in GROQ_MODELS else "")
                    st.markdown(f"**🤖 AI auditor:** `{model_used}` {badge} | **🔋 Tokens:** `{result.get('total_tokens', 0)}` (Prompt: {result.get('prompt_tokens', 0)}, Completion: {result.get('completion_tokens', 0)})")
                    attempts = st.session_state.last_model_attempts.get(symbol) or result.get('model_attempts')
                    if attempts and (not primary_ok or any(a.get('status') != 'SUCCESS' for a in attempts)):
                        with st.expander(f"🔎 Why {GROQ_MODELS[0]} wasn't the only model used"):
                            for a in attempts:
                                st.caption(f"`{a.get('model')}` → {a.get('status')}")

                render_signal_card(symbol, result, all_data)

                if result.get('plan_state') in ('NEW', 'REPLANNED'):
                    ok_send, why = should_send_to_telegram(result)
                    result['sent'] = False
                    if ok_send:
                        msg = build_telegram_signal_message(symbol, result)
                        if send_telegram_message(msg):
                            st.success("✅ Signal sent to Telegram!")
                            result['sent'] = True
                            mark_plan_sent(symbol)
                        else:
                            st.warning("Telegram send failed (check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID). The plan is still locked in the tracker.")
                    else:
                        st.info(f"📭 Not pushed to Telegram: {why}. The plan is stored and tracked.")
                    result['analyzed_at'] = datetime.now()
                    st.session_state.signal_history.append(result)
                    add_notification('success' if result['sent'] else 'info',
                                     f"{symbol}: {result.get('plan_state')} {result.get('signal')} LIMIT {result.get('entry')} | SL {result.get('stop_loss')} | TP1 {(result.get('take_profit') or ['N/A'])[0]} | grade {result.get('grade')} ({result.get('confluence_score')}/100){'' if result['sent'] else ' — not pushed: ' + why}",
                                     symbol=symbol, signal=result.get('signal'), score=result.get('confluence_score'))
                st.markdown("---")
        st.session_state.signal_history = st.session_state.signal_history[-200:]

with tab2:
    st.header("📜 Signal History (this session)")
    history = st.session_state.signal_history
    if not history:
        st.info("📭 No new plans generated in this session yet. Run an analysis in the Market Analysis tab. (All plans, including from earlier sessions, are in the Plan Tracker.)")
    else:
        sent_count = sum(1 for s in history if s.get('sent'))
        h1c, h2c = st.columns(2)
        h1c.metric("Plans generated", len(history))
        h2c.metric("Pushed to Telegram", sent_count)
        for signal in reversed(history):
            cfg_h = get_pair_config(signal.get('symbol', 'XAUUSD'))
            tp_list = signal.get('take_profit') or []
            with st.expander(f"{'🟢' if signal.get('signal') == 'BUY' else '🔴'} {signal.get('symbol', 'N/A')} - {signal.get('signal')} | Grade {signal.get('grade', '-')} {signal.get('confluence_score')}/100 | {'sent' if signal.get('sent') else 'not sent'} | {signal.get('timestamp', 'N/A')}", expanded=False):
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Entry", _fmt(signal.get('entry'), cfg_h))
                col_b.metric("Stop Loss", _fmt(signal.get('stop_loss'), cfg_h))
                col_c.metric("TP1", _fmt(tp_list[0], cfg_h) if tp_list else 'N/A')
                col_d.metric("TP2", _fmt(tp_list[1], cfg_h) if len(tp_list) > 1 else 'N/A')
                st.write(f"**Zone:** {(signal.get('zone') or {}).get('kind')} · **Bias:** {signal.get('bias')} · **Confidence:** {signal.get('confidence')} · **DXY:** {signal.get('dxy_correlation', 'N/A')}")
                st.write(f"**Analysis:** {signal.get('model_used', 'N/A')} · **Tokens:** {signal.get('total_tokens', 'N/A')}")
                st.write(f"**Reasoning:** {signal.get('reasoning')}")

with tab3:
    st.header("🧭 Plan Tracker")
    st.caption("Each pending setup keeps fixed levels until it fills, reaches a target without entry, its H1 zone is invalidated, or the HTF bias genuinely flips. A new plan is not invented just because price approaches the locked entry. State is saved to disk.")
    tstate = load_state()
    rcol1, rcol2 = st.columns([1, 1])
    if rcol1.button("🔄 Refresh live plan statuses"):
        with st.spinner("Checking live plans against the latest candles and quote..."):
            _all = fetch_all_data()
            changed = refresh_live_plans(_all)
        st.success(f"Updated: {', '.join(changed)}" if changed else "No status changes.")
        tstate = load_state()
    stats = get_plan_stats()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Closed plans", stats['total_closed'])
    m2.metric("Wins / Losses", f"{stats['wins']} / {stats['losses']}")
    m3.metric("Win rate", f"{stats['win_rate']:.0f}%" if stats['win_rate'] is not None else "—")
    m4.metric("Net R", stats['total_r'])
    m5.metric("Missed / Expired", f"{stats['missed']} / {stats['expired']}")
    st.subheader("Live plans")
    live_rows = []
    for sym, plan in tstate['plans'].items():
        if plan.get('status') in LIVE_PLAN_STATUSES:
            cfg_t = get_pair_config(sym)
            live_rows.append({'Symbol': sym, 'Side': plan.get('direction'), 'Status': plan.get('status'), 'Entry': _fmt(plan.get('entry'), cfg_t),
                              'SL': _fmt(plan.get('stop_loss'), cfg_t), 'TP1': _fmt((plan.get('take_profit') or [None])[0], cfg_t),
                              'Grade': plan.get('grade'), 'Sent': 'yes' if plan.get('sent') else 'no', 'Created (UTC)': str(plan.get('created_at', ''))[:16].replace('T', ' '),
                              'Zone': (plan.get('zone') or {}).get('kind')})
    if live_rows:
        st.dataframe(pd.DataFrame(live_rows), hide_index=True, use_container_width=True)
    else:
        st.info("No live plans.")
    st.subheader("Standing HTF bias per symbol")
    bias_rows = [{'Symbol': s, 'Bias': b.get('direction'), 'Score': b.get('score'), 'Since (UTC)': str(b.get('since', ''))[:16].replace('T', ' ')} for s, b in tstate['bias'].items()]
    if bias_rows:
        st.dataframe(pd.DataFrame(bias_rows), hide_index=True, use_container_width=True)
    else:
        st.caption("No bias stored yet.")
    st.subheader("Closed plan ledger")
    ledger = tstate.get('ledger', [])
    if ledger:
        st.dataframe(pd.DataFrame(list(reversed(ledger)))[['symbol', 'direction', 'outcome', 'r', 'entry', 'stop_loss', 'tp1', 'rr', 'grade', 'score', 'zone', 'created_at', 'closed_at']], hide_index=True, use_container_width=True)
    else:
        st.caption("No closed plans yet.")

with tab4:
    st.header("🔔 Notifications")
    if not st.session_state.notifications:
        st.info("📭 No notifications yet.")
    else:
        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            filter_type = st.selectbox("Filter by type", ["All", "Signals Only", "Warnings", "Info", "Success"], key="notif_filter")
        with ctrl_col2:
            if st.button("🗑️ Clear All", use_container_width=True):
                clear_notifications()
                st.rerun()
        notifications = get_notifications()
        filtered_notifications = list(reversed(notifications))
        if filter_type == "Signals Only":
            filtered_notifications = [n for n in filtered_notifications if n.get('signal') in ('BUY', 'SELL')]
        elif filter_type == "Warnings":
            filtered_notifications = [n for n in filtered_notifications if n.get('type') == 'warning']
        elif filter_type == "Info":
            filtered_notifications = [n for n in filtered_notifications if n.get('type') == 'info']
        elif filter_type == "Success":
            filtered_notifications = [n for n in filtered_notifications if n.get('type') == 'success']
        if not filtered_notifications:
            st.info("📭 No notifications match the current filter.")
        else:
            st.caption(f"Showing {len(filtered_notifications)} notification(s)")
            for note in filtered_notifications:
                note_type = note.get('type', 'info')
                badges = []
                if note.get('symbol'):
                    badges.append(f"`{note['symbol']}`")
                if note.get('signal'):
                    sig_emoji = "🟢" if note['signal'] == "BUY" else "🔴" if note['signal'] == "SELL" else "⚪"
                    badges.append(f"{sig_emoji} {note['signal']}")
                if note.get('score') is not None:
                    badges.append(f"📈 {note['score']}/100")
                header = f"**[{note.get('time', '')}]** {' '.join(badges)}" if badges else f"**[{note.get('time', '')}]**"
                if note_type == 'success':
                    st.success(f"{header}\n{note.get('message', '')}")
                elif note_type == 'warning':
                    st.warning(f"{header}\n{note.get('message', '')}")
                else:
                    st.info(f"{header}\n{note.get('message', '')}")

with tab5:
    st.header("⚙️ System Settings")
    st.info("Ensure `GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_CHAT_ID` are set in your Streamlit Secrets.")
    st.subheader("Market data source")
    st.success("XAUUSD price data uses public endpoints; no market-data API key or account ID is required.")
    st.markdown(
        "- **Primary:** [Bitfinex public XAUT/USD market](https://api-pub.bitfinex.com/v2/ticker/tXAUT:USD) — live tokenized-gold quote and venue-specific candles.\n"
        "- **Cross-check/fallback:** [Yahoo Finance GC=F](https://finance.yahoo.com/quote/GC=F/) — COMEX gold futures, not spot XAUUSD."
    )
    st.caption("These are keyless public feeds, but they are different instruments from TradingView OANDA:XAUUSD or a broker's spot/CFD quote. The app displays both the primary price and, when available, the Yahoo futures reference; neither guarantees an exact broker execution price.")
    st.markdown("**How a signal is decided now**")
    st.markdown(
        "1. **Direction = H4 + H1 only.** Confirmed pivots, HH/HL/LH/LL, close-based BOS/CHOCH, EMA trend and RSI regime. M10/M15/M30 have no vote.\n"
        f"2. **Hysteresis.** A standing bias only flips with a score beyond ±{BIAS_FLIP_THRESHOLD:.0f}, an opposing H1/H4 close-based structure break, and at least {BIAS_MIN_HOLD_HOURS:.0f}h since it was set.\n"
        "3. **Entry = best HTF zone.** Unmitigated H4/H1 order blocks, open FVGs, 62–79% OTE, live swings, equal highs/lows, prior-period levels and estimated OHLCV volume-POC retests are ranked; M30/M15 then refine the limit *inside* the zone.\n"
        "4. **SL/TP are structural.** SL beyond the zone's distal edge (and any live swing just beyond) with an H1-ATR buffer; TP1/TP2 are the next opposing HTF levels that pay at least 1.5R.\n"
        "5. **Quality gate.** Only auto-send a plan when the rule-based score meets the high-confidence threshold, H4/H1 agree, the entry and TP1 are structural, and volume proxies align across distinct intervals. OHLCV volume is an estimate, not actual aggressor-side flow or proof of resting orders; the score is not a calibrated probability.\n"
        "6. **Plan lock.** One pending plan per symbol stays fixed until it resolves, its H1 zone is invalidated, is explicitly overridden, or the bias engine confirms a flip — a raw direction change alone does not replace it.\n"
        "7. **AI is an auditor.** It cannot change direction or levels; it flags risks, reads screenshots and adjusts the score by ±6. Scores are rule-based confluence, not calibrated win probabilities."
    )
    st.markdown(f"- **AI model priority:** {' → '.join(GROQ_MODELS)} (always attempted in this order via Groq, multimodal)")
    st.markdown("- **Execution (V4):** phase-routed orders — LIMIT for pullbacks into HTF zones, STOP for confirmed expansion re-breaks, MARKET only after a sweep + reclaim + M15/M30 structure-shift trigger · manual trigger only (no auto-loop)")
    st.markdown(f"- **State file:** `{STATE_PATH}` (set `DERAI_STATE_PATH` to change it; on Streamlit Community Cloud the disk resets when the app is rebuilt/restarted)")
    st.markdown("---")
    st.subheader("Telegram & scoring")
    st.caption(f"Telegram sends require at least {MINIMUM_CONFLUENCE_SCORE}/100 from both the Python and final scores, aligned H4/H1 bias, structural entry/TP1, and volume-proxy confirmation from at least {MINIMUM_ALIGNED_VOLUME_INTERVALS} distinct intervals. Lower-confidence plans remain visible for review but are not auto-sent.")
    st.checkbox("Send plan events (filled / TP / SL / cancelled / missed / expired) to Telegram", value=True, key="notify_plan_events")
    if st.button("🧭 Reset stored bias only (preserve active plans)"):
        if reset_bias_keep_plans():
            st.success("Bias reset for symbols without active plans. Active plans and their standing bias remain locked.")
        else:
            st.error("Could not save the bias reset; check the app state-file permissions.")
    if st.button("🧹 Reset ALL stored bias, plans and ledger"):
        reset_state()
        st.success("All stored bias, plans and ledger cleared. New analyses may select different setups.")
    st.markdown("---")
    st.subheader("🔧 Groq Model Diagnostics")
    st.caption("GROQ_MODELS is always tried in the order below. Use this panel to see what your key reports as available.")
    for m in GROQ_MODELS:
        cfg_m = GROQ_MODEL_CONFIG.get(m, GROQ_DEFAULT_MODEL_CONFIG)
        st.write(f"**{m}** — max_completion_tokens={cfg_m['max_completion_tokens']}, reasoning_effort={cfg_m.get('reasoning_effort')}")
    if st.button("Check Groq /models endpoint now"):
        api_key = get_secret("GROQ_API_KEY", "").strip()
        if not api_key:
            st.error("GROQ_API_KEY is not set.")
        else:
            discovery = get_groq_models(api_key)
            if discovery.get('ok'):
                available = discovery.get('available', [])
                for m in GROQ_MODELS:
                    if m in available:
                        st.success(f"✅ {m} — reported available by Groq")
                    else:
                        st.warning(f"⚠️ {m} — NOT reported by Groq's /models endpoint right now (the app will still try it)")
            else:
                st.error(f"Could not reach Groq /models endpoint: {discovery.get('reason')}")
    last_attempts = st.session_state.get('last_model_attempts') or {}
    if last_attempts:
        st.markdown("**Last analysis run — per-symbol model attempts:**")
        for sym, attempts in last_attempts.items():
            if attempts:
                st.write(f"`{sym}`: " + " → ".join(f"{a.get('model')}:{a.get('status')}" for a in attempts))
