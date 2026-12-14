# Der-AI V4 — "Phase-Aware / Order-Routed" Build

Upgraded app: **`app.py`** in this folder (`C:\Users\HP\Desktop\KILO\app.py`).
Original V3 app on the Desktop is untouched. Run exactly as before:

```
streamlit run app.py
```

Secrets unchanged (`GROQ_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`).
Persistent state file unchanged (`der_ai_state.json`) — V3 bias/plans/ledger load as-is;
old locked plans default to LIMIT behaviour in the lifecycle tracker.

## Why V3 entries changed minute-to-minute (and what V4 does about it)
1. **Structure epoch cache** — H4/H1 snapshots are cached per *closed H1 candle* epoch
   (XAUUSD spot-basis included in the key). Re-runs inside the same H1 candle reuse the
   identical HTF structure instead of recomputing pivots/zones on wiggle.
2. **Bucketed zone distance** — zone ranking now penalises distance in 0.5-ATR buckets, so a
   few minutes of live-price movement cannot reshuffle near-equal zones. HTF weight +
   confluence + freshness dominate.
3. **Plan lock retained** — one locked plan per symbol until fill/resolve, H1 zone
   invalidation, confirmed HTF bias flip (hysteresis), or manual override.
4. **Phase hysteresis band** — premium/discount uses wide thresholds with an equilibrium
   band, so the market phase cannot flip on small moves around the dealing-range middle.

## New analysis stack (PipNex-inspired, fully deterministic in Python)
PipNex's public Trade Lens / MTF Intelligence pattern — *structure + order blocks +
liquidity sweeps + confidence-scored plan, read top-down across timeframes* — is
reimplemented natively (no screenshots required; your optional screenshot still goes to the AI auditor):

- **Market-phase classifier** (`classify_market_phase`): `TREND_CONTINUATION_PULLBACK`,
  `EXPANSION_BREAKOUT`, `REVERSAL_AFTER_SWEEP`, `RANGE`, `MIXED` — decided from H4/H1
  structure, close-based BOS, displacement (ATR bodies), sweeps and range position
  *before* any entry is chosen.
- **Order routing** (`select_best_plan_v4` compares all three, same 100-pt score):
  - **LIMIT** — pullback/range-fade into ranked HTF zones (V3 engine, rescored).
  - **STOP** — expansion re-break: triggers only on a break of the last M15/M30 swing,
    trigger must still be ahead of live price (no chasing a passed trigger).
  - **MARKET** — reversal only after *sweep → reclaim → M15/M30 CHOCH/MSS* trigger
    sequence with a supporting last closed candle. Never anticipated.
  - **WAIT** — no candidate passes structure + RR + trap gates.
- **Trap-risk filter** (`assess_trap_risk`): extension vs EMA50, unreclaimed sweeps,
  immediately failing breakouts, BOS without displacement, mid-range continuation entries.
  HIGH trap risk blocks STOP/MARKET candidates and Telegram auto-send.
- **MTF harmonisation** (`harmonize_mtf`): fixed roles — H4 regime, H1 setup location,
  M30 pullback maturity, M15 trigger, M10/M5 timing. LTF opposition inside an HTF zone is
  treated as the expected pullback, not a conflict; H4 opposition caps the score (HTF veto).
- **New ICT detectors** (closed candles only): breaker blocks, inversion FVGs, balanced
  price ranges (BPR), impulse-leg OTE (62–79%, 70.5% sweet spot, anchored to the last BOS
  leg), explicit sweep list with depth/reclaim, Asia/London/New York session ranges,
  draw-on-liquidity (DOL) target ranking. All feed zone collection and the AI packet.
- **Scoring V4**: V3 components + phase/order-fit, trap-risk deduction and harmonisation
  adjustment rows in the transparent breakdown.

## AI prompt (`build_ai_audit_prompt_v4`)
The Groq model is now a **phase/order/trap/DOL auditor**, not just a risk flagger. It must:
verify the engine phase independently, challenge LIMIT vs STOP vs MARKET against the
evidence, hunt traps, check premium/discount discipline, liquidity/DOL and TP realism,
verify the sweep→displacement→MSS (or BOS→displacement→retracement) sequence step-by-step,
name missing confirmations, and state what single closed-candle event would change its mind.
Hard rules: never change direction/levels, never invent prices, never call volume proxies
real flow, score adjustment still clamped to ±6 (HIGH trap flag forces −6).
JSON schema expanded accordingly (`phase_agreement`, `order_type_agreement`, `trap_risk`,
`dol_read`, `missing_confirmations`, `what_would_change_my_mind`, …).

## Lifecycle changes
- LIMIT: unchanged (fill on touch, missed if TP1 first, H1-close invalidation).
- STOP: triggers on break-through; cancelled if SL/invalidation trades first; same-candle
  ambiguity resolved pessimistically (assumed stopped first).
- MARKET: locked as `FILLED` at creation; SL/TP lifecycle owns it from there.
Telegram gate additionally blocks HIGH trap-risk plans from auto-send.

## Honest limitations (unchanged from V3)
Public keyless feeds (Bitfinex/Yahoo/Gold-API) are proxies, not your broker tape; OHLCV
volume splits are estimates; scores are rule-based confluence, not calibrated win
probabilities. No news calendar was added — DXY remains the macro filter. This is
analysis software, not financial advice.

## Verification performed
- `python -m py_compile app.py` — OK.
- Functional smoke test on synthetic resampled market data (Streamlit stubbed):
  structure + all new detectors run; phase/trap/harmonisation computed; BUY and SELL
  best plans produced with valid entry/SL/TP math; expansion STOP builder triggers while
  the unconfirmed reversal MARKET builder correctly rejects; LIMIT/STOP/MARKET lifecycle
  paths (fill, TP hit, invalidation cancel) all behave; V4 AI prompt contains the full
  audit schema.
