# Trend Following AI Trading Bot — Design Spec

**Date**: 2026-05-20
**Status**: Draft v1 (post self-review)
**Target asset (Phase 1)**: XAU/USD (Gold)
**Primary timeframe**: M15 (M5 used only for execution timing)
**Platform**: MetaTrader 5 + Python ML backend

---

## 1. Mục tiêu & Phạm vi

Xây dựng hệ thống trading tự động kết hợp Deep Learning (LSTM) và Reinforcement Learning (PPO) để khai thác trends trên XAU/USD trên timeframe M15. Hệ thống được thiết kế với triết lý **conservative-first** — ưu tiên bảo toàn vốn trên mọi quyết định, chấp nhận hiệu suất thấp hơn để đổi lấy độ bền vững dài hạn.

### Mục tiêu hiệu suất (sau 12 tháng live)
- Sharpe Ratio: ≥ 1.2
- Annual return: 15-30%
- Max drawdown: < 5%
- Win rate: 45-55% (trend following không cần WR cao)
- Profit factor: > 1.5

### Out of scope (Phase 1)
- Multi-symbol (chỉ XAU/USD)
- Ensemble models (chỉ single LSTM + single RL)
- LLM-based signals (news/sentiment)
- HFT / sub-second execution

---

## 2. Kiến trúc tổng thể

```
┌─────────────────── VPS Windows ────────────────────────┐
│                                                         │
│  ┌──────────────┐    ZeroMQ       ┌─────────────────┐  │
│  │  MT5 + EA    │ ◄──────────────►│  Python Server  │  │
│  │              │    REQ/REP      │                 │  │
│  │ • Tick feed  │    ~1-2ms       │ ┌─────────────┐ │  │
│  │ • OHLCV M15  │                 │ │FeatureEngine│ │  │
│  │ • Order exec │                 │ ├─────────────┤ │  │
│  │ • SL/TP mgmt │                 │ │ LSTM Model  │ │  │
│  └──────────────┘                 │ ├─────────────┤ │  │
│                                   │ │  RL Agent   │ │  │
│  ┌──────────────┐                 │ │  (PPO)      │ │  │
│  │  SQLite DB   │◄────────────────│ ├─────────────┤ │  │
│  │ • Trades log │                 │ │ Risk Manager│ │  │
│  │ • Signals    │                 │ └─────────────┘ │  │
│  │ • Equity     │                 └────────┬────────┘  │
│  └──────────────┘                          │           │
│                                   ┌────────▼────────┐  │
│                                   │ Streamlit Dash  │  │
│                                   └─────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

**Flow:**
1. MT5 EA detect M15 bar close → gửi OHLCV + context qua ZeroMQ
2. Python Server: Feature Engineering → LSTM predict probability
3. RL Agent state = (LSTM signal + market context + account state)
4. RL Agent đề xuất action; **Risk Manager validate cuối cùng**
5. Order command về MT5 EA → execute
6. SQLite log mọi state; Streamlit refresh 5s

### Tech stack
- Python 3.11, PyTorch 2.x, Stable-Baselines3
- pyzmq, MetaTrader5 Python API
- pandas-ta hoặc TA-Lib
- hmmlearn, scikit-learn
- SQLite + SQLAlchemy
- Streamlit + Plotly
- python-telegram-bot

---

## 3. Data Pipeline & Feature Engineering

### 3.1 Data Sources

> **Nguyên tắc AI thực chiến**: garbage-in → garbage-out. Model chỉ tốt bằng data dùng để train. Ưu tiên: depth (nhiều năm) > breadth (nhiều symbols), clean > raw, broker-neutral > single-broker.

#### A. OHLCV chính (bắt buộc)

| Nguồn | Loại | Coverage | Chất lượng | Chi phí | Ưu tiên |
|-------|------|----------|-----------|---------|---------|
| **MT5/Exness (đã có)** | M15/H1/H4 OHLCV | 4 năm (2022–now) | Cao (ECN) | Free | ⭐ Dùng ngay |
| **Dukascopy** | Tick → resample bất kỳ TF | 2003–now (~23 năm) | Rất cao (Swiss ECN bank) | Free | ⭐ Download ngay |
| **HistData.com** | M1 OHLCV | 2010–now | Cao | Free | Backup/validation |
| **FirstRate Data** | 1-min OHLCV | 25+ năm | Rất cao, clean | **$99 one-time** | Upgrade khi phase 3+ |

**Lý do ưu tiên Dukascopy (free):**
- Dukascopy là Swiss ECN bank, pricing institution-grade
- Tick data → tự resample về M5/M15/H1/H4 → full control
- 23 năm XAUUSD bao gồm: 2008 crisis, 2011 gold peak, 2020 COVID, 2022 USD surge
- Download tại: https://www.dukascopy.com/swiss/english/marketwatch/historical/
- Python client: `pip install duka` (unofficial wrapper)

**Lý do dùng FirstRate Data ($99 one-time) khi Phase 3:**
- 25 năm 1-min OHLCV + spread = ~2M rows sạch
- One-time payment (không subscription) → ROI ngay tháng đầu live
- Quan trọng cho walk-forward backtest nghiêm túc (cần ít nhất 10 năm)

**Download pipeline tổng hợp:**
```python
# Thứ tự ưu tiên merge:
# 1. Dukascopy tick → resample M15 (2003–now)          ← nền tảng
# 2. Exness MT5 data (2022–now)                        ← cross-validate
# 3. Nếu độ lệch bid/ask < 3 pips → merge, else flag  ← quality gate
```

#### B. Macro Correlation Features (bắt buộc, tất cả FREE)

Gold là asset đặc biệt — phụ thuộc nặng vào macro. Bỏ qua macro = model mù 30% signals.

| Symbol | Nguồn | Ý nghĩa | Python |
|--------|-------|---------|--------|
| `DX-Y.NYB` | Yahoo Finance | USD Index — tương quan âm với gold mạnh nhất | `yfinance` |
| `^TNX` | Yahoo Finance | US 10Y Yield — gold = anti-yield asset | `yfinance` |
| `^VIX` | Yahoo Finance | Fear index — risk-off → gold tăng | `yfinance` |
| `GLD` | Yahoo Finance | Gold ETF volume — institutional flow proxy | `yfinance` |
| `GC=F` | Yahoo Finance | Gold Futures (COMEX) — price discovery thực sự | `yfinance` |
| `GOLDAMGBD228NLBM` | FRED | London AM Fix — daily reference price | `fredapi` |

```python
# Cài đặt:
pip install yfinance fredapi

# Fetch macro features (daily → forward fill vào M15):
import yfinance as yf
dxy = yf.download("DX-Y.NYB", start="2003-01-01", interval="1d")
vix = yf.download("^VIX", start="2003-01-01", interval="1d")
tny = yf.download("^TNX", start="2003-01-01", interval="1d")
# → merge vào feature pipeline bằng date key (forward-fill trong ngày)
```

#### C. Sentiment & Positioning (free, powerful)

| Nguồn | Frequency | Cách dùng |
|-------|-----------|-----------|
| **CFTC COT Reports** | Weekly (mỗi thứ 6) | Net non-commercial positions gold futures → trend exhaustion signal |
| **World Gold Council** | Monthly | Central bank demand → macro regime |

```python
# COT data via pandas_datareader hoặc download CSV từ cftc.gov:
# https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm
# Column cần: "GOLD - COMMODITY EXCHANGE INC."
# Feature: net_position = longs - shorts (normalize bằng open interest)
# Signal: net_position đạt extreme → potential reversal / confirmation
```

#### D. News Calendar (free)

| Nguồn | Dùng để |
|-------|---------|
| **ForexFactory Calendar** | News blackout filter (±15 min NFP/FOMC/CPI/Fed Speak) |
| **Myfxbook Economic Calendar API** | Backup |

```python
# ForexFactory không có official API → dùng thư viện cộng đồng:
pip install ff-calendar-scraper
# Hoặc download CSV weekly và cache local
# Chỉ cần: timestamp, impact (High/Medium/Low), event_name
```

#### E. Phân loại theo Priority & Phase

```
Phase 2 (NOW — free):
  ✅ MT5/Exness M15/H1/H4 (4 năm, đã có)
  ✅ Dukascopy tick data → M15 (23 năm) — DOWNLOAD NGAY
  ✅ yfinance: DXY, VIX, 10Y yield (macro features)
  ✅ CFTC COT weekly (sentiment)
  ✅ ForexFactory calendar (news filter)

Phase 3 (khi cần backtest nghiêm túc):
  💳 FirstRate Data $99 — 25yr 1-min OHLCV + spread
     → Justify: 1 tháng live trading profitable = ROI ngay

Phase 9+ (scale-up):
  💳 Polygon.io $29/tháng — real-time + tất cả TF đồng bộ
  💳 Vast.ai GPU $0.20-0.40/h — automated retraining
```

#### F. Data Quality Pipeline

**Không thể skip bước này** — model sẽ học pattern từ dirty data và fail live.

```python
class DataQualityPipeline:
    RULES = [
        # 1. Duplicate timestamps → drop, log
        # 2. OHLC consistency: high >= open/close >= low (nếu vi phạm → flag)
        # 3. Spike detection: |candle_range| > 10 * ATR(14) → flag for review
        # 4. Gap detection: time gap > 2 * timeframe_minutes → fill strategy:
        #       < 4 bars: forward-fill open/close, zero volume
        #       >= 4 bars: mark as MARKET_CLOSED (session gap)
        # 5. Cross-validate vs secondary source (Dukascopy vs MT5):
        #       close price deviation > 0.5% → flag broker-specific anomaly
        # 6. Volume zero → replace with rolling median (MT5 tick vol proxy)
        # 7. Spread outliers: spread > 5 * median_spread → cap at 5x
    ]
```

**Validation checklist (run trước khi train bất kỳ model nào):**
- [ ] Zero NaN trong training features
- [ ] Chronological order verified (no time travel)
- [ ] No future data leaked (data leakage test suite — xem §12)
- [ ] Train/Val/Test splits không overlap
- [ ] Scaler fit ONLY trên train set, apply lên val/test
- [ ] Cross-validate closing prices Dukascopy vs MT5 — deviation < 0.3%

### 3.2 Data Collection Schema (MT5 → Python)

EA gửi mỗi M15 candle close:
```json
{
  "symbol": "XAUUSD",
  "timeframe": "M15",
  "timestamp": "2026-05-20T14:00:00Z",
  "open": 2345.50, "high": 2350.20,
  "low": 2344.10, "close": 2349.80,
  "volume": 1250,
  "spread": 22,
  "account_balance": 10000.00,
  "account_equity": 9985.50,
  "open_positions": [
    {"ticket": 12345, "type": "BUY", "lots": 0.03,
     "open_price": 2340.00, "profit": 5.50,
     "sl": 2335.00, "tp": 0, "open_time": "..."}
  ]
}
```

Python pull H1/H4 historical data độc lập (không qua EA).

### 3.3 Feature Engineering (48 features tổng)

| Group | Features | Purpose |
|-------|----------|---------|
| **Price action** (8) | Returns 1/3/5/10 bar, log return, body/wick ratio, gap, candle range | Raw momentum |
| **Trend** (10) | EMA 8/21/50/200, EMA cross binary signals, ADX(14), +DI, -DI, slope EMA50 | Direction & strength |
| **Volatility** (6) | ATR(14), ATR ratio (current/20-avg), Bollinger %B, Bollinger Width, KAMA, Chaikin Vol | Volatility regime |
| **Momentum** (8) | RSI(14), MACD histogram, MACD signal cross, CCI(20), Stoch K/D, Williams %R, ROC | Overbought/oversold |
| **Multi-timeframe** (6) | H1 EMA50 slope, H1 ADX, H4 EMA200 distance, H1 RSI, H4 trend direction, H1/H4 alignment | Higher-TF context |
| **Market Regime** (4) | HMM state one-hot (3) + HMM confidence (1) | Context filter |
| **Session/Time** (4) | London/NY/Asian flags, hour sin/cos | Time context |
| **Account state** (2) | Equity ratio, current floating PnL% | RL state |

**Critical**: Mọi feature phải pass **data leakage unit test** — feature tại thời điểm T không được dùng data > T.

### 3.4 Market Regime (HMM)

- Train trên 2 năm H1 data, 3 states: Trending / Ranging / Volatile
- Features cho HMM: H1 returns, ATR, ADX
- **Auto-retrain monthly** qua cron job
- **Confidence guard**: nếu state likelihood < threshold → label "UNKNOWN" → bot sang conservative mode
- Dashboard alert khi regime distribution lệch > 20% so với training data

### 3.5 Label Generation (cho LSTM)

```
At time T, look ahead 6 bars (90 phút M15):
  if max(high[T+1:T+6]) - close[T] > 1.5 * ATR[T]
     AND không hit -1.0*ATR stop trước đó:
     label = UP
  elif min(low[T+1:T+6]) - close[T] < -1.5 * ATR[T]
     AND không hit +1.0*ATR trước đó:
     label = DOWN
  else:
     label = FLAT
```

### 3.6 Train/Val/Test Split

- **Chronological split**: 70/15/15 (NO random shuffle)
- Train: 2021-01 → 2024-06
- Val: 2024-07 → 2024-12
- Test: 2025-01 → 2026-04
- Scaler: `RobustScaler` (resist outliers)
- LSTM window: 60 bars (= 15 giờ M15)

---

## 4. LSTM Signal Model

### 4.1 Architecture

```
Input: (batch, 60 timesteps, 48 features)
    ↓
LSTM Layer 1: 128 units, return_sequences=True, dropout 0.2
    ↓
LSTM Layer 2: 64 units, return_sequences=False, dropout 0.2
    ↓
Dense: 32 units, ReLU + Dropout 0.3
    ↓
Output: 3 units, Softmax → [P(UP), P(FLAT), P(DOWN)]
```

### 4.2 Training Config

| Setting | Value |
|---------|-------|
| Loss | Focal Loss (γ=2) — handle class imbalance |
| Optimizer | AdamW (lr=1e-3, weight_decay=1e-5) |
| Batch size | 256 |
| Epochs | 100 max, EarlyStop patience=10 |
| LR Scheduler | CosineAnnealingLR |
| Validation | Walk-forward |

### 4.3 Output cho RL

```python
signal_vector = [
    P_UP, P_FLAT, P_DOWN,
    confidence = max(P) - second_max(P)
]
```

---

## 5. RL Agent (PPO)

### 5.1 Environment (Gymnasium-compatible)

**Observation space (dim=21):**
- LSTM signal: 4 (P_UP, P_FLAT, P_DOWN, confidence)
- Market features (condensed): 10
- Account state: 4 (equity_ratio, floating_pnl%, num_positions, hours_in_position)
- Regime state: 3 (one-hot of HMM)

**Action space (Discrete, 6 actions):**
| Action | Meaning |
|--------|---------|
| 0 | HOLD |
| 1 | BUY 0.5× base risk |
| 2 | BUY 1.0× base risk |
| 3 | SELL 0.5× base risk |
| 4 | SELL 1.0× base risk |
| 5 | CLOSE all positions |

### 5.2 Reward Function (simplified, anti-gaming)

```
reward = realized_pnl_pct           # khi đóng lệnh
       - transaction_cost_pct        # spread + commission per trade
       - dd_penalty if dd > 3%      # phạt khi drawdown sâu
```

**KHÔNG dùng** holding bonus / early-exit penalty (dễ bị gaming). Để RL học trade frequency tự nhiên qua transaction cost.

### 5.3 PPO Config (Stable-Baselines3)

```python
PPO(
    "MlpPolicy",
    learning_rate=3e-4,
    n_steps=2048, batch_size=64, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
    ent_coef=0.01,
    policy_kwargs={"net_arch": [128, 128]}
)
```

### 5.4 Training Strategy

- **Vector env**: 8 parallel envs với different start dates
- **Curriculum learning**: bắt đầu trending periods, dần thêm ranging
- **Total timesteps**: 5M
- **Monitor**: action distribution mỗi 100k steps; alert nếu HOLD > 95%
- **Backtest realism**: slippage model + variable spread + commission (xem §8)

---

## 6. Risk Manager (Safety Layer)

### 6.1 Hard Rules (override RL agent)

| Rule | Threshold | Action |
|------|-----------|--------|
| Max daily loss | **-2%** equity | Close all + pause đến hôm sau |
| Max weekly loss | **-4%** equity | Pause đến tuần sau |
| Max drawdown | **-5%** equity | Hard stop, alert critical |
| Max consecutive losses | 5 trades | Pause 4h, lot ×0.5 |
| Max open positions | 3 | Reject new entry |
| Max per direction | 2 | Reject same-side |
| Spread filter | > 30 points (XAU) | Skip signal |
| News blackout | ±15 min NFP/FOMC/CPI | Skip signal |
| Asian session | Low-volume hours | Confidence threshold +0.15 |

### 6.2 Dynamic Position Sizing

```python
base_risk_pct = 0.3%   # 0.3% per trade
adjusted = base_risk_pct
         * lstm_confidence_multiplier  # 0.5x → 1.5x
         * regime_multiplier           # trending 1.2x, ranging 0.6x, unknown 0.4x
         * recent_performance_mult     # +10% win streak, -20% loss streak
         * drawdown_throttle           # giảm risk khi DD > 2%

lot_size = (equity * adjusted) / (sl_distance_pips * pip_value)
```

### 6.3 Dynamic SL/TP

- **SL**: 1.5× ATR(14), không bao giờ fixed pips
- **Trailing**:
  - profit > 1× ATR → SL to breakeven
  - profit > 2× ATR → trail SL = price − 1× ATR
  - profit > 3× ATR → trail SL = price − 1.5× ATR (let runners run)
- **Time stop**: close nếu hold > 12 bars M15 (3h) mà chưa hit 1× ATR

### 6.4 Circuit Breaker

```python
if rolling_50_winrate < 40% or daily_pnl < -1.5%:
    mode = PAPER  # signal vẫn log nhưng không gửi order
    notify_telegram("CIRCUIT BREAKER triggered")
    trigger_retraining_pipeline()
```

---

## 7. Champion/Challenger Model Deployment

### 7.1 Pattern

- **Champion**: model đang chạy live, đã proven
- **Challenger**: model mới train, chạy paper mode song song
- Cả hai cùng nhận data realtime, nhưng chỉ Champion gửi order

### 7.2 Promotion Criteria (Challenger → Champion)

Challenger phải chạy paper **≥ 2 tuần** AND đạt:
- Sharpe ≥ 1.1× Champion's
- Max DD ≤ Champion's
- Profit factor ≥ Champion's
- Statistical significance: Welch's t-test p < 0.05

### 7.3 Model Registry

```
data/models/registry/
├── champion.json          # symlink → currently live
├── challenger.json         # symlink → paper mode
├── lstm_v1.0_2026-03-15/
│   ├── model.pt
│   ├── scaler.pkl
│   ├── metadata.json       # train_date, metrics, data hash
│   └── eval_report.html
└── lstm_v1.1_2026-05-01/...
```

One-command rollback: `python scripts/rollback.py --to lstm_v1.0_2026-03-15`

---

## 8. Backtest Realism

Backtester PHẢI mô phỏng:
- **Variable spread**: lookup table theo session (Asian 1.5-2× normal)
- **Slippage**:
  - Normal entry/exit: random 0-3 points
  - News blackout window: 5-20 points
  - Hit SL: thêm 1-3 points slip
- **Commission**: $7 / lot round-turn (giả định broker)
- **Swap charges**: nếu hold qua 17:00 EST
- **Weekend gap**: detect gap > 3× ATR → simulate
- **Partial fills**: 5% chance trên lot lớn

**Sanity check**: backtest vs walk-forward live test phải khớp >85% — nếu lệch lớn, backtester có bug hoặc model overfit.

---

## 9. Streamlit Dashboard

### 9.1 4 Tabs

**Tab 1 — Live Monitor**
- Equity curve (5s refresh), open positions, current LSTM signal + RL action
- Drawdown gauge (xanh < 2%, vàng 2-4%, đỏ > 4%)
- Last 20 signals + outcome

**Tab 2 — Performance Analytics**
- Daily/Weekly/Monthly P&L, win rate, profit factor, Sharpe, Sortino, Calmar
- Trade distribution histogram
- P&L heatmap (hour × day-of-week)
- Best/worst trades

**Tab 3 — Model Health**
- LSTM confidence distribution
- Prediction calibration plot
- Feature importance (SHAP)
- Regime distribution vs training baseline
- Champion vs Challenger live comparison

**Tab 4 — Risk Console**
- Risk rule violation log
- Throttle status
- News calendar overlay
- Manual override: pause/resume, force-close

### 9.2 Telegram Alerts

- Position opened/closed (with reason)
- Drawdown threshold (warning at 2%, critical at 4%)
- Daily/weekly loss limit hit
- Circuit breaker triggered
- VPS/MT5 connection lost
- Champion/Challenger comparison weekly summary

---

## 10. Project Structure

```
trend_following_bot/
├── README.md
├── pyproject.toml
├── config/
│   ├── settings.yaml
│   └── secrets.env
├── data/
│   ├── raw/, processed/
│   └── models/registry/
├── src/
│   ├── data/        # mt5_collector, preprocessor, feature_engine
│   ├── models/      # lstm, hmm_regime, rl_agent
│   ├── envs/        # trading_env (Gymnasium)
│   ├── risk/        # risk_manager
│   ├── server/      # zmq_server, orchestrator
│   ├── dashboard/   # streamlit_app
│   ├── backtest/    # backtester với realism
│   └── utils/       # db, notifier, leakage_guard
├── mql5/
│   └── TrendFollowingEA.mq5
├── notebooks/
├── tests/
│   ├── test_features.py
│   ├── test_data_leakage.py    # critical
│   ├── test_risk_manager.py
│   ├── test_env.py
│   └── test_backtester.py
└── scripts/
    ├── train_lstm.py, train_rl.py
    ├── retrain_hmm.py
    ├── run_server.py, run_dashboard.py
    └── rollback.py, promote_challenger.py
```

---

## 11. Roadmap

| Phase | Goal | Duration |
|-------|------|----------|
| **1** | Project skeleton + MT5 connection + data collector | 1 tuần |
| **2** | Feature engineering + HMM regime + leakage tests | 1.5 tuần |
| **3** | LSTM train + walk-forward eval | 2 tuần |
| **4** | Trading env (Gymnasium) + realistic backtester | 2 tuần |
| **5** | RL agent training + curriculum learning | 2 tuần |
| **6** | Risk Manager + ZeroMQ server + MQL5 EA client | 1.5 tuần |
| **7** | Streamlit dashboard + Telegram + Champion/Challenger | 1.5 tuần |
| **8a** | **Shadow mode** — signal only, no orders (1 tháng) | 4 tuần |
| **8b** | **Paper trade** — demo account (2 tháng) | 8 tuần |
| **8c** | **Live micro** — 0.01 lot, max 1 position (1 tháng) | 4 tuần |
| **8d** | **Scale-up** — tăng lot dần dần, monitor live vs backtest | ongoing |

Total **before live micro**: ~5 tháng (vs 2 tháng plan ban đầu). Đây là cost của an toàn.

---

## 12. Testing Strategy

- **Unit tests** (mọi feature, mọi risk rule, env transitions)
- **Data leakage tests** (riêng biệt, blocking CI/CD)
- **Walk-forward backtest**: slide 6 tháng window trên 5 năm data
- **Stress test**: 2020 COVID, 2022 SPX bear, 2024 yen carry, 2025 Q1 vol
- **Sanity check**: backtest vs shadow live phải khớp > 85%
- **Live shadow mode**: 1 tháng tối thiểu

---

## 13. Success/Failure Criteria

### Promote sang Phase 8c (Live Micro)
- Sharpe > 1.0 trên paper trade 2 tháng
- Max DD < 4% trên paper
- Win rate 45-55%, Profit factor > 1.3
- Backtest vs paper deviation < 15%
- Zero critical bugs trong 2 tháng paper

### Kill criteria (rollback hoặc redesign)
- Live DD > 5% trong < 1 tháng
- Live Sharpe < 0.5 trong 3 tháng
- Backtest vs live deviation > 25%
- Circuit breaker triggered > 3 lần / tháng

---

## 14. Khoảng trống đã nhận diện (chấp nhận trong Phase 1)

- **Single LSTM model** — chưa ensemble; defer Phase 9
- **No LLM/news sentiment** — defer Phase 9
- **Single symbol** — chỉ XAU/USD; expand sau khi profitable
- **Manual retraining** — automation pipeline làm sau Phase 8b
- **No live tick-level execution** — chỉ vào lệnh tại M15 close

---

## 15. Environment & Infrastructure (confirmed)

| Item | Decision |
|------|----------|
| **VPS** | Windows, CPU-only, RAM ≥ 8GB (inference + ZeroMQ server + Streamlit) |
| **Broker** | TBD trong implementation — cần MT5 native, spread XAU < 30 pts, swap reasonable |
| **GPU** | **Không có local GPU** — xem §16 training strategy |
| **Telegram** | Personal chat (1 user) |
| **Dashboard** | Single-user, localhost |

---

## 16. CPU-Only Training Strategy (Critical Adjustment)

Không có GPU local → cần điều chỉnh training strategy đáng kể.

### 16.1 LSTM Training (chấp nhận CPU)

- LSTM 2-layer/128 units không quá nặng
- 5 năm M15 data ≈ 100k samples × 60 timesteps × 48 features
- Estimated CPU training time: **6-12 giờ trên Ryzen/i7 modern**
- **Acceptable** — chạy overnight 1-2 lần

### 16.2 RL Training (CẦN cloud GPU tạm thời)

PPO 5M timesteps trên CPU = **3-7 ngày liên tục** — không khả thi.

**Giải pháp (theo thứ tự ưu tiên):**

**Option 1 — Google Colab Pro ($10/tháng)** *(Recommended)*
- T4 GPU, đủ cho PPO
- Train RL trong notebook, export model.zip → download về VPS
- Chỉ trả tiền tháng nào cần retrain (~1-2 tháng/năm)
- **Pros**: Rẻ nhất, không cần setup
- **Cons**: 12h session limit (chia training thành chunks với checkpoint)

**Option 2 — Vast.ai / RunPod (theo giờ)**
- RTX 3090/4090 ~$0.20-0.40/giờ
- 5M timesteps ≈ 4-8 giờ → ~$2-3 cho một full train
- **Pros**: Mạnh, không session limit
- **Cons**: Cần setup Docker, billing realtime

**Option 3 — Reduce scope**
- Giảm xuống 2M timesteps (≈ 1-2 ngày CPU)
- Smaller network: [64, 64]
- **Cons**: Performance có thể kém hơn

### 16.3 Training Pipeline với Cloud

```
Local VPS (Windows CPU)         Cloud GPU (Colab/Vast)
─────────────────────           ─────────────────────
Data collection         ─────►   (transferred via Drive/SCP)
Feature engineering              Train PPO (4-8h)
Train LSTM (overnight)           Export model.zip + metadata
                        ◄─────   Download to VPS
Inference (CPU)
Live trading
```

### 16.4 Decision: Kaggle Free → Colab Pro (fallback)

**Phase 1 — Bắt đầu với Kaggle Notebooks (FREE):**
- 30h GPU/tuần (P100/T4) — đủ cho training cycle
- $0 cost trong giai đoạn dev/test
- Workflow: code trên GitHub, dataset upload Kaggle Datasets, train → download model

**Upgrade Colab Pro ($10/tháng) khi:**
- Cần > 30h GPU/tuần (vd: hyperparameter tuning)
- Cần session > 9h liên tục
- Cần persistent storage (Google Drive integration tốt hơn)

**Vast.ai/RunPod ($0.20-0.40/h) chỉ dùng khi:**
- Setup automated retraining pipeline (Phase 9+)
- Cần GPU mạnh hơn (RTX 4090) cho ensemble training

### 16.5 Training Pipeline (Kaggle workflow)

```
Local Dev / VPS                  Kaggle Notebook
────────────────                 ─────────────────
1. Develop & test code  ──────► GitHub repo
2. Export training data ──────► Kaggle Dataset (private)
                                3. Clone repo + load dataset
                                4. Train LSTM (~3-4h GPU)
                                5. Train PPO (~4-6h GPU)
                                6. Save model.pt + ppo.zip
                        ◄────── 7. Download as Kaggle Output
8. Validate locally
9. Deploy to VPS
```

---

**Next step**: Invoke `writing-plans` skill để tạo implementation plan chi tiết theo phases.
