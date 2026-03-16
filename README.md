# NIFTY Auto-Trader 🤖📈
**Ajay's Fully Automated NIFTY 50 Options Trading System**

> *"Regime first, strategy second. Capital preservation over speculation."*

---

## What This Is

A fully autonomous options trading bot for NIFTY 50, starting with ₹1,800 and designed to grow intelligently — adapting its own parameters from every trade it makes.

**Capital Journey:** ₹1,800 → ₹5,000 (Survival) → ₹15,000 (Growth) → ₹50,000 (Momentum) → ₹2,00,000+ (Seller Mode)

---

## Architecture Overview

```
main.py (Orchestrator)
│
├── core/
│   ├── kite_client.py        → Kite Connect API wrapper
│   ├── data_feed.py          → Real-time data + option chain
│   ├── technical.py          → FVG, Order Blocks, ADX, BBands, EMA, RSI, VWAP
│   ├── regime_classifier.py  → 5-regime HMM + rule-based classifier
│   ├── strategy.py           → Strike selection + entry evaluation
│   ├── risk_manager.py       → Capital rules + SL enforcement
│   ├── order_manager.py      → Order lifecycle + Kite execution
│   └── performance.py        → SQLite trade journal + analytics
│
├── ml/
│   ├── hmm_model.py          → GaussianHMM for regime detection
│   └── parameter_optimizer.py→ ML-driven parameter optimization
│
├── adaptive/
│   ├── rule_adapter.py       → Rule-based parameter adaptation
│   └── hybrid_optimizer.py   → Combines rule + ML adaptation
│
├── notifications/
│   └── telegram_notifier.py  → Trade alerts via Telegram bot
│
└── config/
    ├── config.yaml           → All parameters
    └── params.json           → Adaptive params (auto-updated)
```

---

## The 5 Market Regimes

| # | Regime | IV%ile | ADX | Strategy |
|---|--------|--------|-----|----------|
| 1 | **Trending + Low IV** | <30 | >25 | ATM/1-OTM Directional Buy ✅ |
| 2 | **Trending + High IV** | >60 | >25 | Debit Spread |
| 3 | **Range + Low IV** | <25 | <20 | **NO TRADE** |
| 4 | **Range + High IV** | >60 | <20 | Iron Condor (₹2L+ only) |
| 5 | **Event-driven** | >70 | Any | Pre: Straddle / Post: Directional |

---

## Capital Stages

| Stage | Capital | Trades/Day | Min Signals | Regimes |
|-------|---------|-----------|-------------|---------|
| Survival | ₹1,800–5,000 | 1 | 5/5 | Regime 1 only |
| Growth | ₹5,000–15,000 | 2 | 4/7 | 1, 2, 5 |
| Momentum | ₹15k–50k | 2 | 3/7 | 1, 2, 4, 5 |
| Accumulate | ₹50k–2L | 3 | 3/7 | All |
| **Seller** | **₹2L+** | 3 | 3/7 | **Iron Condors** |

---

## Technical Edge

- **FVG (Fair Value Gaps)** — Detects institutional imbalances as entry zones
- **Order Blocks** — Finds last opposing candle before impulse moves
- **HMM Regime Classification** — Learns regime transitions from market behavior
- **Adaptive Parameters** — Bot adjusts its own confidence thresholds, position sizes, and IV limits based on every trade
- **Max Pain** — Uses aggregate OI to identify likely weekly expiry level

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up credentials
```bash
cp .env.example .env
# Edit .env with your Kite API key + Telegram token
```

### 3. Subscribe to Kite Connect
- Go to https://kite.trade → Create app → ₹500/month
- Copy API Key and API Secret to `.env`

### 4. Create Telegram Bot
- Message @BotFather on Telegram → `/newbot`
- Copy token to `.env`
- Message @userinfobot to get your chat_id

### 5. Paper trade first (recommended)
```bash
python main.py --paper
```

### 6. Go live
```bash
python main.py
```

---

## Hard Rules (Baked Into Code)

1. ❌ Reserve capital (40%) is NEVER touched
2. 🛑 Daily loss > 10% → STOP for the day
3. 🛑 2 consecutive stop-losses → STOP for the day
4. ⏰ 3:00 PM → HARD CLOSE all positions, no exceptions
5. ❌ No new entries after 2:00 PM
6. ❌ No averaging down on options
7. ⏰ Position flat/losing after 3 hours → EXIT (theta kills you)
8. ❌ IV%ile > 60 → no naked option buys

---

## Adaptive Intelligence

Every 5 trades, the bot updates its own parameters:

**Rule-based layer (always active):**
- Win rate < 30% → raise confidence threshold
- 3 consecutive SLs → reduce position size by 25%
- Regime win rate < 25% → disable that regime for 20 trades

**ML layer (activates after 30 trades):**
- RandomForest trained on 11 trade features
- Predicts win probability for each potential trade
- Adjusts IV threshold, confidence requirements based on what actually works

---

## GitHub Setup

```bash
chmod +x scripts/setup_github.sh
./scripts/setup_github.sh
```

---

## Project Philosophy

> Built by an Architect-trader who believes in iterative improvisation.
> The system starts small, watches everything, learns from every trade,
> and compounds knowledge the same way it compounds capital.

*₹1,800 is not a limitation. It's a starting point.*
