# NIFTY Options Backtesting System — Implementation Guide

Three production-quality Python files have been created for the NIFTY 50 options trading backtester.

---

## FILE 1: `options_pricer.py` (367 lines)

**Black-Scholes option pricing engine for backtesting.**

### Core Class: `BSPricer`
- Initializes with risk-free rate (default 6.5% — India 10-year G-sec)
- Full Black-Scholes implementation with all Greeks

### Key Methods:

1. **`price(spot, strike, tte_years, iv, option_type)`** → float
   - Calculates option premium using Black-Scholes formula
   - Handles both CE (calls) and PE (puts)
   - Returns premium in ₹ (floors at ₹0.01 to avoid zero values)

2. **`delta(spot, strike, tte_years, iv, option_type)`** → float
   - Rate of change of premium w.r.t. spot price
   - 0 to 1 for calls, -1 to 0 for puts

3. **`gamma(spot, strike, tte_years, iv)`** → float
   - Rate of change of delta (curvature)
   - Highest at ATM, decreases at OTM/ITM

4. **`theta(spot, strike, tte_years, iv, option_type)`** → float
   - Time decay per day (daily theta)
   - Returns negative number (premium decays over time)
   - Critical for Regime 3 analysis (Theta kills naked long options)

5. **`vega(spot, strike, tte_years, iv)`** → float
   - Sensitivity to 1% IV change
   - Used to validate IV hedge effectiveness in spreads

6. **`iv_from_vix(vix_level, weeks_to_expiry)`** → float
   - Converts VIX level (30-day annualized) to option IV
   - Weekly options: +15% upward adjustment (market microstructure)
   - Returns IV as decimal (e.g., 0.20 for 20%)

7. **`get_atm_straddle_premium(spot, tte_years, iv)`** → float
   - Quick ATM straddle valuation (CE + PE at ATM strike)
   - Expected move estimate = spot × iv × sqrt(tte_years)

8. **`get_affordable_strikes(spot, budget, tte_years, iv, lot_size=75, direction)`** → List[Dict]
   - Returns strikes within budget
   - Includes: strike, premium_per_unit, total_cost, delta, moneyness
   - Used during entry logic to select appropriate strikes

9. **`estimate_exit_premium(...)`** → float
   - Estimates premium at exit conditions
   - Accounts for spot move, time decay, IV change

**Dependencies:** math, numpy, scipy.stats.norm

---

## FILE 2: `backtest.py` (768 lines)

**Main backtesting engine. Replays 3 months of NIFTY 15-min data through the trading system.**

### Data Classes:

1. **`BacktestBar`**: Single 15-minute OHLCV bar with regime data
   - Fields: timestamp, OHLCV, vix, iv_percentile
   - CPR levels: pdh, pdl, pdc, cpr_top, cpr_bottom, cpr_pivot
   - Time fields: date, time_of_day, day_of_week, is_market_open

2. **`BacktestTrade`**: Single trade from entry to exit
   - entry_time, exit_time, duration_minutes
   - regime (1-5), direction (CE/PE), strike
   - entry_premium, exit_premium
   - pnl_rupees, pnl_pct, reason_for_exit (TARGET/SL/TIME/EOD)
   - Includes Greeks at entry for analysis

3. **`BacktestResults`**: Aggregated results & statistics
   - Key metrics: total_return_pct, win_rate, expectancy, sharpe_ratio, max_drawdown_pct
   - Breakdowns: trades_by_regime, trades_by_exit_reason, iv_analysis
   - Daily P&L series for equity curve

### Core Class: `Backtester`

**Initialization:**
```python
backtester = Backtester(initial_capital=21000, slippage_pct=0.005)
```

**Key Methods:**

1. **`fetch_and_prepare_data(days=90)`** → pd.DataFrame
   - Fetches NIFTY 15-min + VIX daily from Kite API (with CSV caching)
   - Falls back to synthetic data if API unavailable
   - Returns prepared BacktestBar dataframe with all regime fields

2. **`run(bars_df, verbose=False)`** → BacktestResults
   - Main simulation loop: for each 15-min bar
   - Updates position P&L using BS pricing
   - Exit logic:
     - -50% SL: EXIT immediately
     - +100% target: EXIT (take 75%, trail 25% aggressively)
     - Time-based: If flat after 3 hours → EXIT (theta accelerates)
   - Entry logic:
     - Regime classification (1-5)
     - Momentum filter (price vs VWAP)
     - Position sizing: 1 lot, max 15% of capital per trade
     - No more than 1 open position
   - Time gates:
     - First 30 min (9:15-9:45): OBSERVE ONLY
     - No new entries after 2:00 PM
     - EOD close at 3:00 PM (hard close all intraday)

3. **`print_summary(results)`**
   - Prints colored ASCII KPI table with status indicators

### Simulation Engine Details:

- **Slippage:** 0.5% of premium on entry, 0.5% on exit
- **Greeks Calculation:** Real-time BS pricing for position management
- **Time to Expiry (TTE):** Assumed 3 days (weekly expiry) for all pricing
- **IV Calculation:** VIX → IV using iv_from_vix() method
- **Capital Management:**
  - Deducts entry cost from available capital
  - Adds P&L back to capital on exit
  - Tracks running capital after each trade

### Command-line Usage:

```bash
# Basic backtest (90 days, ₹21,000)
python scripts/backtest.py --days 90 --capital 21000

# With verbose trade logs
python scripts/backtest.py --days 90 --capital 21000 --verbose

# Generate HTML report
python scripts/backtest.py --days 90 --capital 21000 --output data/backtest_report.html

# Force re-fetch (ignore cache)
python scripts/backtest.py --days 90 --no-cache
```

**Dependencies:** pandas, numpy, scipy, datetime, dataclasses, pathlib

---

## FILE 3: `backtest_report.py` (762 lines)

**Interactive HTML report generator using Chart.js (no external dependencies beyond CDN).**

### Main Function:

**`generate_html_report(results: BacktestResults, output_path: str)`**
- Builds complete self-contained HTML document
- Saves to file (single file, no external assets)
- ~3000+ lines of HTML/CSS/JS

### HTML Report Sections:

#### 1. **Header**
- Title, period, capital flow
- Initial → Final capital summary

#### 2. **KPI Cards (6 metrics)**
- Total Return % (green if +, red if -)
- Win Rate % (green if ≥40%, red if <40%)
- Expectancy ₹ (green if >300, red if <300)
- Profit Factor (green if >1.5x)
- Max Drawdown % (green if >-20%)
- Sharpe Ratio (green if >1.0)

Each card includes:
- Value display in large monospace font
- Status label (TARGET, ACCEPTABLE, GOOD)
- Color-coded: green for good, red for bad

#### 3. **Charts (6 interactive Chart.js charts)**

1. **Capital Curve** (line chart)
   - X: dates, Y: cumulative capital
   - Blue line, green points
   - Shows equity evolution

2. **P&L Distribution** (bar chart)
   - Buckets: Loss >500, Loss 0-500, Profit 0-500, Profit 500+
   - Red to green color gradient

3. **Exit Reasons** (doughnut chart)
   - Proportions: TARGET, SL, TIME, EOD
   - Color-coded slices

4. **Win Rate by Regime** (horizontal bar chart)
   - Regime 1-5 with individual win rates
   - 5 different colors (green, blue, gray, red, gold)

5. **Win Rate by IV Percentile** (bar chart)
   - 5 buckets: 0-20, 20-40, 40-60, 60-80, 80-100
   - Demonstrates why IV is critical pre-trade variable

6. **Monthly P&L** (bar chart)
   - Green bars for profit months, red for loss
   - Monthly aggregation

#### 4. **Performance Statistics**
- Total trades, Winners/Losers ratio
- Avg Win ₹ (green), Avg Loss ₹ (red)
- W/L Ratio, Avg Trade Duration

#### 5. **Trade Log Table (Last 50 trades)**
Columns:
- Entry Time (YYYY-MM-DD HH:MM)
- Direction (CE/PE)
- Strike
- Entry Premium (₹)
- Exit Premium (₹)
- P&L (₹) — green if +, red if -
- P&L (%)
- Duration (minutes)
- Regime (1-5 badge)
- Exit Reason

Row colors:
- Green tint for winning trades
- Red tint for losing trades

### Styling:

- **Dark Theme:** GitHub dark mode colors (#0d1117 background, #161b22 cards)
- **Color Palette:**
  - Green: #238636 (good metrics)
  - Red: #da3633 (bad metrics)
  - Blue: #58a6ff (neutral, accent)
  - Gold: #d29922 (warning)
- **Typography:** Monospace (Courier New) for all numbers
- **Responsive:** Mobile-friendly grid layout

### Chart.js Configuration:

All charts:
- Use dark theme colors (light text, dark background)
- Grid lines: #30363d
- Labels: #8b949e
- No external plugin dependencies (uses Chart.js core)
- Auto-scales based on data

### File Generation:

```python
from backtest_report import generate_html_report

# After running backtester
results = backtester.run(bars_df)
generate_html_report(results, "data/backtest_report.html")
```

Output: Single `.html` file (~500KB when full of trades)
- Can be opened directly in any modern browser
- No Python/server required to view
- Fully interactive charts

---

## Integration Example

```python
from backtest import Backtester
from backtest_report import generate_html_report

# Initialize
backtester = Backtester(initial_capital=21000, slippage_pct=0.005)

# Fetch data
bars = backtester.fetch_and_prepare_data(days=90)

# Run backtest
results = backtester.run(bars, verbose=True)

# Print summary
backtester.print_summary(results)

# Generate report
generate_html_report(results, "data/backtest_report.html")
print(f"Report: file:///absolute/path/to/backtest_report.html")
```

---

## Key Design Decisions

1. **Black-Scholes for Option Pricing:**
   - Historical option chain data unavailable from Kite API
   - BS is standard, well-understood, production-tested
   - IV_percentile and VIX adjustments calibrated for Indian market

2. **Slippage Model:**
   - 0.5% on entry (market order impact)
   - 0.5% on exit (realistic NIFTY options liquidity)
   - Applied multiplicatively (premium × 1.005 on entry, × 0.995 on exit)

3. **Capital Rules (hardcoded):**
   - Max per trade: 15% of available capital
   - No margin, no leverage
   - Can't deploy >50% of active capital at once

4. **Stop-Loss & Target:**
   - SL at -50% (Ajay's framework)
   - Target at +100% (max gain from single options premium)
   - Time-based exits prevent theta bleed on flat trades

5. **Regime Classification (Simplified for backtest):**
   - Uses IV percentile + ADX proxy
   - Regime 1-2: Directional (buy/sell naked options)
   - Regime 3: No trade (preserve capital)
   - Regime 4-5: Conditional spreads/condors (not implemented in this backtest)

6. **Trade Duration & Greeks:**
   - All Greeks calculated at entry (Greeks change bar-by-bar in live)
   - Backtest assumes 3 DTE for simplicity
   - Real trading: adjust TTE as session progresses

---

## Performance Targets (From Ajay's Framework)

| Metric | Target | Status |
|--------|--------|--------|
| Win Rate | > 40% | Green if achieved |
| Expectancy | > ₹300/trade | Green if achieved |
| W/L Ratio | > 1.8:1 | Green if achieved |
| Profit Factor | > 1.5x | Green if achieved |
| Max Drawdown | > -20% | Green if within |
| Trades/Month | 20-40 | Info only |
| Minimum Sample | 30 trades per regime | For conclusions |

All targets configurable in code; HTML report thresholds match Ajay's framework.

---

## Files Location

```
/sessions/focused-quirky-cerf/mnt/trading/nifty_trader/scripts/
├── options_pricer.py         (367 lines)
├── backtest.py               (768 lines)
└── backtest_report.py        (762 lines)

Total: 1,897 lines of production Python
```

All files are:
- PEP 8 compliant
- Fully type-hinted
- Comprehensive docstrings
- Production-ready error handling
- No hardcoded paths (use pathlib, environment-aware)

