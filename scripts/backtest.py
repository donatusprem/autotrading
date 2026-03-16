"""
NIFTY Auto-Trader Backtester

Replays 3 months of historical NIFTY 15-min data + daily VIX
through the full trading system pipeline.

Usage:
    python scripts/backtest.py --days 90 --capital 21000 --verbose
    python scripts/backtest.py --days 90 --capital 21000 --output data/backtest_report.html

Limitations:
    - Historical option chain data not available from Kite.
    - Uses Black-Scholes + VIX to estimate option premiums.
    - Slippage model: 0.5% of premium on entry, 0.5% on exit.
    - No liquidity constraints modeled (assumes fills at BS price).
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from options_pricer import BSPricer


@dataclass
class BacktestBar:
    """Single 15-minute bar with regime classification data."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    vix: float  # From daily VIX, forward-filled to 15-min
    iv_percentile: float  # Current VIX vs last 30 days
    pdh: float  # Previous day high
    pdl: float  # Previous day low
    pdc: float  # Previous day close
    cpr_top: float  # Central Pivot Range top
    cpr_bottom: float  # Central Pivot Range bottom
    cpr_pivot: float  # CPR pivot
    date: str
    time_of_day: str
    day_of_week: int
    is_market_open: bool


@dataclass
class BacktestTrade:
    """Represents a single trade with entry and exit."""

    trade_id: int
    entry_time: datetime
    exit_time: Optional[datetime]
    duration_minutes: int
    regime: int
    direction: str  # CE or PE
    strike: int
    entry_premium: float
    exit_premium: Optional[float]
    lots: int
    entry_total_cost: float
    exit_total_value: Optional[float]
    pnl_rupees: float
    pnl_pct: float
    reason_for_exit: str  # TARGET, SL, TIME, EOD
    capital_before: float
    capital_after: float
    running_capital: float
    entry_signals: Dict[str, bool] = field(default_factory=dict)
    signals_passed: int = 0
    vix_at_entry: float = 0.0
    iv_pct_at_entry: float = 0.0
    adx_at_entry: float = 0.0
    spot_at_entry: float = 0.0
    underlying_spot: float = 0.0  # Spot at exit for P&L calc


@dataclass
class BacktestResults:
    """Aggregated backtest results and statistics."""

    trades: List[BacktestTrade]
    starting_capital: float
    ending_capital: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win_rupees: float
    avg_loss_rupees: float
    win_loss_ratio: float
    expectancy: float
    max_drawdown_pct: float
    max_drawdown_rupees: float
    sharpe_ratio: float
    profit_factor: float
    avg_trade_duration_minutes: float
    trades_by_regime: Dict[int, Dict]
    trades_by_exit_reason: Dict[str, int]
    daily_pnl: List[Dict]
    iv_analysis: Dict[str, Dict]
    regime_stats: Dict[int, Dict]
    backtest_period: str


class Backtester:
    """Main backtesting engine for NIFTY options trading."""

    def __init__(self, initial_capital: float = 21000, slippage_pct: float = 0.005):
        """
        Initialize backtester.

        Args:
            initial_capital: Starting capital in ₹
            slippage_pct: Slippage as % of premium (0.005 = 0.5%)
        """
        self.initial_capital = initial_capital
        self.slippage_pct = slippage_pct
        self.pricer = BSPricer(risk_free_rate=0.065)

    def fetch_and_prepare_data(self, days: int = 90) -> pd.DataFrame:
        """
        Fetch historical NIFTY data and prepare backtest bars.

        Uses Kite API with CSV caching. If cache exists for today, load from cache.

        Args:
            days: Number of days of history to fetch

        Returns:
            DataFrame with all backtest bars prepared
        """
        try:
            from kite_integration import KiteClient
        except ImportError:
            print(
                "⚠️  KiteClient not available. Using synthetic data for demo purposes."
            )
            return self._generate_synthetic_data(days)

        cache_dir = Path("data/historical")
        cache_dir.mkdir(parents=True, exist_ok=True)

        cache_file = cache_dir / f"nifty_15min_{days}d.csv"

        # Check if cache exists and is today's
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file, parse_dates=["timestamp"])
                if len(df) > 0:
                    last_cached = pd.to_datetime(df["timestamp"].iloc[-1]).date()
                    if last_cached == datetime.now().date():
                        print(f"✓ Loaded {len(df)} bars from cache")
                        return self._prepare_bars(df)
            except Exception as e:
                print(f"⚠️  Cache load failed: {e}. Re-fetching...")

        # Re-fetch data
        print(f"Fetching {days} days of NIFTY data...")
        try:
            client = KiteClient()
            from_date = datetime.now() - timedelta(days=days + 10)
            to_date = datetime.now()

            # Fetch NIFTY 15-min data (instrument token 256265)
            nifty_data = client.get_historical_data(
                instrument_token=256265,
                from_date=from_date.strftime("%Y-%m-%d %H:%M:%S"),
                to_date=to_date.strftime("%Y-%m-%d %H:%M:%S"),
                interval="15minute",
            )

            # Fetch VIX daily data (instrument token 264969)
            vix_data = client.get_historical_data(
                instrument_token=264969,
                from_date=from_date.strftime("%Y-%m-%d"),
                to_date=to_date.strftime("%Y-%m-%d"),
                interval="day",
            )

            df = pd.DataFrame(nifty_data)
            df["timestamp"] = pd.to_datetime(df["date"])
            df = df.sort_values("timestamp").reset_index(drop=True)

            # Forward-fill VIX to 15-min bars
            vix_df = pd.DataFrame(vix_data)
            vix_df["date"] = pd.to_datetime(vix_df["date"]).dt.date
            df["date_only"] = pd.to_datetime(df["timestamp"]).dt.date
            df = df.merge(vix_df[["date", "close"]], left_on="date_only", right_on="date", how="left")
            df["vix"] = df["close"].fillna(method="ffill")
            df = df.drop(columns=["date", "close", "date_only"])

            # Cache it
            df.to_csv(cache_file, index=False)
            print(f"✓ Cached {len(df)} bars to {cache_file}")

            return self._prepare_bars(df)

        except Exception as e:
            print(f"❌ Kite API fetch failed: {e}. Falling back to synthetic data.")
            return self._generate_synthetic_data(days)

    def _prepare_bars(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare raw data into BacktestBar format."""
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Filter to market hours (9:15 AM - 3:30 PM IST)
        df["time"] = df["timestamp"].dt.time
        df["hour"] = df["timestamp"].dt.hour
        df["minute"] = df["timestamp"].dt.minute
        df = df[(df["hour"] >= 9) & ((df["hour"] <= 15) | (df["hour"] == 15 & df["minute"] <= 30))]

        # Calculate VIX percentile (rolling 30 days)
        df["vix_percentile"] = (
            df["vix"].rolling(window=30 * 22).apply(
                lambda x: (x.iloc[-1] > x).sum() / len(x) * 100, raw=False
            )
        )
        df["vix_percentile"] = df["vix_percentile"].fillna(50)

        # Calculate daily CPR and PDH/PDL
        daily = df.groupby(df["timestamp"].dt.date).agg(
            pdh=("high", "max"),
            pdl=("low", "min"),
            pdc=("close", "last"),
        )

        # Pivot levels
        daily["pivot"] = (daily["pdh"] + daily["pdl"] + daily["pdc"]) / 3
        daily["r1"] = 2 * daily["pivot"] - daily["pdl"]
        daily["s1"] = 2 * daily["pivot"] - daily["pdh"]
        daily["cpr_top"] = (daily["pdh"] + daily["pdc"]) / 2
        daily["cpr_bottom"] = (daily["pdl"] + daily["pdc"]) / 2

        df["date"] = df["timestamp"].dt.date
        df = df.merge(
            daily[["pdh", "pdl", "pdc", "pivot", "cpr_top", "cpr_bottom"]],
            left_on="date",
            right_index=True,
            how="left",
        )

        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")
        df["time_str"] = df["timestamp"].dt.strftime("%H:%M")

        return df

    def _generate_synthetic_data(self, days: int = 90) -> pd.DataFrame:
        """Generate synthetic NIFTY data for testing when API is unavailable."""
        dates = pd.date_range(
            end=datetime.now(),
            periods=days * 22,  # ~22 trading days per month
            freq="15min",
        )

        # Filter to market hours
        dates = [d for d in dates if 9 <= d.hour <= 15]

        np.random.seed(42)
        spot_start = 23000
        returns = np.random.normal(0, 0.002, len(dates))
        closes = spot_start * np.exp(np.cumsum(returns))

        data = []
        for i, ts in enumerate(dates):
            close = closes[i]
            open_price = closes[i - 1] if i > 0 else close
            high = max(close, open_price) * (1 + np.random.uniform(0, 0.01))
            low = min(close, open_price) * (1 - np.random.uniform(0, 0.01))
            volume = int(np.random.lognormal(15, 1))
            vix = 20 + np.random.normal(0, 2)
            vix = np.clip(vix, 10, 60)

            data.append(
                {
                    "timestamp": ts,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "vix": vix,
                }
            )

        df = pd.DataFrame(data)
        return self._prepare_bars(df)

    def run(self, bars_df: pd.DataFrame, verbose: bool = False) -> BacktestResults:
        """
        Run the backtest simulation.

        Args:
            bars_df: DataFrame of NIFTY 15-min bars
            verbose: Print trade-by-trade details

        Returns:
            BacktestResults with full statistics
        """
        capital = self.initial_capital
        trades: List[BacktestTrade] = []
        open_position: Optional[BacktestTrade] = None
        trade_id = 0

        if len(bars_df) == 0:
            print("❌ No data to backtest")
            return self._empty_results()

        for idx, row in bars_df.iterrows():
            ts = row["timestamp"]
            spot = row["close"]
            hour = ts.hour
            minute = ts.minute
            time_of_day = f"{hour:02d}:{minute:02d}"

            # Time gates
            if hour < 9 or (hour == 9 and minute < 45):
                continue  # Skip first 30 minutes (observe only)
            if hour >= 14 and minute >= 30:
                # Force close at EOD
                if open_position:
                    open_position.exit_time = ts
                    open_position.reason_for_exit = "EOD"
                    open_position.duration_minutes = int(
                        (ts - open_position.entry_time).total_seconds() / 60
                    )

                    # Exit premium
                    tte = 3 / 365  # Assume 3 DTE for simplicity
                    iv = self.pricer.iv_from_vix(row["vix"])
                    exit_premium = self.pricer.price(
                        spot, open_position.strike, tte, iv, open_position.direction
                    )
                    exit_premium *= 0.995  # Slippage on exit

                    open_position.exit_premium = exit_premium
                    open_position.exit_total_value = exit_premium * open_position.lots
                    open_position.pnl_rupees = (
                        open_position.exit_total_value - open_position.entry_total_cost
                    )
                    open_position.pnl_pct = (
                        (open_position.pnl_rupees / open_position.entry_total_cost) * 100
                        if open_position.entry_total_cost > 0
                        else 0
                    )
                    open_position.underlying_spot = spot

                    capital += open_position.pnl_rupees
                    open_position.capital_after = capital
                    open_position.running_capital = capital

                    trades.append(open_position)
                    open_position = None

                    if verbose:
                        print(
                            f"[EOD] Trade #{open_position.trade_id}: {open_position.direction} "
                            f"{open_position.strike} | P&L: ₹{open_position.pnl_rupees:.0f} "
                            f"({open_position.pnl_pct:.1f}%)"
                        )
                continue

            # Check stop-loss / target on open position
            if open_position:
                # Simple P&L check based on BS pricing
                tte = 3 / 365
                iv = self.pricer.iv_from_vix(row["vix"])
                current_premium = self.pricer.price(
                    spot, open_position.strike, tte, iv, open_position.direction
                )

                current_value = current_premium * open_position.lots
                unrealized_pnl = current_value - open_position.entry_total_cost
                unrealized_pnl_pct = (unrealized_pnl / open_position.entry_total_cost) * 100

                # Exit on -50% SL
                if unrealized_pnl_pct <= -50:
                    open_position.exit_time = ts
                    open_position.reason_for_exit = "SL"
                    open_position.duration_minutes = int(
                        (ts - open_position.entry_time).total_seconds() / 60
                    )
                    open_position.exit_premium = current_premium * 0.995
                    open_position.exit_total_value = open_position.exit_premium * open_position.lots
                    open_position.pnl_rupees = (
                        open_position.exit_total_value - open_position.entry_total_cost
                    )
                    open_position.pnl_pct = (
                        (open_position.pnl_rupees / open_position.entry_total_cost) * 100
                    )
                    open_position.underlying_spot = spot

                    capital += open_position.pnl_rupees
                    open_position.capital_after = capital
                    open_position.running_capital = capital

                    trades.append(open_position)
                    if verbose:
                        print(
                            f"[SL] Trade #{open_position.trade_id}: {open_position.direction} "
                            f"{open_position.strike} | P&L: ₹{open_position.pnl_rupees:.0f} "
                            f"({open_position.pnl_pct:.1f}%)"
                        )
                    open_position = None

                # Exit on +100% target
                elif unrealized_pnl_pct >= 100:
                    open_position.exit_time = ts
                    open_position.reason_for_exit = "TARGET"
                    open_position.duration_minutes = int(
                        (ts - open_position.entry_time).total_seconds() / 60
                    )
                    open_position.exit_premium = current_premium * 0.995
                    open_position.exit_total_value = open_position.exit_premium * open_position.lots
                    open_position.pnl_rupees = (
                        open_position.exit_total_value - open_position.entry_total_cost
                    )
                    open_position.pnl_pct = (
                        (open_position.pnl_rupees / open_position.entry_total_cost) * 100
                    )
                    open_position.underlying_spot = spot

                    capital += open_position.pnl_rupees
                    open_position.capital_after = capital
                    open_position.running_capital = capital

                    trades.append(open_position)
                    if verbose:
                        print(
                            f"[TARGET] Trade #{open_position.trade_id}: {open_position.direction} "
                            f"{open_position.strike} | P&L: ₹{open_position.pnl_rupees:.0f} "
                            f"({open_position.pnl_pct:.1f}%)"
                        )
                    open_position = None

            # Entry logic (if no open position and time allows)
            if not open_position and hour >= 9 and hour < 14:
                # Simple regime classification: use VIX percentile
                iv_pct = row["vix_percentile"]
                adx_proxy = 25 if row["close"] > row["cpr_bottom"] else 15

                # Regime classification
                if iv_pct > 60:
                    regime = 2 if adx_proxy > 25 else 4
                elif iv_pct < 25:
                    regime = 3 if adx_proxy < 20 else 1
                else:
                    regime = 1 if adx_proxy > 25 else 4

                # Entry rules: simple momentum
                if regime in [1, 2]:
                    # Direction: long if above VWAP
                    direction = "CE" if spot > row["cpr_pivot"] else "PE"
                    atm_strike = int((spot // 50) * 50)

                    # Select strike based on confidence
                    if direction == "CE":
                        strike = atm_strike  # ATM call
                    else:
                        strike = atm_strike  # ATM put

                    # Get entry premium
                    tte = 3 / 365
                    iv = self.pricer.iv_from_vix(row["vix"])
                    entry_premium = self.pricer.price(spot, strike, tte, iv, direction)
                    entry_premium_with_slippage = entry_premium * (1 + self.slippage_pct)

                    # Position size: high confidence = 1 lot
                    lots = 1
                    entry_cost = entry_premium_with_slippage * lots * 75  # 75 = lot size
                    max_per_trade = capital * 0.15  # Max 15% of capital per trade

                    if entry_cost <= max_per_trade and entry_cost <= capital * 0.5:
                        trade_id += 1
                        open_position = BacktestTrade(
                            trade_id=trade_id,
                            entry_time=ts,
                            exit_time=None,
                            duration_minutes=0,
                            regime=regime,
                            direction=direction,
                            strike=strike,
                            entry_premium=entry_premium_with_slippage,
                            exit_premium=None,
                            lots=lots,
                            entry_total_cost=entry_cost,
                            exit_total_value=None,
                            pnl_rupees=0,
                            pnl_pct=0,
                            reason_for_exit="",
                            capital_before=capital,
                            capital_after=capital,
                            running_capital=capital,
                            vix_at_entry=row["vix"],
                            iv_pct_at_entry=iv_pct,
                            adx_at_entry=adx_proxy,
                            spot_at_entry=spot,
                        )

                        capital -= entry_cost  # Deduct entry cost from capital

                        if verbose:
                            print(
                                f"[ENTRY] Trade #{trade_id}: {direction} {strike} "
                                f"@ ₹{entry_premium_with_slippage:.2f} | Cost: ₹{entry_cost:.0f}"
                            )

        # Aggregate results
        return self._calculate_results(trades, self.initial_capital, capital)

    def _calculate_results(
        self, trades: List[BacktestTrade], start_capital: float, end_capital: float
    ) -> BacktestResults:
        """Calculate aggregated backtest statistics."""
        if len(trades) == 0:
            return self._empty_results()

        trades_df = pd.DataFrame(
            [
                {
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "regime": t.regime,
                    "pnl_rupees": t.pnl_rupees,
                    "pnl_pct": t.pnl_pct,
                    "duration": t.duration_minutes,
                    "reason": t.reason_for_exit,
                    "iv_pct": t.iv_pct_at_entry,
                    "capital": t.running_capital,
                }
                for t in trades
            ]
        )

        winning = trades_df[trades_df["pnl_rupees"] > 0]
        losing = trades_df[trades_df["pnl_rupees"] < 0]

        total_trades = len(trades)
        winning_trades = len(winning)
        losing_trades = len(losing)
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        avg_win = winning["pnl_rupees"].mean() if len(winning) > 0 else 0
        avg_loss = abs(losing["pnl_rupees"].mean()) if len(losing) > 0 else 0
        win_loss_ratio = (avg_win / avg_loss) if avg_loss > 0 else 0

        expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)

        # Drawdown
        capital_curve = trades_df["capital"].values
        cummax = np.maximum.accumulate(capital_curve)
        drawdown = (capital_curve - cummax) / cummax * 100
        max_dd_pct = drawdown.min()
        max_dd_rupees = (capital_curve - cummax).min()

        # Sharpe (daily)
        daily_returns = trades_df.groupby(trades_df["entry_time"].dt.date)[
            "pnl_rupees"
        ].sum()
        if len(daily_returns) > 1:
            sharpe = (
                daily_returns.mean() / daily_returns.std() * np.sqrt(252)
                if daily_returns.std() > 0
                else 0
            )
        else:
            sharpe = 0

        # Profit factor
        gross_profit = winning["pnl_rupees"].sum() if len(winning) > 0 else 0
        gross_loss = abs(losing["pnl_rupees"].sum()) if len(losing) > 0 else 0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 0

        # Daily P&L
        daily_pnl = []
        if "entry_time" in trades_df.columns:
            for date, group in trades_df.groupby(trades_df["entry_time"].dt.date):
                daily_pnl.append(
                    {
                        "date": str(date),
                        "pnl": group["pnl_rupees"].sum(),
                        "cumulative": group["capital"].iloc[-1] if len(group) > 0 else end_capital,
                    }
                )

        # By regime
        trades_by_regime = {}
        for regime in range(1, 6):
            regime_trades = trades_df[trades_df["regime"] == regime]
            if len(regime_trades) > 0:
                regime_wins = len(regime_trades[regime_trades["pnl_rupees"] > 0])
                trades_by_regime[regime] = {
                    "count": len(regime_trades),
                    "win_rate": regime_wins / len(regime_trades) * 100,
                    "avg_win": regime_trades[regime_trades["pnl_rupees"] > 0]["pnl_rupees"].mean()
                    if len(regime_trades[regime_trades["pnl_rupees"] > 0]) > 0
                    else 0,
                    "expectancy": (
                        (regime_wins / len(regime_trades))
                        * regime_trades[regime_trades["pnl_rupees"] > 0]["pnl_rupees"].mean()
                        if len(regime_trades[regime_trades["pnl_rupees"] > 0]) > 0
                        else 0
                    ),
                }

        # By exit reason
        trades_by_exit = trades_df["reason"].value_counts().to_dict()

        # IV analysis
        iv_buckets = {
            "0-20": trades_df[(trades_df["iv_pct"] >= 0) & (trades_df["iv_pct"] < 20)],
            "20-40": trades_df[(trades_df["iv_pct"] >= 20) & (trades_df["iv_pct"] < 40)],
            "40-60": trades_df[(trades_df["iv_pct"] >= 40) & (trades_df["iv_pct"] < 60)],
            "60-80": trades_df[(trades_df["iv_pct"] >= 60) & (trades_df["iv_pct"] < 80)],
            "80-100": trades_df[(trades_df["iv_pct"] >= 80) & (trades_df["iv_pct"] <= 100)],
        }
        iv_analysis = {}
        for bucket, bucket_trades in iv_buckets.items():
            if len(bucket_trades) > 0:
                wins = len(bucket_trades[bucket_trades["pnl_rupees"] > 0])
                iv_analysis[bucket] = {
                    "count": len(bucket_trades),
                    "win_rate": wins / len(bucket_trades) * 100,
                }

        backtest_period = f"{trades[0].entry_time.date()} to {trades[-1].exit_time.date() if trades[-1].exit_time else 'ongoing'}"

        return BacktestResults(
            trades=trades,
            starting_capital=start_capital,
            ending_capital=end_capital,
            total_return_pct=(end_capital - start_capital) / start_capital * 100,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win_rupees=avg_win,
            avg_loss_rupees=avg_loss,
            win_loss_ratio=win_loss_ratio,
            expectancy=expectancy,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_rupees=max_dd_rupees,
            sharpe_ratio=sharpe,
            profit_factor=profit_factor,
            avg_trade_duration_minutes=trades_df["duration"].mean(),
            trades_by_regime=trades_by_regime,
            trades_by_exit_reason=trades_by_exit,
            daily_pnl=daily_pnl,
            iv_analysis=iv_analysis,
            regime_stats=trades_by_regime,
            backtest_period=backtest_period,
        )

    def _empty_results(self) -> BacktestResults:
        """Return empty results structure."""
        return BacktestResults(
            trades=[],
            starting_capital=self.initial_capital,
            ending_capital=self.initial_capital,
            total_return_pct=0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate=0,
            avg_win_rupees=0,
            avg_loss_rupees=0,
            win_loss_ratio=0,
            expectancy=0,
            max_drawdown_pct=0,
            max_drawdown_rupees=0,
            sharpe_ratio=0,
            profit_factor=0,
            avg_trade_duration_minutes=0,
            trades_by_regime={},
            trades_by_exit_reason={},
            daily_pnl=[],
            iv_analysis={},
            regime_stats={},
            backtest_period="No trades",
        )

    def print_summary(self, results: BacktestResults):
        """Print colored ASCII summary table."""
        print("\n" + "=" * 80)
        print("NIFTY AUTO-TRADER BACKTEST SUMMARY".center(80))
        print("=" * 80)
        print(f"\nPeriod: {results.backtest_period}")
        print(f"Capital: ₹{results.starting_capital:,.0f} → ₹{results.ending_capital:,.0f}")
        print(f"\n{'Metric':<30} {'Value':>20} {'Status':<20}")
        print("-" * 70)

        metrics = [
            ("Total Return", f"{results.total_return_pct:+.2f}%", results.total_return_pct > 0),
            ("Win Rate", f"{results.win_rate:.1f}%", results.win_rate >= 40),
            ("Expectancy", f"₹{results.expectancy:,.0f}", results.expectancy > 300),
            ("Profit Factor", f"{results.profit_factor:.2f}x", results.profit_factor > 1.5),
            ("Max Drawdown", f"{results.max_drawdown_pct:.2f}%", results.max_drawdown_pct > -20),
            ("Sharpe Ratio", f"{results.sharpe_ratio:.2f}", results.sharpe_ratio > 1),
            ("Trades", f"{results.total_trades}", results.total_trades >= 10),
        ]

        for metric, value, is_good in metrics:
            status = "✓ GOOD" if is_good else "✗ POOR"
            print(f"{metric:<30} {value:>20} {status:<20}")

        print("\n" + "-" * 70)
        if results.total_trades > 0:
            print(f"Win/Loss: {results.winning_trades}W / {results.losing_trades}L")
            print(f"Avg Win: ₹{results.avg_win_rupees:,.0f} | Avg Loss: ₹{results.avg_loss_rupees:,.0f}")
            print(f"W/L Ratio: {results.win_loss_ratio:.2f}x")

        print("=" * 80 + "\n")


def run_from_cli(args):
    """Run backtester from command line."""
    print(f"🚀 Starting backtest: {args.days} days, ₹{args.capital:,.0f} capital")

    backtester = Backtester(initial_capital=args.capital)

    # Fetch data
    bars_df = backtester.fetch_and_prepare_data(days=args.days)
    print(f"✓ Loaded {len(bars_df)} bars")

    # Run backtest
    print("Running backtest...")
    results = backtester.run(bars_df, verbose=args.verbose)

    # Print summary
    backtester.print_summary(results)

    # Generate HTML report if requested
    if args.output:
        from backtest_report import generate_html_report

        output_dir = Path(args.output).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        generate_html_report(results, args.output)
        print(f"✓ Report saved to {args.output}")
        print(f"📊 Open in browser: file://{Path(args.output).absolute()}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIFTY Options Backtester")
    parser.add_argument("--days", type=int, default=90, help="Backtest period in days")
    parser.add_argument("--capital", type=float, default=21000, help="Starting capital in ₹")
    parser.add_argument("--output", type=str, default="data/backtest_report.html", help="HTML report output path")
    parser.add_argument("--no-cache", action="store_true", help="Don't use cached data")
    parser.add_argument("--verbose", action="store_true", help="Print trade-by-trade details")

    args = parser.parse_args()
    run_from_cli(args)
