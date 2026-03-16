"""
Performance tracker with SQLite backend for NIFTY 50 options trading.

Tracks all trades, calculates performance metrics, and generates reports.

North Star Metrics:
- Expectancy = (WR × AvgWin) - (LR × AvgLoss) → Target: > ₹300/trade
- Win Rate target: > 40%
- Avg Win : Avg Loss ratio: > 1.8:1
- IV percentile at entry is most predictive variable
"""

import sqlite3
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime, date
import uuid
import json
import logging

import numpy as np

logger = logging.getLogger(__name__)


class PerformanceTracker:
    """SQLite-backed trade journal and performance analytics."""

    def __init__(self, db_path: str = "trading_journal.db"):
        """
        Initialize PerformanceTracker.

        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.conn = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database and create tables if needed."""
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        cursor = self.conn.cursor()

        # Trades table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT UNIQUE NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                duration_seconds INTEGER,
                tradingsymbol TEXT NOT NULL,
                strike INTEGER NOT NULL,
                option_type TEXT NOT NULL,
                lots INTEGER DEFAULT 1,
                regime INTEGER,
                stage TEXT,
                capital_stage TEXT,
                iv_percentile_at_entry REAL,
                adx_at_entry REAL,
                vix_at_entry REAL,
                confidence_score REAL,
                signals_passed INTEGER,
                signals_total INTEGER,
                entry_premium REAL,
                exit_premium REAL,
                lot_size INTEGER DEFAULT 75,
                pnl_per_unit REAL,
                pnl_rupees REAL,
                pnl_pct REAL,
                was_stop_loss INTEGER DEFAULT 0,
                reason_for_exit TEXT,
                entry_capital_spent REAL,
                total_capital_at_entry REAL,
                fvg_nearby INTEGER DEFAULT 0,
                ob_nearby INTEGER DEFAULT 0,
                vwap_position TEXT,
                day_of_week INTEGER,
                time_of_day_minutes INTEGER,
                dte_at_entry INTEGER,
                created_at TEXT NOT NULL
            )
            """
        )

        # Daily summary table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT UNIQUE NOT NULL,
                total_trades INTEGER,
                winners INTEGER,
                losers INTEGER,
                total_pnl REAL,
                start_capital REAL,
                end_capital REAL,
                regimes_traded TEXT,
                max_drawdown_pct REAL,
                best_trade_pnl REAL,
                worst_trade_pnl REAL,
                created_at TEXT NOT NULL
            )
            """
        )

        # Regime stats table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS regime_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                regime_number INTEGER UNIQUE,
                total_trades INTEGER,
                win_rate REAL,
                avg_win_rupees REAL,
                avg_loss_rupees REAL,
                expectancy REAL,
                last_updated TEXT
            )
            """
        )

        self.conn.commit()
        logger.info(f"Database initialized: {self.db_path}")

    def record_trade(
        self,
        entry_time: str,
        tradingsymbol: str,
        strike: int,
        option_type: str,
        entry_premium: float,
        regime: int,
        stage: str,
        capital_stage: str,
        iv_percentile: float,
        adx: float,
        vix: float,
        confidence: float,
        signals_passed: int,
        signals_total: int,
        lots: int = 1,
        lot_size: int = 75,
        entry_capital_spent: float = 0.0,
        total_capital_at_entry: float = 0.0,
        fvg_nearby: bool = False,
        ob_nearby: bool = False,
        vwap_position: str = "AT",
        day_of_week: int = 0,
        time_of_day_minutes: int = 0,
        dte_at_entry: int = 7,
    ) -> str:
        """
        Record a new trade entry.

        Args:
            entry_time: ISO datetime string
            tradingsymbol: e.g., 'NSE:NIFTY50'
            strike: Strike price
            option_type: 'CE' or 'PE'
            entry_premium: Entry premium per lot
            regime: Regime number (1-5)
            stage: Stage name
            capital_stage: Capital bucket
            iv_percentile: IV percentile 0-100
            adx: ADX value
            vix: VIX value
            confidence: Confidence score
            signals_passed: Number of signals triggered
            signals_total: Total signals checked
            lots: Number of lots
            lot_size: Quantity per lot (default 75)
            entry_capital_spent: Capital deployed
            total_capital_at_entry: Total capital available
            fvg_nearby: Fair value gap nearby
            ob_nearby: Order block nearby
            vwap_position: Position vs VWAP
            day_of_week: Day of week (0-6)
            time_of_day_minutes: Minutes since start
            dte_at_entry: Days to expiry

        Returns:
            Trade ID (UUID)
        """
        trade_id = str(uuid.uuid4())
        cursor = self.conn.cursor()

        try:
            cursor.execute(
                """
                INSERT INTO trades (
                    trade_id, entry_time, tradingsymbol, strike, option_type, lots,
                    regime, stage, capital_stage, iv_percentile_at_entry, adx_at_entry,
                    vix_at_entry, confidence_score, signals_passed, signals_total,
                    entry_premium, lot_size, entry_capital_spent, total_capital_at_entry,
                    fvg_nearby, ob_nearby, vwap_position, day_of_week, time_of_day_minutes,
                    dte_at_entry, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade_id,
                    entry_time,
                    tradingsymbol,
                    strike,
                    option_type,
                    lots,
                    regime,
                    stage,
                    capital_stage,
                    iv_percentile,
                    adx,
                    vix,
                    confidence,
                    signals_passed,
                    signals_total,
                    entry_premium,
                    lot_size,
                    entry_capital_spent,
                    total_capital_at_entry,
                    1 if fvg_nearby else 0,
                    1 if ob_nearby else 0,
                    vwap_position,
                    day_of_week,
                    time_of_day_minutes,
                    dte_at_entry,
                    datetime.now().isoformat(),
                ),
            )
            self.conn.commit()
            logger.info(f"Trade recorded: {trade_id}")
            return trade_id

        except Exception as e:
            logger.error(f"Failed to record trade: {e}")
            raise

    def update_trade_exit(
        self,
        trade_id: str,
        exit_time: str,
        exit_premium: float,
        pnl_per_unit: float,
        pnl_rupees: float,
        was_stop_loss: bool = False,
        reason: str = "",
    ) -> None:
        """
        Update trade with exit data.

        Args:
            trade_id: Trade UUID
            exit_time: Exit datetime ISO string
            exit_premium: Premium at exit
            pnl_per_unit: P&L per unit
            pnl_rupees: Total P&L in rupees
            was_stop_loss: Whether exited at stop-loss
            reason: Reason for exit
        """
        cursor = self.conn.cursor()

        try:
            # Fetch entry data for calculations
            cursor.execute("SELECT entry_time, lots, lot_size FROM trades WHERE trade_id = ?", (trade_id,))
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"Trade {trade_id} not found")

            entry_time = datetime.fromisoformat(row["entry_time"])
            exit_time_dt = datetime.fromisoformat(exit_time)
            duration = int((exit_time_dt - entry_time).total_seconds())
            lots = row["lots"]
            lot_size = row["lot_size"]

            # Calculate P&L percentage
            total_entry_capital = lots * lot_size * row["entry_time"]  # This will be from entry premium
            pnl_pct = (pnl_rupees / (lots * lot_size * exit_premium)) * 100 if exit_premium != 0 else 0

            cursor.execute(
                """
                UPDATE trades SET
                    exit_time = ?,
                    duration_seconds = ?,
                    exit_premium = ?,
                    pnl_per_unit = ?,
                    pnl_rupees = ?,
                    pnl_pct = ?,
                    was_stop_loss = ?,
                    reason_for_exit = ?
                WHERE trade_id = ?
                """,
                (
                    exit_time,
                    duration,
                    exit_premium,
                    pnl_per_unit,
                    pnl_rupees,
                    pnl_pct,
                    1 if was_stop_loss else 0,
                    reason,
                    trade_id,
                ),
            )
            self.conn.commit()
            logger.info(f"Trade exit recorded: {trade_id} | P&L: ₹{pnl_rupees:.2f} ({pnl_pct:.1f}%)")

        except Exception as e:
            logger.error(f"Failed to update trade exit: {e}")
            raise

    def _calculate_metrics(self, trades: List[sqlite3.Row]) -> Tuple[float, float, float, float, float]:
        """
        Calculate metrics from trade rows.

        Returns:
            (win_rate, avg_win, avg_loss, expectancy, ratio)
        """
        if not trades:
            return 0.0, 0.0, 0.0, 0.0, 1.0

        pnls = [t["pnl_rupees"] for t in trades if t["pnl_rupees"] is not None]
        if not pnls:
            return 0.0, 0.0, 0.0, 0.0, 1.0

        wins = [p for p in pnls if p > 0]
        losses = [abs(p) for p in pnls if p < 0]

        win_rate = len(wins) / len(pnls)
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        ratio = avg_win / avg_loss if avg_loss > 0 else 1.0

        return win_rate, avg_win, avg_loss, expectancy, ratio

    def get_expectancy(self, n_trades: Optional[int] = None, regime: Optional[int] = None) -> float:
        """
        Get expectancy per trade.

        Args:
            n_trades: Last N completed trades (None = all)
            regime: Filter by regime (None = all)

        Returns:
            Expectancy in rupees
        """
        cursor = self.conn.cursor()
        query = "SELECT pnl_rupees FROM trades WHERE pnl_rupees IS NOT NULL"
        params = []

        if regime is not None:
            query += " AND regime = ?"
            params.append(regime)

        query += " ORDER BY entry_time DESC"
        if n_trades:
            query += f" LIMIT {n_trades}"

        cursor.execute(query, params)
        trades = cursor.fetchall()
        _, avg_win, avg_loss, expectancy, _ = self._calculate_metrics(trades)
        return expectancy

    def get_win_rate(self, n_trades: Optional[int] = None, regime: Optional[int] = None) -> float:
        """
        Get win rate.

        Args:
            n_trades: Last N completed trades
            regime: Filter by regime

        Returns:
            Win rate 0-1
        """
        cursor = self.conn.cursor()
        query = "SELECT pnl_rupees FROM trades WHERE pnl_rupees IS NOT NULL"
        params = []

        if regime is not None:
            query += " AND regime = ?"
            params.append(regime)

        query += " ORDER BY entry_time DESC"
        if n_trades:
            query += f" LIMIT {n_trades}"

        cursor.execute(query, params)
        trades = cursor.fetchall()
        win_rate, _, _, _, _ = self._calculate_metrics(trades)
        return win_rate

    def get_regime_stats(self, regime_number: int) -> Dict[str, Any]:
        """
        Get statistics for a specific regime.

        Args:
            regime_number: Regime 1-5

        Returns:
            Dict with stats
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT pnl_rupees FROM trades WHERE regime = ? AND pnl_rupees IS NOT NULL",
            (regime_number,),
        )
        trades = cursor.fetchall()

        win_rate, avg_win, avg_loss, expectancy, ratio = self._calculate_metrics(trades)

        return {
            "regime": regime_number,
            "total_trades": len(trades),
            "win_rate": win_rate,
            "avg_win_rupees": avg_win,
            "avg_loss_rupees": avg_loss,
            "expectancy": expectancy,
            "avg_win_loss_ratio": ratio,
            "last_updated": datetime.now().isoformat(),
        }

    def get_recent_trades(self, n: int = 10) -> List[Dict[str, Any]]:
        """
        Get last N completed trades.

        Args:
            n: Number of trades

        Returns:
            List of trade dicts
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM trades
            WHERE pnl_rupees IS NOT NULL
            ORDER BY exit_time DESC
            LIMIT ?
            """,
            (n,),
        )
        trades = cursor.fetchall()
        return [dict(t) for t in trades]

    def get_trades_for_adaptation(self, n: int = 50) -> List[Dict[str, Any]]:
        """
        Get trades formatted for adaptation/ML.

        Args:
            n: Number of recent trades

        Returns:
            List of trade dicts with ML-ready fields
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """
            SELECT * FROM trades
            WHERE pnl_rupees IS NOT NULL
            ORDER BY exit_time DESC
            LIMIT ?
            """,
            (n,),
        )
        trades = cursor.fetchall()
        return [dict(t) for t in trades]

    def generate_daily_summary(self) -> Dict[str, Any]:
        """
        Generate today's summary.

        Returns:
            Dict with daily metrics
        """
        cursor = self.conn.cursor()
        today = str(date.today())

        cursor.execute(
            """
            SELECT pnl_rupees, regime FROM trades
            WHERE DATE(exit_time) = ? AND pnl_rupees IS NOT NULL
            """,
            (today,),
        )
        trades = cursor.fetchall()

        if not trades:
            return {
                "date": today,
                "total_trades": 0,
                "winners": 0,
                "losers": 0,
                "total_pnl": 0.0,
                "best_trade": 0.0,
                "worst_trade": 0.0,
                "regimes_traded": [],
            }

        pnls = [t["pnl_rupees"] for t in trades]
        winners = sum(1 for p in pnls if p > 0)
        losers = sum(1 for p in pnls if p < 0)
        total_pnl = sum(pnls)
        regimes = set(t["regime"] for t in trades if t["regime"])

        return {
            "date": today,
            "total_trades": len(trades),
            "winners": winners,
            "losers": losers,
            "total_pnl": total_pnl,
            "win_rate": winners / len(trades) if trades else 0.0,
            "best_trade": max(pnls),
            "worst_trade": min(pnls),
            "regimes_traded": sorted(list(regimes)),
        }

    def generate_full_report(self, n_trades: int = 30) -> str:
        """
        Generate comprehensive Markdown report.

        Args:
            n_trades: Number of trades to analyze

        Returns:
            Formatted Markdown string
        """
        cursor = self.conn.cursor()

        # Overall stats
        cursor.execute(
            """
            SELECT pnl_rupees FROM trades
            WHERE pnl_rupees IS NOT NULL
            ORDER BY exit_time DESC
            LIMIT ?
            """,
            (n_trades,),
        )
        trades = cursor.fetchall()
        win_rate, avg_win, avg_loss, expectancy, ratio = self._calculate_metrics(trades)

        lines = ["# Trading Performance Report\n"]
        lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}\n")
        lines.append(f"**Analysis Period:** Last {len(trades)} completed trades\n\n")

        # North Star Metrics
        lines.append("## North Star Metrics\n")
        lines.append(f"- **Expectancy:** ₹{expectancy:.2f}/trade (Target: > ₹300)")
        lines.append(
            f"\n- **Win Rate:** {win_rate:.1%} (Target: > 40%)"
        )
        lines.append(f"\n- **Avg Win : Loss Ratio:** {ratio:.2f}:1 (Target: > 1.8:1)")
        lines.append(f"\n- **Avg Win:** ₹{avg_win:.2f}")
        lines.append(f"\n- **Avg Loss:** ₹{avg_loss:.2f}\n\n")

        # Regime breakdown
        lines.append("## Performance by Regime\n")
        for regime in range(1, 6):
            stats = self.get_regime_stats(regime)
            if stats["total_trades"] > 0:
                lines.append(
                    f"**Regime {regime}:** {stats['total_trades']} trades | "
                    f"WR {stats['win_rate']:.1%} | "
                    f"Expectancy ₹{stats['expectancy']:.0f}\n"
                )

        # Recent trades
        lines.append("\n## Recent Trades\n")
        lines.append("| Symbol | Type | Entry IV | P&L | Status |\n")
        lines.append("|--------|------|----------|-----|--------|\n")

        recent = self.get_recent_trades(5)
        for trade in recent:
            symbol = trade.get("tradingsymbol", "?")
            opt_type = trade.get("option_type", "?")
            iv = f"{trade.get('iv_percentile_at_entry', 0):.0f}%" if trade.get(
                "iv_percentile_at_entry"
            ) else "?"
            pnl = f"₹{trade.get('pnl_rupees', 0):.0f}"
            status = "SL" if trade.get("was_stop_loss") else "EXIT"
            lines.append(f"| {symbol} | {opt_type} | {iv} | {pnl} | {status} |\n")

        return "".join(lines)

    def get_iv_analysis(self) -> Dict[str, Any]:
        """
        Analyze win rates by IV percentile buckets.

        Returns:
            Dict with IV bucket stats
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT pnl_rupees, iv_percentile_at_entry FROM trades WHERE pnl_rupees IS NOT NULL"
        )
        trades = cursor.fetchall()

        buckets = {
            "0-20": [],
            "20-40": [],
            "40-60": [],
            "60-80": [],
            "80-100": [],
        }

        for trade in trades:
            iv = trade["iv_percentile_at_entry"]
            pnl = trade["pnl_rupees"]

            if iv < 20:
                buckets["0-20"].append(pnl)
            elif iv < 40:
                buckets["20-40"].append(pnl)
            elif iv < 60:
                buckets["40-60"].append(pnl)
            elif iv < 80:
                buckets["60-80"].append(pnl)
            else:
                buckets["80-100"].append(pnl)

        result = {}
        for bucket, pnls in buckets.items():
            if pnls:
                wins = sum(1 for p in pnls if p > 0)
                result[bucket] = {
                    "trades": len(pnls),
                    "win_rate": wins / len(pnls),
                    "total_pnl": sum(pnls),
                    "avg_pnl": sum(pnls) / len(pnls),
                }

        return result

    def get_time_analysis(self) -> Dict[str, Any]:
        """
        Analyze win rates by time of entry.

        Returns:
            Dict with time bucket stats
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT pnl_rupees, time_of_day_minutes FROM trades WHERE pnl_rupees IS NOT NULL"
        )
        trades = cursor.fetchall()

        # Time buckets: 9:15-10:00, 10:00-11:30, 11:30-1:00, 1:00-2:30, 2:30-3:30
        buckets = {
            "9:15-10:00": (0, 45),
            "10:00-11:30": (45, 135),
            "11:30-1:00": (135, 225),
            "1:00-2:30": (225, 315),
            "2:30-3:30": (315, 360),
        }

        result = {}
        for label, (min_min, max_min) in buckets.items():
            pnls = [
                t["pnl_rupees"]
                for t in trades
                if min_min <= t["time_of_day_minutes"] < max_min
            ]

            if pnls:
                wins = sum(1 for p in pnls if p > 0)
                result[label] = {
                    "trades": len(pnls),
                    "win_rate": wins / len(pnls),
                    "total_pnl": sum(pnls),
                    "avg_pnl": sum(pnls) / len(pnls),
                }

        return result

    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed.")
