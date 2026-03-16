"""
Data Feed Engine — Centralized market data manager.

Maintains:
- Live candle data (rolling window, multi-timeframe)
- India VIX history (for IV percentile)
- Option chain snapshots
- Pre-market data preparation
- Max OI strike (max pain) calculation
"""

import time
from collections import deque
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Tuple, Deque

import pytz
import numpy as np
import pandas as pd
from loguru import logger

from core.kite_client import KiteClient

IST = pytz.timezone("Asia/Kolkata")


class DataFeed:
    """
    Central data hub. All components read from this object.
    Refreshes on a schedule driven by the main loop.
    """

    def __init__(self, kite: KiteClient, config: dict):
        self.kite = kite
        self.cfg = config
        self.tech_cfg = config["technical"]

        # Live NIFTY data per timeframe
        self._ohlcv: Dict[str, pd.DataFrame] = {}

        # India VIX rolling history (for IV percentile calculation)
        self._vix_history: Deque[float] = deque(maxlen=30 * 5)  # ~30 days * 5 sessions

        # Current snapshot
        self.nifty_spot: Optional[float] = None
        self.india_vix: Optional[float] = None
        self.iv_percentile: Optional[float] = None
        self.atm_strike: Optional[int] = None
        self.expiry: Optional[date] = None
        self.option_chain: pd.DataFrame = pd.DataFrame()
        self.max_oi_strike: Optional[int] = None
        self.atm_straddle_premium: Optional[float] = None

        # Pre-market levels
        self.pdh: Optional[float] = None  # Previous Day High
        self.pdl: Optional[float] = None  # Previous Day Low
        self.pdc: Optional[float] = None  # Previous Day Close
        self.cpr_top: Optional[float] = None
        self.cpr_bottom: Optional[float] = None
        self.cpr_pivot: Optional[float] = None

        # SGX/Gift NIFTY (pre-market gap proxy)
        self.gap_direction: Optional[str] = None  # "UP", "DOWN", "FLAT"
        self.gap_pct: Optional[float] = None

        # Session state
        self.last_full_refresh: Optional[datetime] = None
        self.last_spot_refresh: Optional[datetime] = None

    # -----------------------------------------------------------------------
    # Initialization & Pre-market
    # -----------------------------------------------------------------------
    def initialize(self):
        """
        Full initialization — called at 8:30 AM or on bot start.
        Fetches historical data, pre-market levels, VIX history.
        """
        logger.info("[DataFeed] Initializing pre-market data...")

        # Historical candles for each timeframe
        for tf in self.tech_cfg["timeframes"]:
            self._fetch_historical(tf)

        # India VIX history for IV percentile
        self._build_vix_history()

        # Pre-market levels
        self._calculate_premarket_levels()

        # Initial spot + chain
        self.refresh_spot()
        self.refresh_option_chain()

        logger.info(
            f"[DataFeed] Init complete | Spot: {self.nifty_spot} | "
            f"VIX: {self.india_vix} | IV%ile: {self.iv_percentile:.1f}% | "
            f"ATM: {self.atm_strike} | Expiry: {self.expiry}"
        )

    def _fetch_historical(self, interval: str, days_back: int = 10):
        """Fetch NIFTY OHLCV history for a timeframe."""
        try:
            df = self.kite.get_nifty_ohlcv(interval=interval, days_back=days_back)
            if not df.empty:
                self._ohlcv[interval] = df
                logger.debug(f"[DataFeed] Loaded {len(df)} candles ({interval})")
        except Exception as e:
            logger.error(f"[DataFeed] Historical fetch failed for {interval}: {e}")

    def _build_vix_history(self):
        """Build VIX rolling history from past 30 days of daily data."""
        try:
            # Use India VIX instrument token: 264969 (NSE:INDIA VIX)
            from datetime import datetime as dt
            now = dt.now(IST)
            from_dt = now - timedelta(days=35)

            # Try to fetch VIX historical data
            # Instrument token for INDIA VIX is 264969 on NSE
            df = self.kite.get_historical_data(
                instrument_token=264969,
                from_date=from_dt,
                to_date=now,
                interval="day"
            )
            if not df.empty and "close" in df.columns:
                for v in df["close"].values:
                    self._vix_history.append(float(v))
                logger.info(f"[DataFeed] VIX history loaded: {len(self._vix_history)} data points")
        except Exception as e:
            logger.warning(f"[DataFeed] Could not build VIX history: {e}. Will use live VIX proxy.")

    def _calculate_premarket_levels(self):
        """Calculate PDH, PDL, PDC, CPR from previous day's data."""
        try:
            daily = self._ohlcv.get("day")
            if daily is None:
                self._fetch_historical("day", days_back=5)
                daily = self._ohlcv.get("day")

            if daily is not None and len(daily) >= 2:
                prev = daily.iloc[-2]  # Previous day
                self.pdh = float(prev["high"])
                self.pdl = float(prev["low"])
                self.pdc = float(prev["close"])

                # CPR calculation
                pivot = (self.pdh + self.pdl + self.pdc) / 3
                bc = (self.pdh + self.pdl) / 2  # Bottom CPR
                tc = (pivot - bc) + pivot         # Top CPR

                self.cpr_pivot = round(pivot, 2)
                self.cpr_bottom = round(min(bc, tc), 2)
                self.cpr_top = round(max(bc, tc), 2)

                logger.info(
                    f"[DataFeed] Pre-market levels | "
                    f"PDH:{self.pdh} PDL:{self.pdl} PDC:{self.pdc} | "
                    f"CPR: {self.cpr_bottom}–{self.cpr_top} (Pivot:{self.cpr_pivot})"
                )
        except Exception as e:
            logger.error(f"[DataFeed] Pre-market level calculation failed: {e}")

    def estimate_gap(self):
        """
        Estimate opening gap direction based on pre-market data.
        Uses last known level vs PDC.
        """
        if self.nifty_spot and self.pdc:
            gap = (self.nifty_spot - self.pdc) / self.pdc
            self.gap_pct = round(gap * 100, 2)
            if gap > 0.003:
                self.gap_direction = "UP"
            elif gap < -0.003:
                self.gap_direction = "DOWN"
            else:
                self.gap_direction = "FLAT"
            logger.info(f"[DataFeed] Gap estimate: {self.gap_direction} ({self.gap_pct}%)")

    # -----------------------------------------------------------------------
    # Live Refresh Methods
    # -----------------------------------------------------------------------
    def refresh_spot(self):
        """Refresh NIFTY spot price and VIX."""
        try:
            self.nifty_spot = self.kite.get_nifty_spot()
            self.india_vix = self.kite.get_india_vix()

            if self.india_vix:
                self._vix_history.append(self.india_vix)

            if self.nifty_spot:
                self.atm_strike = self.kite.get_atm_strike(self.nifty_spot)
                self._update_iv_percentile()

            self.last_spot_refresh = datetime.now(IST)
        except Exception as e:
            logger.error(f"[DataFeed] Spot refresh failed: {e}")

    def _update_iv_percentile(self):
        """Update IV percentile from VIX history."""
        if len(self._vix_history) >= 5 and self.india_vix:
            hist = list(self._vix_history)[:-1]  # Exclude current reading
            if hist:
                pct = (sum(1 for v in hist if v < self.india_vix) / len(hist)) * 100
                self.iv_percentile = round(pct, 1)
            else:
                self.iv_percentile = self.kite.get_iv_percentile(self.cfg)
        else:
            self.iv_percentile = self.kite.get_iv_percentile(self.cfg)

    def refresh_option_chain(self):
        """Refresh option chain and calculate max OI strike."""
        try:
            if not self.nifty_spot:
                self.refresh_spot()

            self.expiry = self.kite._get_nearest_weekly_expiry()
            self.option_chain = self.kite.get_option_chain(
                spot_price=self.nifty_spot,
                expiry=self.expiry,
                strike_range=500
            )

            if not self.option_chain.empty:
                self._calculate_max_pain()
                self._calculate_atm_straddle()

        except Exception as e:
            logger.error(f"[DataFeed] Option chain refresh failed: {e}")

    def _calculate_max_pain(self):
        """
        Max Pain = strike where total option writers' loss is minimized.
        Returns the strike price with minimum total OI pain.
        """
        try:
            chain = self.option_chain
            if chain.empty:
                return

            strikes = chain["strike"].unique()
            pain = {}
            for s in strikes:
                # For each strike S, calculate total pain for writers
                # CE pain: sum of (S - K) * CE_OI for all K < S
                # PE pain: sum of (K - S) * PE_OI for all K > S
                ce = chain[chain["instrument_type"] == "CE"]
                pe = chain[chain["instrument_type"] == "PE"]

                ce_pain = sum(
                    max(0, s - row["strike"]) * row["oi"]
                    for _, row in ce.iterrows()
                )
                pe_pain = sum(
                    max(0, row["strike"] - s) * row["oi"]
                    for _, row in pe.iterrows()
                )
                pain[s] = ce_pain + pe_pain

            if pain:
                self.max_oi_strike = min(pain, key=pain.get)
                logger.debug(f"[DataFeed] Max Pain (Max OI Strike): {self.max_oi_strike}")
        except Exception as e:
            logger.warning(f"[DataFeed] Max pain calculation failed: {e}")

    def _calculate_atm_straddle(self):
        """Calculate ATM straddle premium = expected daily move."""
        try:
            if self.option_chain.empty or not self.atm_strike:
                return

            atm = self.atm_strike
            ce = self.option_chain[
                (self.option_chain["strike"] == atm) &
                (self.option_chain["instrument_type"] == "CE")
            ]
            pe = self.option_chain[
                (self.option_chain["strike"] == atm) &
                (self.option_chain["instrument_type"] == "PE")
            ]
            if not ce.empty and not pe.empty:
                self.atm_straddle_premium = (
                    ce.iloc[0]["ltp"] + pe.iloc[0]["ltp"]
                )
                logger.debug(f"[DataFeed] ATM Straddle: ₹{self.atm_straddle_premium:.2f} "
                             f"(Expected move: ±{self.atm_straddle_premium:.0f} pts)")
        except Exception as e:
            logger.warning(f"[DataFeed] Straddle calc failed: {e}")

    def update_candles(self, interval: str = "15minute"):
        """Append latest candle to live data. Called every tick."""
        try:
            df = self.kite.get_nifty_ohlcv(interval=interval, days_back=2)
            if not df.empty:
                self._ohlcv[interval] = df
        except Exception as e:
            logger.debug(f"[DataFeed] Candle update failed ({interval}): {e}")

    def full_refresh(self):
        """Full refresh of all data. Called every 5 minutes."""
        self.refresh_spot()
        for tf in self.tech_cfg["timeframes"]:
            self.update_candles(tf)
        self.last_full_refresh = datetime.now(IST)

    # -----------------------------------------------------------------------
    # Data Access API
    # -----------------------------------------------------------------------
    def get_ohlcv(self, interval: str = "15minute") -> pd.DataFrame:
        """Get OHLCV DataFrame for a timeframe."""
        return self._ohlcv.get(interval, pd.DataFrame())

    def get_current_candle(self, interval: str = "15minute") -> Optional[pd.Series]:
        """Get the most recent complete candle."""
        df = self.get_ohlcv(interval)
        if df.empty:
            return None
        return df.iloc[-1]

    def get_vwap(self, interval: str = "5minute") -> Optional[float]:
        """Calculate VWAP from today's intraday data."""
        try:
            df = self.get_ohlcv(interval)
            today = date.today()
            today_df = df[df.index.date == today].copy()

            if today_df.empty:
                return None

            typical_price = (today_df["high"] + today_df["low"] + today_df["close"]) / 3
            vwap = (typical_price * today_df["volume"]).cumsum() / today_df["volume"].cumsum()
            return float(vwap.iloc[-1])
        except Exception as e:
            logger.warning(f"[DataFeed] VWAP calculation failed: {e}")
            return None

    def get_affordable_options(
        self,
        budget: float,
        direction: str,  # "CE" or "PE"
        lot_size: int = 75
    ) -> pd.DataFrame:
        """
        Return options that fit within the given budget (budget = max premium spend).
        Sorted by delta proxy (moneyness) and DTE.
        """
        if self.option_chain.empty:
            return pd.DataFrame()

        opts = self.option_chain[
            self.option_chain["instrument_type"] == direction.upper()
        ].copy()

        max_per_unit = budget / lot_size
        opts = opts[opts["ltp"] <= max_per_unit].copy()
        opts = opts[opts["ltp"] > 0].copy()  # Filter zero-premium (illiquid)
        opts = opts.sort_values("atm_distance", key=abs)  # Closest to ATM first
        return opts

    def get_summary(self) -> dict:
        """Return current market snapshot as a dict."""
        return {
            "spot": self.nifty_spot,
            "atm": self.atm_strike,
            "vix": self.india_vix,
            "iv_percentile": self.iv_percentile,
            "straddle": self.atm_straddle_premium,
            "max_pain": self.max_oi_strike,
            "pdh": self.pdh,
            "pdl": self.pdl,
            "pdc": self.pdc,
            "cpr_top": self.cpr_top,
            "cpr_bottom": self.cpr_bottom,
            "gap": self.gap_direction,
            "gap_pct": self.gap_pct,
            "expiry": str(self.expiry) if self.expiry else None,
            "dte": self.kite.get_dte(self.expiry) if self.expiry else None,
        }
