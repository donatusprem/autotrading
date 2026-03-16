"""
Technical Analysis Engine

Implements:
- ADX (Average Directional Index)
- Bollinger Bands + squeeze detection
- EMA stack (9/21/50)
- RSI
- VWAP with bands
- FVG (Fair Value Gap) detection
- Order Block (OB) detection
- Support / Resistance from key levels
- Market structure (HH/HL/LH/LL)
- Candle pattern detection (engulfing, pin bar, etc.)
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
from loguru import logger


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------
@dataclass
class FairValueGap:
    """A Fair Value Gap on the chart."""
    index: int              # Candle index of the gap (middle candle)
    direction: str          # "BULLISH" or "BEARISH"
    top: float              # Top of the gap
    bottom: float           # Bottom of the gap
    midpoint: float
    size_pts: float
    size_pct: float
    filled: bool = False
    timestamp: Optional[object] = None

    @property
    def range_str(self) -> str:
        return f"{self.bottom:.0f}–{self.top:.0f}"


@dataclass
class OrderBlock:
    """An Order Block — institutional supply/demand zone."""
    index: int
    direction: str          # "BULLISH" (demand) or "BEARISH" (supply)
    top: float
    bottom: float
    midpoint: float
    body_top: float
    body_bottom: float
    confirmed: bool = False  # True when a significant move followed
    strength: float = 1.0    # 1.0–3.0 based on confirmation candle size
    mitigated: bool = False  # True when price has revisited
    timestamp: Optional[object] = None


@dataclass
class TechnicalSnapshot:
    """Full technical analysis snapshot for current bar."""
    # Trend
    adx: Optional[float] = None
    plus_di: Optional[float] = None
    minus_di: Optional[float] = None
    trend_direction: Optional[str] = None  # "UP", "DOWN", "SIDEWAYS"
    trend_strength: Optional[str] = None   # "STRONG", "MODERATE", "WEAK"

    # EMAs
    ema_9: Optional[float] = None
    ema_21: Optional[float] = None
    ema_50: Optional[float] = None
    ema_stack: Optional[str] = None  # "BULLISH", "BEARISH", "MIXED"

    # Bollinger Bands
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_width: Optional[float] = None
    bb_squeeze: bool = False
    price_position: Optional[str] = None  # "ABOVE_UPPER", "BELOW_LOWER", "MIDDLE"

    # RSI
    rsi: Optional[float] = None
    rsi_zone: Optional[str] = None  # "OVERBOUGHT", "OVERSOLD", "NEUTRAL"

    # VWAP
    vwap: Optional[float] = None
    vwap_position: Optional[str] = None  # "ABOVE", "BELOW"
    vwap_distance_pct: Optional[float] = None

    # Structure
    nearest_fvg_bull: Optional[FairValueGap] = None
    nearest_fvg_bear: Optional[FairValueGap] = None
    nearest_ob_bull: Optional[OrderBlock] = None
    nearest_ob_bear: Optional[OrderBlock] = None
    in_fvg: bool = False
    in_order_block: bool = False

    # Market Structure
    swing_high: Optional[float] = None
    swing_low: Optional[float] = None
    structure: Optional[str] = None  # "UPTREND", "DOWNTREND", "RANGING"

    # Confluence
    bull_confluence_score: float = 0.0
    bear_confluence_score: float = 0.0
    bias: Optional[str] = None  # "BULLISH", "BEARISH", "NEUTRAL"


# ---------------------------------------------------------------------------
# Technical Analysis Engine
# ---------------------------------------------------------------------------
class TechnicalAnalysis:
    """
    Computes all technical indicators from OHLCV DataFrame.
    Designed to be stateless — pass in df, get back snapshot.
    """

    def __init__(self, config: dict):
        self.cfg = config["technical"]
        self.fvg_min_gap_pct = self.cfg.get("fvg_min_gap_pct", 0.0015)
        self.fvg_lookback = self.cfg.get("fvg_lookback", 50)
        self.ob_min_body_pct = self.cfg.get("ob_min_body_pct", 0.60)
        self.ob_confirm_candles = self.cfg.get("ob_confirmation_candles", 3)
        self.ob_lookback = self.cfg.get("ob_lookback", 50)
        self.bb_period = self.cfg.get("bb_period", 20)
        self.bb_std = self.cfg.get("bb_std", 2.0)
        self.ema_fast = self.cfg.get("ema_fast", 9)
        self.ema_slow = self.cfg.get("ema_slow", 21)
        self.ema_trend = self.cfg.get("ema_trend", 50)
        self.rsi_period = self.cfg.get("rsi_period", 14)
        self.adx_period = self.cfg.get("adx_period", 14)

    # -----------------------------------------------------------------------
    # Core Entry Point
    # -----------------------------------------------------------------------
    def analyze(self, df: pd.DataFrame, vwap: Optional[float] = None) -> TechnicalSnapshot:
        """
        Main analysis method. Pass in OHLCV df (15-min candles recommended).
        Returns TechnicalSnapshot with all indicators.
        """
        if df is None or len(df) < max(self.bb_period, self.adx_period, self.rsi_period) + 5:
            logger.warning("[Technical] Not enough data for analysis")
            return TechnicalSnapshot()

        snap = TechnicalSnapshot()
        close = df["close"]
        high = df["high"]
        low = df["low"]
        current_price = float(close.iloc[-1])

        # --- ADX ---
        snap.adx, snap.plus_di, snap.minus_di = self._calculate_adx(high, low, close)
        snap.trend_direction, snap.trend_strength = self._classify_trend(
            snap.adx, snap.plus_di, snap.minus_di
        )

        # --- EMAs ---
        snap.ema_9 = self._ema(close, self.ema_fast)
        snap.ema_21 = self._ema(close, self.ema_slow)
        snap.ema_50 = self._ema(close, self.ema_trend)
        snap.ema_stack = self._ema_stack(snap.ema_9, snap.ema_21, snap.ema_50)

        # --- Bollinger Bands ---
        snap.bb_upper, snap.bb_middle, snap.bb_lower = self._bollinger_bands(close)
        if snap.bb_upper and snap.bb_lower and snap.bb_middle:
            snap.bb_width = (snap.bb_upper - snap.bb_lower) / snap.bb_middle
            snap.bb_squeeze = snap.bb_width < self.cfg.get("bb_squeeze_pct", 0.02)
            snap.price_position = self._bb_position(current_price, snap.bb_upper, snap.bb_lower)

        # --- RSI ---
        snap.rsi = self._calculate_rsi(close)
        if snap.rsi:
            snap.rsi_zone = (
                "OVERBOUGHT" if snap.rsi > 70 else
                "OVERSOLD" if snap.rsi < 30 else
                "NEUTRAL"
            )

        # --- VWAP ---
        snap.vwap = vwap
        if vwap and current_price:
            snap.vwap_position = "ABOVE" if current_price > vwap else "BELOW"
            snap.vwap_distance_pct = round(abs(current_price - vwap) / vwap * 100, 3)

        # --- FVGs ---
        fvgs = self.detect_fvgs(df)
        snap.nearest_fvg_bull = self._nearest_fvg(fvgs, "BULLISH", current_price)
        snap.nearest_fvg_bear = self._nearest_fvg(fvgs, "BEARISH", current_price)
        snap.in_fvg = self._price_in_fvg(fvgs, current_price)

        # --- Order Blocks ---
        obs = self.detect_order_blocks(df)
        snap.nearest_ob_bull = self._nearest_ob(obs, "BULLISH", current_price)
        snap.nearest_ob_bear = self._nearest_ob(obs, "BEARISH", current_price)
        snap.in_order_block = self._price_in_ob(obs, current_price)

        # --- Market Structure ---
        snap.swing_high, snap.swing_low = self._find_swing_points(high, low)
        snap.structure = self._market_structure(df)

        # --- Confluence Scoring ---
        snap.bull_confluence_score, snap.bear_confluence_score = self._confluence_score(snap, current_price)
        snap.bias = (
            "BULLISH" if snap.bull_confluence_score > snap.bear_confluence_score + 1 else
            "BEARISH" if snap.bear_confluence_score > snap.bull_confluence_score + 1 else
            "NEUTRAL"
        )

        return snap

    # -----------------------------------------------------------------------
    # ADX
    # -----------------------------------------------------------------------
    def _calculate_adx(
        self,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: Optional[int] = None
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Calculate ADX, +DI, -DI."""
        n = period or self.adx_period
        if len(close) < n * 2:
            return None, None, None

        try:
            # True Range
            prev_close = close.shift(1)
            tr = pd.concat([
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs()
            ], axis=1).max(axis=1)

            # Directional Movement
            up_move = high.diff()
            down_move = -low.diff()

            plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
            minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

            # Smoothed
            atr = tr.ewm(span=n, min_periods=n).mean()
            plus_di = 100 * plus_dm.ewm(span=n, min_periods=n).mean() / atr
            minus_di = 100 * minus_dm.ewm(span=n, min_periods=n).mean() / atr

            dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
            adx = dx.ewm(span=n, min_periods=n).mean()

            return (
                round(float(adx.iloc[-1]), 2),
                round(float(plus_di.iloc[-1]), 2),
                round(float(minus_di.iloc[-1]), 2)
            )
        except Exception as e:
            logger.debug(f"[Technical] ADX calculation error: {e}")
            return None, None, None

    def _classify_trend(
        self,
        adx: Optional[float],
        plus_di: Optional[float],
        minus_di: Optional[float]
    ) -> Tuple[Optional[str], Optional[str]]:
        if adx is None:
            return None, None

        direction = (
            "UP" if plus_di and minus_di and plus_di > minus_di else
            "DOWN" if plus_di and minus_di and minus_di > plus_di else
            "SIDEWAYS"
        )
        strength = (
            "STRONG" if adx >= 30 else
            "MODERATE" if adx >= 20 else
            "WEAK"
        )
        return direction, strength

    # -----------------------------------------------------------------------
    # EMAs
    # -----------------------------------------------------------------------
    def _ema(self, close: pd.Series, period: int) -> Optional[float]:
        if len(close) < period:
            return None
        return round(float(close.ewm(span=period, adjust=False).mean().iloc[-1]), 2)

    def _ema_stack(
        self,
        ema_fast: Optional[float],
        ema_slow: Optional[float],
        ema_trend: Optional[float]
    ) -> Optional[str]:
        if any(x is None for x in [ema_fast, ema_slow, ema_trend]):
            return None
        if ema_fast > ema_slow > ema_trend:
            return "BULLISH"
        elif ema_fast < ema_slow < ema_trend:
            return "BEARISH"
        return "MIXED"

    # -----------------------------------------------------------------------
    # Bollinger Bands
    # -----------------------------------------------------------------------
    def _bollinger_bands(
        self, close: pd.Series
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if len(close) < self.bb_period:
            return None, None, None
        sma = close.rolling(self.bb_period).mean()
        std = close.rolling(self.bb_period).std()
        upper = sma + self.bb_std * std
        lower = sma - self.bb_std * std
        return (
            round(float(upper.iloc[-1]), 2),
            round(float(sma.iloc[-1]), 2),
            round(float(lower.iloc[-1]), 2)
        )

    def _bb_position(self, price: float, upper: float, lower: float) -> str:
        if price > upper:
            return "ABOVE_UPPER"
        elif price < lower:
            return "BELOW_LOWER"
        return "MIDDLE"

    # -----------------------------------------------------------------------
    # RSI
    # -----------------------------------------------------------------------
    def _calculate_rsi(self, close: pd.Series) -> Optional[float]:
        n = self.rsi_period
        if len(close) < n + 1:
            return None
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(n).mean()
        loss = (-delta).where(delta < 0, 0.0).rolling(n).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return round(float(rsi.iloc[-1]), 2)

    # -----------------------------------------------------------------------
    # FVG Detection
    # -----------------------------------------------------------------------
    def detect_fvgs(self, df: pd.DataFrame) -> List[FairValueGap]:
        """
        Scan OHLCV for Fair Value Gaps.
        Bullish FVG: candle[i-1].high < candle[i+1].low (gap up, unfilled)
        Bearish FVG: candle[i-1].low > candle[i+1].high (gap down, unfilled)
        """
        fvgs = []
        lookback = min(self.fvg_lookback, len(df) - 2)
        start_idx = max(1, len(df) - lookback)

        for i in range(start_idx, len(df) - 1):
            prev = df.iloc[i - 1]
            curr = df.iloc[i]
            nxt = df.iloc[i + 1]
            curr_price = df.iloc[-1]["close"]

            # Bullish FVG: gap above previous high
            if nxt["low"] > prev["high"]:
                gap_top = nxt["low"]
                gap_bot = prev["high"]
                size = gap_top - gap_bot
                size_pct = size / prev["close"]
                if size_pct >= self.fvg_min_gap_pct:
                    filled = curr_price < gap_top  # Price has revisited
                    fvgs.append(FairValueGap(
                        index=i,
                        direction="BULLISH",
                        top=gap_top,
                        bottom=gap_bot,
                        midpoint=(gap_top + gap_bot) / 2,
                        size_pts=round(size, 2),
                        size_pct=round(size_pct * 100, 3),
                        filled=filled,
                        timestamp=df.index[i] if hasattr(df.index[i], 'isoformat') else None
                    ))

            # Bearish FVG: gap below previous low
            if nxt["high"] < prev["low"]:
                gap_top = prev["low"]
                gap_bot = nxt["high"]
                size = gap_top - gap_bot
                size_pct = size / prev["close"]
                if size_pct >= self.fvg_min_gap_pct:
                    filled = curr_price > gap_bot
                    fvgs.append(FairValueGap(
                        index=i,
                        direction="BEARISH",
                        top=gap_top,
                        bottom=gap_bot,
                        midpoint=(gap_top + gap_bot) / 2,
                        size_pts=round(size, 2),
                        size_pct=round(size_pct * 100, 3),
                        filled=filled,
                        timestamp=df.index[i] if hasattr(df.index[i], 'isoformat') else None
                    ))

        return fvgs

    def _nearest_fvg(
        self,
        fvgs: List[FairValueGap],
        direction: str,
        price: float
    ) -> Optional[FairValueGap]:
        """Find nearest unfilled FVG of given direction."""
        candidates = [f for f in fvgs if f.direction == direction and not f.filled]
        if not candidates:
            return None
        return min(candidates, key=lambda f: abs(f.midpoint - price))

    def _price_in_fvg(self, fvgs: List[FairValueGap], price: float) -> bool:
        """Is current price inside any unfilled FVG?"""
        for fvg in fvgs:
            if not fvg.filled and fvg.bottom <= price <= fvg.top:
                return True
        return False

    # -----------------------------------------------------------------------
    # Order Block Detection
    # -----------------------------------------------------------------------
    def detect_order_blocks(self, df: pd.DataFrame) -> List[OrderBlock]:
        """
        Detect Order Blocks — last opposing candle before a strong impulse move.

        Bullish OB: Last bearish candle before a strong bullish impulse
        Bearish OB: Last bullish candle before a strong bearish impulse
        """
        obs = []
        lookback = min(self.ob_lookback, len(df) - self.ob_confirm_candles - 1)
        start_idx = max(1, len(df) - lookback)

        for i in range(start_idx, len(df) - self.ob_confirm_candles):
            candle = df.iloc[i]
            body = abs(candle["close"] - candle["open"])
            total_range = candle["high"] - candle["low"]

            if total_range == 0:
                continue

            body_pct = body / total_range

            # Check for significant candle (OB candidate)
            if body_pct < self.ob_min_body_pct:
                continue

            is_bearish = candle["close"] < candle["open"]
            is_bullish = candle["close"] > candle["open"]

            # Look at next N candles for impulse confirmation
            confirm_candles = df.iloc[i+1 : i+1+self.ob_confirm_candles]
            impulse_up = (confirm_candles["close"].iloc[-1] - candle["high"]) / candle["close"]
            impulse_down = (candle["low"] - confirm_candles["close"].iloc[-1]) / candle["close"]

            # Bullish OB: bearish candle followed by upward impulse
            if is_bearish and impulse_up > 0.003:
                strength = min(3.0, 1.0 + impulse_up * 100)
                obs.append(OrderBlock(
                    index=i,
                    direction="BULLISH",
                    top=max(candle["open"], candle["close"]),
                    bottom=min(candle["open"], candle["close"]),
                    midpoint=(candle["high"] + candle["low"]) / 2,
                    body_top=max(candle["open"], candle["close"]),
                    body_bottom=min(candle["open"], candle["close"]),
                    confirmed=True,
                    strength=round(strength, 2),
                    mitigated=df.iloc[-1]["close"] < candle["low"],
                    timestamp=df.index[i] if hasattr(df.index[i], 'isoformat') else None
                ))

            # Bearish OB: bullish candle followed by downward impulse
            elif is_bullish and impulse_down > 0.003:
                strength = min(3.0, 1.0 + impulse_down * 100)
                obs.append(OrderBlock(
                    index=i,
                    direction="BEARISH",
                    top=max(candle["open"], candle["close"]),
                    bottom=min(candle["open"], candle["close"]),
                    midpoint=(candle["high"] + candle["low"]) / 2,
                    body_top=max(candle["open"], candle["close"]),
                    body_bottom=min(candle["open"], candle["close"]),
                    confirmed=True,
                    strength=round(strength, 2),
                    mitigated=df.iloc[-1]["close"] > candle["high"],
                    timestamp=df.index[i] if hasattr(df.index[i], 'isoformat') else None
                ))

        return obs

    def _nearest_ob(
        self,
        obs: List[OrderBlock],
        direction: str,
        price: float
    ) -> Optional[OrderBlock]:
        """Find nearest unmitigated OB of given direction."""
        candidates = [o for o in obs if o.direction == direction and not o.mitigated]
        if not candidates:
            return None
        return min(candidates, key=lambda o: abs(o.midpoint - price))

    def _price_in_ob(self, obs: List[OrderBlock], price: float) -> bool:
        """Is current price inside any unmitigated OB?"""
        for ob in obs:
            if not ob.mitigated and ob.bottom <= price <= ob.top:
                return True
        return False

    # -----------------------------------------------------------------------
    # Market Structure
    # -----------------------------------------------------------------------
    def _find_swing_points(
        self,
        high: pd.Series,
        low: pd.Series,
        lookback: int = 20
    ) -> Tuple[Optional[float], Optional[float]]:
        """Find most recent swing high and swing low."""
        if len(high) < 3:
            return None, None

        # Swing high: high[i] > high[i-1] and high[i] > high[i+1]
        swing_highs = []
        swing_lows = []

        for i in range(1, min(lookback, len(high) - 1)):
            idx = len(high) - 1 - i
            if high.iloc[idx] > high.iloc[idx-1] and high.iloc[idx] > high.iloc[idx+1]:
                swing_highs.append(float(high.iloc[idx]))
            if low.iloc[idx] < low.iloc[idx-1] and low.iloc[idx] < low.iloc[idx+1]:
                swing_lows.append(float(low.iloc[idx]))

        return (
            swing_highs[0] if swing_highs else None,
            swing_lows[0] if swing_lows else None
        )

    def _market_structure(self, df: pd.DataFrame, lookback: int = 30) -> str:
        """Classify market structure as UPTREND, DOWNTREND, or RANGING."""
        if len(df) < lookback:
            return "RANGING"

        recent = df.tail(lookback)
        highs = recent["high"].values
        lows = recent["low"].values

        # Linear regression slope
        x = np.arange(len(highs))
        slope_h = np.polyfit(x, highs, 1)[0]
        slope_l = np.polyfit(x, lows, 1)[0]

        if slope_h > 0 and slope_l > 0:
            return "UPTREND"
        elif slope_h < 0 and slope_l < 0:
            return "DOWNTREND"
        return "RANGING"

    # -----------------------------------------------------------------------
    # Confluence Scoring
    # -----------------------------------------------------------------------
    def _confluence_score(
        self,
        snap: TechnicalSnapshot,
        price: float
    ) -> Tuple[float, float]:
        """
        Score bullish and bearish confluence.
        Each factor adds +1 to bullish or bearish score.
        Maximum score: ~10
        """
        bull = 0.0
        bear = 0.0

        # ADX + DI
        if snap.trend_direction == "UP" and snap.adx and snap.adx > 20:
            bull += 1.5
        elif snap.trend_direction == "DOWN" and snap.adx and snap.adx > 20:
            bear += 1.5

        # EMA stack
        if snap.ema_stack == "BULLISH":
            bull += 1.0
        elif snap.ema_stack == "BEARISH":
            bear += 1.0

        # VWAP position
        if snap.vwap_position == "ABOVE":
            bull += 1.0
        elif snap.vwap_position == "BELOW":
            bear += 1.0

        # Bollinger position
        if snap.price_position == "ABOVE_UPPER":
            bull += 0.5
        elif snap.price_position == "BELOW_LOWER":
            bear += 0.5

        # RSI
        if snap.rsi_zone == "OVERBOUGHT":
            bear += 0.5  # Potential reversal
        elif snap.rsi_zone == "OVERSOLD":
            bull += 0.5

        # FVG proximity (within 0.3% of price = confluence)
        if snap.nearest_fvg_bull and abs(snap.nearest_fvg_bull.midpoint - price) / price < 0.003:
            bull += 1.5
        if snap.nearest_fvg_bear and abs(snap.nearest_fvg_bear.midpoint - price) / price < 0.003:
            bear += 1.5

        # Order Block proximity
        if snap.nearest_ob_bull and abs(snap.nearest_ob_bull.midpoint - price) / price < 0.003:
            bull += 1.5
        if snap.nearest_ob_bear and abs(snap.nearest_ob_bear.midpoint - price) / price < 0.003:
            bear += 1.5

        # Structure
        if snap.structure == "UPTREND":
            bull += 0.5
        elif snap.structure == "DOWNTREND":
            bear += 0.5

        # In FVG or OB = very high confluence
        if snap.in_fvg or snap.in_order_block:
            # Add to whichever side price structure supports
            if snap.trend_direction == "UP":
                bull += 1.0
            else:
                bear += 1.0

        return round(bull, 2), round(bear, 2)

    # -----------------------------------------------------------------------
    # Candle Pattern Helpers
    # -----------------------------------------------------------------------
    def is_bullish_engulfing(self, df: pd.DataFrame) -> bool:
        if len(df) < 2:
            return False
        prev, curr = df.iloc[-2], df.iloc[-1]
        return (
            prev["close"] < prev["open"] and  # Previous bearish
            curr["close"] > curr["open"] and  # Current bullish
            curr["open"] <= prev["close"] and
            curr["close"] >= prev["open"]
        )

    def is_bearish_engulfing(self, df: pd.DataFrame) -> bool:
        if len(df) < 2:
            return False
        prev, curr = df.iloc[-2], df.iloc[-1]
        return (
            prev["close"] > prev["open"] and  # Previous bullish
            curr["close"] < curr["open"] and  # Current bearish
            curr["open"] >= prev["close"] and
            curr["close"] <= prev["open"]
        )

    def is_pin_bar(self, candle: pd.Series, direction: str = "BULL") -> bool:
        """Pin bar (hammer/shooting star) detection."""
        body = abs(candle["close"] - candle["open"])
        total_range = candle["high"] - candle["low"]
        if total_range == 0:
            return False
        upper_wick = candle["high"] - max(candle["open"], candle["close"])
        lower_wick = min(candle["open"], candle["close"]) - candle["low"]

        if direction == "BULL":
            # Hammer: long lower wick, small body at top
            return lower_wick > 2 * body and upper_wick < body
        else:
            # Shooting star: long upper wick, small body at bottom
            return upper_wick > 2 * body and lower_wick < body
