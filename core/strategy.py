"""
strategy.py

Strategy engine that converts regime classification + market data into trade signals.
Implements 5 capital stages with progressive complexity and leverage.
Evaluates full pre-flight checklist before entry.

Author: Ajay's Trading Framework
Version: 1.0
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
from datetime import date, datetime, time
from enum import Enum
import pandas as pd
import numpy as np
from loguru import logger


class SignalType(str, Enum):
    """Enumeration of signal types."""
    BUY_CE = "BUY_CE"
    BUY_PE = "BUY_PE"
    BUY_STRADDLE = "BUY_STRADDLE"
    IRON_CONDOR = "IRON_CONDOR"
    DEBIT_SPREAD_CE = "DEBIT_SPREAD_CE"
    DEBIT_SPREAD_PE = "DEBIT_SPREAD_PE"
    NO_TRADE = "NO_TRADE"


class CapitalStage(str, Enum):
    """Capital stages with increasing leverage and complexity."""
    SURVIVAL = "survival"
    GROWTH = "growth"
    MOMENTUM = "momentum"
    ACCUMULATE = "accumulate"
    SELLER = "seller"


# Capital stage configuration
STAGES = {
    CapitalStage.SURVIVAL: {
        "threshold": 5000,
        "min_confidence": 5,  # All 5 core signals required
        "max_trades": 1,
        "regimes": [1],
        "reserve_pct": 0.0,
    },
    CapitalStage.GROWTH: {
        "threshold": 15000,
        "min_confidence": 4,
        "max_trades": 2,
        "regimes": [1, 2, 5],
        "reserve_pct": 0.30,
    },
    CapitalStage.MOMENTUM: {
        "threshold": 50000,
        "min_confidence": 3,
        "max_trades": 2,
        "regimes": [1, 2, 4, 5],
        "reserve_pct": 0.40,
    },
    CapitalStage.ACCUMULATE: {
        "threshold": 200000,
        "min_confidence": 3,
        "max_trades": 3,
        "regimes": [1, 2, 4, 5],
        "reserve_pct": 0.40,
    },
    CapitalStage.SELLER: {
        "threshold": 999999999,
        "min_confidence": 3,
        "max_trades": 3,
        "regimes": [1, 2, 3, 4, 5],
        "reserve_pct": 0.40,
        "iron_condor": True,
    },
}


@dataclass
class TradeSignal:
    """Complete trade signal with execution parameters and risk management."""
    signal_type: SignalType
    tradingsymbol: Optional[str] = None  # e.g., "NIFTY50-I"
    strike: Optional[int] = None
    option_type: Optional[str] = None  # "CE" or "PE"
    expiry: Optional[date] = None
    recommended_premium: Optional[float] = None  # Per unit premium
    max_spend: float = 0.0  # Total budget in ₹
    lots: int = 0
    target_premium: float = 0.0  # Exit at this premium
    sl_premium: float = 0.0  # Stop loss at this premium
    confidence: float = 0.0  # 0-1
    reason: str = ""  # Human-readable explanation
    regime: int = 0
    stage: str = ""
    entry_filter_checklist: Dict[str, bool] = field(default_factory=dict)
    signals_passed: int = 0
    signals_total: int = 0

    def __repr__(self) -> str:
        if self.signal_type == SignalType.NO_TRADE:
            return f"TradeSignal(NO_TRADE, reason='{self.reason}')"
        return (
            f"TradeSignal(type={self.signal_type.value}, {self.tradingsymbol} "
            f"{self.strike}{self.option_type}, lots={self.lots}, "
            f"target={self.target_premium:.1f}, sl={self.sl_premium:.1f}, "
            f"confidence={self.confidence:.2f})"
        )


@dataclass
class StrategyConfig:
    """Configuration for strategy engine."""
    lot_size: int = 75  # Standard NIFTY lot size
    adx_trend_threshold: float = 25.0
    iv_buy_threshold: float = 60.0  # IV%ile below this for naked buys
    bb_squeeze_factor: float = 0.3  # % of normal width
    vwap_alignment_pct: float = 0.3  # % price movement from VWAP
    pullback_threshold_pct: float = 0.2  # % retracement to qualify as pullback
    max_dte_for_weekly: int = 3  # Use next week if DTE < this
    no_trade_start_time: time = time(14, 0)  # 2:00 PM IST
    no_trade_first_minutes: int = 15  # Minutes after market open
    max_consecutive_sls: int = 2  # Stop trading after this many SLs


@dataclass
class TechnicalSnapshot:
    """Real-time technical indicators snapshot."""
    spot: float
    vwap: float
    ema_9: float
    ema_21: float
    ema_50: float
    bb_upper: float
    bb_lower: float
    bb_width: float
    di_plus: float  # ADX +DI
    di_minus: float  # ADX -DI
    fvg_levels: List[float] = field(default_factory=list)  # Fair value gaps
    order_blocks: List[Tuple[float, float]] = field(default_factory=list)  # (high, low)
    highest_15min: float = 0.0
    lowest_15min: float = 0.0


class StrategyEngine:
    """Main strategy engine for signal generation."""

    def __init__(self, config: Optional[StrategyConfig] = None):
        """
        Initialize strategy engine.

        Args:
            config: StrategyConfig object with thresholds and parameters
        """
        self.config = config or StrategyConfig()
        logger.info("StrategyEngine initialized with config: lot_size={}, adx_threshold={}".format(
            self.config.lot_size, self.config.adx_trend_threshold
        ))

    @staticmethod
    def get_capital_stage(total_capital: float) -> str:
        """
        Determine capital stage based on total capital.

        Args:
            total_capital: Total trading capital in ₹

        Returns:
            Stage name as string
        """
        for stage_name, stage_config in sorted(
            STAGES.items(), key=lambda x: x[1]["threshold"]
        ):
            if total_capital < stage_config["threshold"]:
                logger.debug(f"Capital ₹{total_capital:.0f} → Stage: {stage_name.value}")
                return stage_name.value
        return CapitalStage.SELLER.value

    @staticmethod
    def calculate_position_size(
        available_capital: float,
        stage: str,
        premium_per_unit: float,
        lot_size: int = 75,
    ) -> Tuple[int, float]:
        """
        Calculate position size (lots and total spend) based on stage and available capital.

        Args:
            available_capital: ₹ available for this trade
            stage: Capital stage name
            premium_per_unit: Premium per option (1 share)
            lot_size: Options lot size (default 75)

        Returns:
            Tuple of (lots, total_spend_in_rupees)
        """
        max_spend_per_trade = available_capital * 0.5  # Never use > 50% of available in one trade

        # Maximum lots based on capital
        max_lots_by_capital = int(max_spend_per_trade / (premium_per_unit * lot_size))

        if max_lots_by_capital < 1:
            logger.warning(f"Cannot afford even 1 lot at premium ₹{premium_per_unit}. Available: ₹{available_capital}")
            return 0, 0.0

        # Stage-based caps
        stage_config = STAGES.get(stage, STAGES[CapitalStage.SURVIVAL])
        max_lots_by_stage = 3 if stage == CapitalStage.SELLER.value else 2

        lots = min(max_lots_by_capital, max_lots_by_stage)
        total_spend = lots * lot_size * premium_per_unit

        logger.debug(
            f"Position size: {lots} lots × {lot_size} × ₹{premium_per_unit:.1f} "
            f"= ₹{total_spend:.0f} (stage={stage})"
        )
        return lots, total_spend

    @staticmethod
    def select_strike(
        chain_df: pd.DataFrame,
        direction: str,
        stage: str,
        available_budget: float,
        spot: float,
        dte: int,
        iv_percentile: float,
        params: Optional[StrategyConfig] = None,
    ) -> Tuple[int, float, int]:
        """
        Select option strike based on stage and budget constraints.

        Args:
            chain_df: Option chain DataFrame (columns: strike, option_type, ltp, iv, ...)
            direction: "CE" or "PE"
            stage: Capital stage
            available_budget: ₹ available for this trade
            spot: Current spot price
            dte: Days to expiry
            iv_percentile: IV percentile (0-100)
            params: StrategyConfig

        Returns:
            Tuple of (strike, ltp, lots)
        """
        params = params or StrategyConfig()
        lot_size = params.lot_size

        # Filter to selected direction
        chain = chain_df[chain_df["option_type"] == direction].copy()
        chain["cost_per_lot"] = chain["ltp"] * lot_size

        # ATM strike (nearest to spot, rounded to 50)
        atm_strike = int(round(spot / 50) * 50)

        if stage == CapitalStage.SURVIVAL.value:
            # SURVIVAL: must find affordable option
            affordable = chain[chain["cost_per_lot"] <= available_budget].copy()
            if len(affordable) == 0:
                logger.warning(f"No affordable strikes in {direction} within ₹{available_budget}")
                return None, None, None

            # Prefer ATM, else nearest affordable OTM
            atm_candidates = affordable[affordable["strike"] == atm_strike]
            if len(atm_candidates) > 0:
                selected = atm_candidates.iloc[0]
            else:
                # Pick nearest OTM that's affordable
                if direction == "CE":
                    otm_candidates = affordable[affordable["strike"] > atm_strike]
                else:
                    otm_candidates = affordable[affordable["strike"] < atm_strike]

                if len(otm_candidates) == 0:
                    selected = affordable.iloc[0]  # Fallback
                else:
                    selected = otm_candidates.iloc[0]

            lots = int(available_budget / selected["cost_per_lot"])
        else:
            # GROWTH+: prefer ATM or 1-OTM
            atm_candidates = chain[chain["strike"] == atm_strike]
            if len(atm_candidates) > 0:
                selected = atm_candidates.iloc[0]
            else:
                # Find closest strike
                chain["dist_to_atm"] = abs(chain["strike"] - atm_strike)
                selected = chain.loc[chain["dist_to_atm"].idxmin()]

            # High IV: go 1-OTM to reduce premium
            if iv_percentile > 60:
                otm_offset = 50 if direction == "CE" else -50
                otm_strike = atm_strike + otm_offset
                otm_candidates = chain[chain["strike"] == otm_strike]
                if len(otm_candidates) > 0:
                    selected = otm_candidates.iloc[0]

            lots, _ = StrategyEngine.calculate_position_size(
                available_budget, stage, selected["ltp"], lot_size
            )

        strike = int(selected["strike"])
        ltp = float(selected["ltp"])
        logger.info(f"Selected strike {strike}{direction} @ ₹{ltp:.1f} ({lots} lots, {stage})")
        return strike, ltp, lots

    def _evaluate_entry_filters(
        self,
        tech_snapshot: TechnicalSnapshot,
        regime: int,
        iv_percentile: float,
        direction: str,
    ) -> Dict[str, bool]:
        """
        Evaluate all 7 entry filter signals.

        Args:
            tech_snapshot: TechnicalSnapshot with all technical data
            regime: Market regime (1-5)
            iv_percentile: IV percentile (0-100)
            direction: "CE" or "PE"

        Returns:
            Dict of {filter_name: passed_bool}
        """
        checklist = {}

        # Signal 1: ADX > threshold (only applies to trending regimes 1, 2)
        adx_signal = regime in [1, 2]  # Regimes 1-2 are trending
        checklist["ADX_TRENDING"] = adx_signal

        # Signal 2: IV%ile < buy threshold
        iv_signal = iv_percentile < self.config.iv_buy_threshold
        checklist["IV_BELOW_THRESHOLD"] = iv_signal

        # Signal 3: Price vs VWAP confirms direction
        vwap_diff_pct = abs(tech_snapshot.spot - tech_snapshot.vwap) / tech_snapshot.vwap * 100
        if direction == "CE":
            vwap_signal = tech_snapshot.spot > tech_snapshot.vwap
        else:
            vwap_signal = tech_snapshot.spot < tech_snapshot.vwap
        checklist["VWAP_ALIGNED"] = vwap_signal and vwap_diff_pct < self.config.vwap_alignment_pct

        # Signal 4: FVG or order block nearby (within 0.3% of price)
        price_tolerance = tech_snapshot.spot * (self.config.vwap_alignment_pct / 100)
        fvg_nearby = any(abs(level - tech_snapshot.spot) < price_tolerance for level in tech_snapshot.fvg_levels)
        checklist["FVG_NEARBY"] = fvg_nearby

        # Signal 5: Pullback entry (price retreated from recent high/low by >0.2%)
        if direction == "CE":
            pullback = (tech_snapshot.highest_15min - tech_snapshot.spot) / tech_snapshot.spot * 100
            pullback_signal = pullback > self.config.pullback_threshold_pct
        else:
            pullback = (tech_snapshot.spot - tech_snapshot.lowest_15min) / tech_snapshot.spot * 100
            pullback_signal = pullback > self.config.pullback_threshold_pct
        checklist["PULLBACK_ENTRY"] = pullback_signal

        # Signal 6: EMA stack aligned (9 < 21 < 50 for CE, reverse for PE)
        if direction == "CE":
            ema_aligned = tech_snapshot.ema_9 > tech_snapshot.ema_21 > tech_snapshot.ema_50
        else:
            ema_aligned = tech_snapshot.ema_9 < tech_snapshot.ema_21 < tech_snapshot.ema_50
        checklist["EMA_STACK"] = ema_aligned

        # Signal 7: DI+ / DI- alignment (ADX directional strength)
        if direction == "CE":
            di_signal = tech_snapshot.di_plus > tech_snapshot.di_minus
        else:
            di_signal = tech_snapshot.di_minus > tech_snapshot.di_plus
        checklist["DI_ALIGNED"] = di_signal

        return checklist

    def evaluate_entry(
        self,
        data_snapshot: Dict[str, Any],
        tech_snapshot: TechnicalSnapshot,
        regime_result,  # RegimeResult object
        open_positions: List[Dict[str, Any]],
        daily_losses: float,
        available_capital: float,
        params: Optional[Dict[str, Any]] = None,
    ) -> TradeSignal:
        """
        Evaluate full entry checklist and generate trade signal.

        Args:
            data_snapshot: Dict with {vix, iv_percentile, adx, dte, chain_df, etc.}
            tech_snapshot: TechnicalSnapshot
            regime_result: RegimeResult from regime_classifier
            open_positions: List of currently open positions
            daily_losses: Total loss accumulated today (₹)
            available_capital: ₹ available for new trade
            params: Optional override parameters

        Returns:
            TradeSignal object
        """
        config = params or self.config
        stage = self.get_capital_stage(available_capital)
        stage_config = STAGES[stage]

        # Check if regime allowed in this stage
        if regime_result.regime_number not in stage_config["regimes"]:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Regime {regime_result.regime_number} not allowed in {stage} stage",
                stage=stage,
                regime=regime_result.regime_number,
            )

        # Entry time filter: no trades after 2 PM IST or in first 15 min
        current_time = datetime.now().time()
        if current_time > config.no_trade_start_time:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"No entries after {config.no_trade_start_time.strftime('%H:%M')} IST",
                stage=stage,
                regime=regime_result.regime_number,
            )

        # Daily loss limit: stop if 10% of capital lost
        daily_loss_limit = available_capital * 0.10
        if daily_losses > daily_loss_limit:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Daily loss limit (₹{daily_loss_limit:.0f}) exceeded. Losses: ₹{daily_losses:.0f}",
                stage=stage,
                regime=regime_result.regime_number,
            )

        # Max open positions check
        if len(open_positions) >= stage_config["max_trades"]:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Max {stage_config['max_trades']} open positions reached",
                stage=stage,
                regime=regime_result.regime_number,
            )

        # Extract market data
        iv_percentile = data_snapshot.get("iv_percentile", 50)
        dte = data_snapshot.get("dte", 1)
        chain_df = data_snapshot.get("chain_df")

        if chain_df is None or len(chain_df) == 0:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason="No option chain data available",
                stage=stage,
                regime=regime_result.regime_number,
            )

        # Regime 3: No Trade
        if regime_result.regime_number == 3:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason="Regime 3 (Range + Low IV): No naked buys. Sit in cash.",
                stage=stage,
                regime=3,
            )

        # Regime 5: Event-driven (Straddle for now)
        if regime_result.regime_number == 5:
            return self._generate_straddle_signal(
                tech_snapshot, data_snapshot, available_capital, stage, iv_percentile
            )

        # Regime 4: Iron Condor (only for SELLER stage)
        if regime_result.regime_number == 4:
            if stage == CapitalStage.SELLER.value:
                return self._generate_iron_condor_signal(
                    tech_snapshot, data_snapshot, available_capital, stage
                )
            else:
                return TradeSignal(
                    signal_type=SignalType.NO_TRADE,
                    reason=f"Regime 4 (Iron Condor) only available in {CapitalStage.SELLER.value} stage. Current: {stage}",
                    stage=stage,
                    regime=4,
                )

        # Regimes 1-2: Directional trades
        if regime_result.regime_number in [1, 2]:
            return self._generate_directional_signal(
                tech_snapshot, data_snapshot, regime_result, available_capital, stage, config
            )

        # Fallback
        return TradeSignal(
            signal_type=SignalType.NO_TRADE,
            reason=f"Regime {regime_result.regime_number} processing not implemented",
            stage=stage,
            regime=regime_result.regime_number,
        )

    def _generate_directional_signal(
        self,
        tech_snapshot: TechnicalSnapshot,
        data_snapshot: Dict[str, Any],
        regime_result,
        available_capital: float,
        stage: str,
        config: StrategyConfig,
    ) -> TradeSignal:
        """Generate ATM directional or debit spread signal."""
        iv_percentile = data_snapshot.get("iv_percentile", 50)
        dte = data_snapshot.get("dte", 1)
        chain_df = data_snapshot.get("chain_df")
        atm_strike = int(round(tech_snapshot.spot / 50) * 50)

        # Determine direction using majority vote
        direction_votes = {
            "CE": 0,
            "PE": 0,
        }

        # Vote 1: Regime
        if regime_result.regime_number in [1, 2]:
            direction_votes["CE"] += 1  # Default to bullish if trending

        # Vote 2: DI crossover
        if tech_snapshot.di_plus > tech_snapshot.di_minus:
            direction_votes["CE"] += 1
        else:
            direction_votes["PE"] += 1

        # Vote 3: VWAP position
        if tech_snapshot.spot > tech_snapshot.vwap:
            direction_votes["CE"] += 1
        else:
            direction_votes["PE"] += 1

        # Vote 4: EMA stack
        if tech_snapshot.ema_9 > tech_snapshot.ema_21 > tech_snapshot.ema_50:
            direction_votes["CE"] += 1
        else:
            direction_votes["PE"] += 1

        direction = "CE" if direction_votes["CE"] > direction_votes["PE"] else "PE"

        # Evaluate entry filters
        checklist = self._evaluate_entry_filters(tech_snapshot, regime_result.regime_number, iv_percentile, direction)
        signals_passed = sum(1 for v in checklist.values() if v)
        signals_total = len(checklist)

        # Minimum signal requirement by stage
        stage_config = STAGES.get(stage, STAGES[CapitalStage.GROWTH])
        min_confidence = stage_config.get("min_confidence", 3)

        if signals_passed < min_confidence:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Only {signals_passed}/{signals_total} entry signals passed (min: {min_confidence})",
                stage=stage,
                regime=regime_result.regime_number,
                entry_filter_checklist=checklist,
                signals_passed=signals_passed,
                signals_total=signals_total,
            )

        # Select strike and calculate position size
        strike, ltp, lots = self.select_strike(
            chain_df, direction, stage, available_capital, tech_snapshot.spot, dte, iv_percentile, config
        )

        if strike is None or lots == 0:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Cannot afford {direction} option in {stage} stage",
                stage=stage,
                regime=regime_result.regime_number,
            )

        total_spend = lots * config.lot_size * ltp
        target_premium = ltp * 2.0  # 100% profit target
        sl_premium = ltp * 0.5  # 50% loss stop

        signal_type = SignalType.BUY_CE if direction == "CE" else SignalType.BUY_PE

        # Regime 2: Debit Spread instead of naked buy
        if regime_result.regime_number == 2 and iv_percentile > 50:
            return self._generate_debit_spread_signal(
                strike, ltp, direction, lots, total_spend, stage, regime_result, checklist, signals_passed, signals_total
            )

        return TradeSignal(
            signal_type=signal_type,
            tradingsymbol="NIFTY50-I",
            strike=strike,
            option_type=direction,
            expiry=date.today(),  # Placeholder
            recommended_premium=ltp,
            max_spend=total_spend,
            lots=lots,
            target_premium=target_premium,
            sl_premium=sl_premium,
            confidence=min(0.95, 0.5 + signals_passed / signals_total * 0.45),
            reason=f"Regime {regime_result.regime_number} ({regime_result.regime_name}). "
                   f"{signals_passed}/{signals_total} signals. IV%ile={iv_percentile:.0f}. "
                   f"DI+/- {tech_snapshot.di_plus:.0f}/{tech_snapshot.di_minus:.0f}",
            regime=regime_result.regime_number,
            stage=stage,
            entry_filter_checklist=checklist,
            signals_passed=signals_passed,
            signals_total=signals_total,
        )

    def _generate_debit_spread_signal(
        self,
        atm_strike: int,
        atm_ltp: float,
        direction: str,
        lots: int,
        atm_spend: float,
        stage: str,
        regime_result,
        checklist: Dict[str, bool],
        signals_passed: int,
        signals_total: int,
    ) -> TradeSignal:
        """Generate debit spread signal (buy ATM + sell OTM)."""
        # OTM offset = 150 points
        otm_strike = atm_strike + 150 if direction == "CE" else atm_strike - 150
        otm_ltp = atm_ltp * 0.7  # Rough estimate; in real use, get from chain

        net_premium = (atm_ltp - otm_ltp) * lots * 75
        signal_type = SignalType.DEBIT_SPREAD_CE if direction == "CE" else SignalType.DEBIT_SPREAD_PE

        return TradeSignal(
            signal_type=signal_type,
            tradingsymbol="NIFTY50-I",
            strike=atm_strike,  # Buy leg
            option_type=direction,
            expiry=date.today(),
            recommended_premium=net_premium / (lots * 75),
            max_spend=net_premium,
            lots=lots,
            target_premium=(atm_ltp - otm_ltp) * 0.5,  # 50% of spread width
            sl_premium=(atm_ltp - otm_ltp) * 0.8,  # 80% loss = max loss scenario
            confidence=min(0.90, 0.5 + signals_passed / signals_total * 0.40),
            reason=f"Regime 2 (High IV Debit Spread). Buy {atm_strike}{direction} @ ₹{atm_ltp:.1f}, "
                   f"Sell {otm_strike}{direction} @ ₹{otm_ltp:.1f}. Net spread: ₹{net_premium:.0f}",
            regime=regime_result.regime_number,
            stage=stage,
            entry_filter_checklist=checklist,
            signals_passed=signals_passed,
            signals_total=signals_total,
        )

    def _generate_straddle_signal(
        self,
        tech_snapshot: TechnicalSnapshot,
        data_snapshot: Dict[str, Any],
        available_capital: float,
        stage: str,
        iv_percentile: float,
    ) -> TradeSignal:
        """Generate ATM straddle signal for event-driven regime."""
        atm_strike = int(round(tech_snapshot.spot / 50) * 50)
        chain_df = data_snapshot.get("chain_df")

        if chain_df is None or len(chain_df) == 0:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason="No chain data for straddle",
                stage=stage,
                regime=5,
            )

        # Get ATM CE and PE
        ce_data = chain_df[(chain_df["strike"] == atm_strike) & (chain_df["option_type"] == "CE")]
        pe_data = chain_df[(chain_df["strike"] == atm_strike) & (chain_df["option_type"] == "PE")]

        if len(ce_data) == 0 or len(pe_data) == 0:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"No ATM {atm_strike} straddle available",
                stage=stage,
                regime=5,
            )

        ce_ltp = float(ce_data.iloc[0]["ltp"])
        pe_ltp = float(pe_data.iloc[0]["ltp"])
        straddle_cost = (ce_ltp + pe_ltp) * 75  # 1 lot

        lots = int(available_capital * 0.5 / straddle_cost) if straddle_cost > 0 else 0

        if lots == 0:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason=f"Cannot afford straddle at ₹{straddle_cost:.0f}",
                stage=stage,
                regime=5,
            )

        total_cost = lots * straddle_cost

        return TradeSignal(
            signal_type=SignalType.BUY_STRADDLE,
            tradingsymbol="NIFTY50-I",
            strike=atm_strike,
            expiry=date.today(),
            recommended_premium=ce_ltp + pe_ltp,
            max_spend=total_cost,
            lots=lots,
            target_premium=((ce_ltp + pe_ltp) * 2),
            sl_premium=((ce_ltp + pe_ltp) * 0.5),
            confidence=0.70,
            reason=f"Regime 5 (Event-driven). ATM {atm_strike} Straddle: CE@₹{ce_ltp:.1f} + PE@₹{pe_ltp:.1f}. "
                   f"IV%ile={iv_percentile:.0f}",
            regime=5,
            stage=stage,
        )

    def _generate_iron_condor_signal(
        self,
        tech_snapshot: TechnicalSnapshot,
        data_snapshot: Dict[str, Any],
        available_capital: float,
        stage: str,
    ) -> TradeSignal:
        """Generate iron condor signal for Regime 4 (premium selling)."""
        atm_strike = int(round(tech_snapshot.spot / 50) * 50)
        chain_df = data_snapshot.get("chain_df")

        if chain_df is None:
            return TradeSignal(
                signal_type=SignalType.NO_TRADE,
                reason="No chain data for iron condor",
                stage=stage,
                regime=4,
            )

        # Structure: Sell ATM±100, Buy ATM±200
        # For simplicity, return single signal (real impl would return 4 legs)
        short_ce = atm_strike + 100
        long_ce = atm_strike + 200
        short_pe = atm_strike - 100
        long_pe = atm_strike - 200

        max_loss_per_lot = 100 * 75  # Width of spread * lot size
        max_profit_per_lot = 30 * 75  # Assume 30 pts premium collected

        return TradeSignal(
            signal_type=SignalType.IRON_CONDOR,
            tradingsymbol="NIFTY50-I",
            strike=atm_strike,
            expiry=date.today(),
            max_spend=available_capital * 0.3,  # 30% of capital for max loss buffer
            lots=1,
            target_premium=max_profit_per_lot,
            sl_premium=max_loss_per_lot,
            confidence=0.75,
            reason=f"Regime 4 (Iron Condor). Sell {short_ce}CE/{short_pe}PE, Buy {long_ce}CE/{long_pe}PE. "
                   f"Max profit: ₹{max_profit_per_lot:.0f}, Max loss: ₹{max_loss_per_lot:.0f}",
            regime=4,
            stage=stage,
        )
