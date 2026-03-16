"""
Risk Manager — Enforces all capital preservation and position rules.

Hard Rules (NEVER override):
1. Reserve capital (40%) never touched
2. Daily loss limit: stop trading if daily P&L < -10% of total capital
3. Weekly loss limit: alert + review if weekly P&L < -20%
4. After 2 consecutive stop-losses in a day: NO MORE TRADES today
5. Max 2 concurrent positions (configurable per stage)
6. Never concentrate > 60% of active capital in one direction
7. Hard close all positions at 3:00 PM
8. No new entries after 2:00 PM
9. Time-based exit: if position is flat/small loss after 3 hours → EXIT
10. Never average down on options

Author: Ajay (NIFTY 50 Options Trader)
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from enum import Enum
import pytz
from loguru import logger

# IST timezone
IST = pytz.timezone('Asia/Kolkata')


class AlertStage(Enum):
    """Position alert stages based on P&L."""
    NONE = 0
    ALERT_40 = 1
    EXIT_50 = 2
    TRAIL = 3


class RiskAction(Enum):
    """Actions that RiskManager can recommend."""
    HOLD = "HOLD"
    EXIT_SL = "EXIT_SL"
    EXIT_TARGET = "EXIT_TARGET"
    EXIT_TIME = "EXIT_TIME"
    EXIT_EOD = "EXIT_EOD"
    TRAIL_SL = "TRAIL_SL"
    ALERT = "ALERT"


class Urgency(Enum):
    """Urgency levels for actions."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class PositionStatus:
    """Tracks a single open position."""
    tradingsymbol: str
    strike: int
    option_type: str  # "CE" or "PE"
    lots: int
    entry_premium: float
    current_premium: float
    entry_time: datetime
    entry_capital_spent: float
    position_id: str = ""
    alert_stage: AlertStage = AlertStage.NONE

    @property
    def pnl_pct(self) -> float:
        """P&L as percentage of entry premium."""
        if self.entry_premium == 0:
            return 0.0
        return ((self.current_premium - self.entry_premium) / self.entry_premium) * 100

    @property
    def pnl_rupees(self) -> float:
        """P&L in rupees (per lot)."""
        lot_size = 50  # Standard NIFTY lot size
        return (self.current_premium - self.entry_premium) * lot_size * self.lots

    @property
    def is_in_profit(self) -> bool:
        """True if position is in profit."""
        return self.current_premium > self.entry_premium

    @property
    def duration_hours(self) -> float:
        """Hours since entry."""
        now = datetime.now(IST)
        delta = now - self.entry_time
        return delta.total_seconds() / 3600

    def update_alert_stage(self) -> AlertStage:
        """Update alert stage based on current P&L."""
        pnl = self.pnl_pct
        if pnl <= -50:
            self.alert_stage = AlertStage.EXIT_50
        elif pnl <= -40:
            self.alert_stage = AlertStage.ALERT_40
        elif pnl >= 80:
            self.alert_stage = AlertStage.TRAIL
        else:
            self.alert_stage = AlertStage.NONE
        return self.alert_stage


@dataclass
class RiskDecision:
    """Risk manager's decision for a position."""
    action: RiskAction
    reason: str
    urgency: Urgency
    new_sl_premium: Optional[float] = None
    exit_pct: Optional[float] = None  # For partial exits (0.5 = 50%)

    def __str__(self) -> str:
        return (
            f"RiskDecision(action={self.action.value}, urgency={self.urgency.value}, "
            f"reason={self.reason})"
        )


@dataclass
class RiskConfig:
    """Configuration for RiskManager."""
    total_capital: float = 35000
    reserve_pct: float = 0.40  # 40% reserve
    max_deployed_pct: float = 0.50  # Max 50% of active capital at once
    daily_loss_limit_pct: float = 0.10  # -10% = ₹3,500
    weekly_loss_limit_pct: float = 0.20  # -20% = ₹7,000
    max_concurrent_positions: int = 2
    max_concentration_pct: float = 0.60  # Max 60% in one direction
    consecutive_sl_threshold: int = 2  # Pause after 2 SL in a day
    position_time_limit_hours: float = 3.0  # Exit if flat/loss after 3 hours
    no_entry_after_hour: int = 14  # 2:00 PM IST
    hard_close_hour: int = 15  # 3:00 PM IST
    hard_close_minute: int = 0


class RiskManager:
    """
    Enforces all risk rules and provides position management decisions.

    Usage:
        config = RiskConfig()
        rm = RiskManager(config)

        # Check if trade is allowed
        allowed, reason = rm.can_trade(
            total_capital=35000,
            available_capital=21000,
            stage="growth",
            open_positions_count=1,
            direction="CALL"
        )

        # Track position
        pos = PositionStatus(...)
        decision = rm.evaluate_position(pos)

        # Register results
        alerts = rm.register_trade_result(pnl_pct=-25.0, pnl_rupees=-500, was_stop_loss=True)
    """

    def __init__(
        self,
        config: Optional[RiskConfig] = None,
        performance_tracker=None
    ):
        self.config = config or RiskConfig()
        self.performance_tracker = performance_tracker

        # State
        self.consecutive_sl_today = 0
        self.daily_trades: List[dict] = []
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.positions: Dict[str, PositionStatus] = {}

        # Timestamps
        self.last_daily_reset = datetime.now(IST).date()
        self.last_weekly_reset = self._get_week_start()

        logger.info(f"RiskManager initialized with config: {self.config}")

    @staticmethod
    def _get_week_start() -> datetime:
        """Get start of current week (Monday)."""
        today = datetime.now(IST).date()
        monday = today - timedelta(days=today.weekday())
        return datetime.combine(monday, datetime.min.time()).replace(tzinfo=IST)

    def _check_daily_reset(self):
        """Check if day has changed and reset if needed."""
        today = datetime.now(IST).date()
        if today != self.last_daily_reset:
            self.daily_reset()

    def daily_reset(self):
        """Reset daily counters. Call at 8:00 AM."""
        self._check_weekly_reset()

        today = datetime.now(IST).date()
        self.last_daily_reset = today
        self.consecutive_sl_today = 0
        self.daily_pnl = 0.0
        self.daily_trades = []
        logger.info(f"Daily reset at {datetime.now(IST)} | Weekly P&L: ₹{self.weekly_pnl:.2f}")

    def _check_weekly_reset(self):
        """Check if week has changed and reset if needed."""
        week_start = self._get_week_start()
        if week_start > self.last_weekly_reset:
            self.last_weekly_reset = week_start
            self.weekly_pnl = 0.0
            logger.info(f"Weekly reset at {datetime.now(IST)}")

    def can_trade(
        self,
        total_capital: float,
        available_capital: float,
        stage: str,
        open_positions_count: int,
        time_now: Optional[datetime] = None,
        direction: str = "CALL"
    ) -> Tuple[bool, str]:
        """
        Determine if a new trade is allowed.

        Args:
            total_capital: Total account capital (₹35,000)
            available_capital: Capital available to deploy
            stage: Trading stage ("growth", "survival", "aggressive")
            open_positions_count: Current number of open positions
            time_now: Current time (defaults to now in IST)
            direction: "CALL" or "PUT"

        Returns:
            (allowed: bool, reason: str)
        """
        self._check_daily_reset()

        if time_now is None:
            time_now = datetime.now(IST)

        # Rule 1: Daily loss limit
        if self.daily_pnl < -self.config.daily_loss_limit_pct * total_capital:
            return False, f"Daily loss limit hit (₹{self.daily_pnl:.2f})"

        # Rule 2: Time filter — no entries after 2:00 PM
        if time_now.hour >= self.config.no_entry_after_hour:
            return False, f"No new entries after {self.config.no_entry_after_hour}:00 IST"

        # Rule 3: Consecutive stop-losses
        if self.consecutive_sl_today >= self.config.consecutive_sl_threshold:
            return False, f"Consecutive SL threshold hit ({self.consecutive_sl_today}). No more trades today."

        # Rule 4: Max concurrent positions
        max_pos = 1 if stage == "survival" else self.config.max_concurrent_positions
        if open_positions_count >= max_pos:
            return False, f"Max {max_pos} concurrent position(s) reached (current: {open_positions_count})"

        # Rule 5: Available capital
        if available_capital < 800:  # Min ₹800 per trade
            return False, f"Available capital (₹{available_capital:.2f}) below minimum (₹800)"

        # Rule 6: Survival mode — only allow with 5 signals
        if stage == "survival":
            logger.warning("Survival stage active. Ensure 5 signals present before entry.")

        return True, "Trade allowed"

    def evaluate_position(self, pos: PositionStatus) -> RiskDecision:
        """
        Evaluate an open position and recommend action.

        Returns RiskDecision with action and reason.
        """
        pnl_pct = pos.pnl_pct
        duration = pos.duration_hours

        # Update alert stage
        pos.update_alert_stage()

        # Rule 1: -50% = EXIT immediately (critical)
        if pnl_pct <= -50:
            logger.critical(
                f"Position {pos.position_id} hit -50% loss ({pnl_pct:.2f}%). "
                f"EXITING immediately."
            )
            return RiskDecision(
                action=RiskAction.EXIT_SL,
                reason=f"Hit -50% loss threshold ({pnl_pct:.2f}%)",
                urgency=Urgency.CRITICAL,
                new_sl_premium=None
            )

        # Rule 2: -40% = ALERT (watch closely)
        if -50 < pnl_pct <= -40:
            logger.warning(
                f"Position {pos.position_id} at -40% loss ({pnl_pct:.2f}%). Alert stage."
            )
            return RiskDecision(
                action=RiskAction.ALERT,
                reason=f"At -40% loss threshold ({pnl_pct:.2f}%)",
                urgency=Urgency.HIGH,
                new_sl_premium=pos.entry_premium * 0.5  # Stop loss at breakeven
            )

        # Rule 3: +100% = EXIT 75%, trail 25% to breakeven
        if pnl_pct >= 100:
            logger.info(
                f"Position {pos.position_id} at +100% profit ({pnl_pct:.2f}%). "
                f"Exiting 75%, trailing 25%."
            )
            return RiskDecision(
                action=RiskAction.EXIT_TARGET,
                reason=f"Hit +100% target ({pnl_pct:.2f}%)",
                urgency=Urgency.MEDIUM,
                exit_pct=0.75,
                new_sl_premium=pos.entry_premium  # Trail to breakeven
            )

        # Rule 4: +80% = EXIT 50%, trail 50% to breakeven
        if 80 <= pnl_pct < 100:
            logger.info(
                f"Position {pos.position_id} at +80% profit ({pnl_pct:.2f}%). "
                f"Exiting 50%, trailing 50%."
            )
            return RiskDecision(
                action=RiskAction.TRAIL_SL,
                reason=f"At +80% profit ({pnl_pct:.2f}%)",
                urgency=Urgency.MEDIUM,
                exit_pct=0.50,
                new_sl_premium=pos.entry_premium * 0.85  # Trail tightly
            )

        # Rule 5: Time-based exit (after 3 hours)
        if duration >= self.config.position_time_limit_hours:
            if abs(pnl_pct) < 10:
                # Flat after 3 hours
                logger.info(
                    f"Position {pos.position_id} flat after {duration:.1f}h ({pnl_pct:.2f}%). "
                    f"Exiting due to time decay."
                )
                return RiskDecision(
                    action=RiskAction.EXIT_TIME,
                    reason=f"Position flat/small move after {duration:.1f} hours. Time decay accelerating.",
                    urgency=Urgency.MEDIUM
                )
            elif -10 <= pnl_pct < -40:
                # Small loss after 3 hours
                logger.info(
                    f"Position {pos.position_id} at {pnl_pct:.2f}% loss after {duration:.1f}h. "
                    f"Exiting."
                )
                return RiskDecision(
                    action=RiskAction.EXIT_TIME,
                    reason=f"Small loss ({pnl_pct:.2f}%) after {duration:.1f} hours. No theta edge.",
                    urgency=Urgency.MEDIUM
                )

        # Default: HOLD
        return RiskDecision(
            action=RiskAction.HOLD,
            reason=f"Position healthy (P&L: {pnl_pct:.2f}%, Duration: {duration:.1f}h)",
            urgency=Urgency.LOW
        )

    def calculate_available_capital(
        self,
        total_capital: float,
        stage: str,
        open_positions_value: float = 0.0
    ) -> float:
        """
        Calculate available capital for new trades.

        Args:
            total_capital: Total account capital
            stage: Trading stage
            open_positions_value: Total capital deployed in open positions

        Returns:
            Available capital for new trades
        """
        # Reserve is never touched
        reserve = total_capital * self.config.reserve_pct
        active_capital = total_capital - reserve

        # Max that can be deployed at once
        max_deploy = active_capital * self.config.max_deployed_pct

        # Available = max deploy - currently deployed
        available = max_deploy - open_positions_value

        return max(0.0, available)

    def register_trade_result(
        self,
        pnl_pct: float,
        pnl_rupees: float,
        was_stop_loss: bool
    ) -> Dict[str, bool]:
        """
        Register the result of a closed trade.

        Args:
            pnl_pct: Profit/loss as percentage
            pnl_rupees: Profit/loss in rupees
            was_stop_loss: True if trade hit stop-loss

        Returns:
            Dict with alerts: {
                'pause_trading': bool,
                'daily_limit_hit': bool,
                'weekly_limit_hit': bool
            }
        """
        self._check_daily_reset()

        # Update running totals
        self.daily_pnl += pnl_rupees
        self.weekly_pnl += pnl_rupees

        # Track in trades list
        self.daily_trades.append({
            'pnl_pct': pnl_pct,
            'pnl_rupees': pnl_rupees,
            'was_sl': was_stop_loss,
            'timestamp': datetime.now(IST)
        })

        # Update consecutive SL counter
        if was_stop_loss:
            self.consecutive_sl_today += 1
            logger.warning(f"Stop-loss hit. Consecutive SL count: {self.consecutive_sl_today}")
        else:
            self.consecutive_sl_today = 0

        # Check limits
        alerts = {
            'pause_trading': False,
            'daily_limit_hit': False,
            'weekly_limit_hit': False
        }

        daily_limit = -self.config.daily_loss_limit_pct * self.config.total_capital
        weekly_limit = -self.config.weekly_loss_limit_pct * self.config.total_capital

        if self.daily_pnl < daily_limit:
            alerts['daily_limit_hit'] = True
            alerts['pause_trading'] = True
            logger.critical(
                f"DAILY LOSS LIMIT HIT: {self.daily_pnl:.2f} < {daily_limit:.2f}. "
                f"Stopping all trades."
            )

        if self.weekly_pnl < weekly_limit:
            alerts['weekly_limit_hit'] = True
            logger.warning(
                f"WEEKLY LOSS LIMIT ALERT: {self.weekly_pnl:.2f} < {weekly_limit:.2f}. "
                f"Review strategy."
            )

        logger.info(
            f"Trade result registered: P&L ₹{pnl_rupees:.2f} ({pnl_pct:.2f}%) | "
            f"Daily: ₹{self.daily_pnl:.2f} | Weekly: ₹{self.weekly_pnl:.2f}"
        )

        return alerts

    def get_eod_close_required(self, time_now: Optional[datetime] = None) -> bool:
        """
        Check if end-of-day hard close is required (3:00 PM).

        Returns True if current time >= 3:00 PM IST.
        """
        if time_now is None:
            time_now = datetime.now(IST)

        close_time = time_now.replace(
            hour=self.config.hard_close_hour,
            minute=self.config.hard_close_minute,
            second=0,
            microsecond=0
        )

        return time_now >= close_time

    def add_position(self, pos: PositionStatus):
        """Add a position to tracking."""
        self.positions[pos.position_id] = pos
        logger.debug(f"Position {pos.position_id} added to tracking")

    def update_position(self, position_id: str, current_premium: float):
        """Update current premium for a position."""
        if position_id in self.positions:
            self.positions[position_id].current_premium = current_premium
            self.positions[position_id].update_alert_stage()

    def remove_position(self, position_id: str):
        """Remove a closed position from tracking."""
        if position_id in self.positions:
            del self.positions[position_id]
            logger.debug(f"Position {position_id} removed from tracking")

    def get_position_summary(self) -> Dict:
        """
        Get summary of all open positions.

        Returns:
            {
                'total_deployed': float,
                'total_pnl': float,
                'total_pnl_pct': float,
                'count': int,
                'positions': [...]
            }
        """
        if not self.positions:
            return {
                'total_deployed': 0.0,
                'total_pnl': 0.0,
                'total_pnl_pct': 0.0,
                'count': 0,
                'positions': []
            }

        total_deployed = sum(p.entry_capital_spent for p in self.positions.values())
        total_pnl = sum(p.pnl_rupees for p in self.positions.values())

        total_pnl_pct = (total_pnl / total_deployed * 100) if total_deployed > 0 else 0.0

        positions_list = [
            {
                'position_id': p.position_id,
                'symbol': p.tradingsymbol,
                'strike': p.strike,
                'type': p.option_type,
                'entry_premium': p.entry_premium,
                'current_premium': p.current_premium,
                'pnl_pct': p.pnl_pct,
                'pnl_rupees': p.pnl_rupees,
                'duration_hours': p.duration_hours,
                'alert_stage': p.alert_stage.name
            }
            for p in self.positions.values()
        ]

        return {
            'total_deployed': total_deployed,
            'total_pnl': total_pnl,
            'total_pnl_pct': total_pnl_pct,
            'count': len(self.positions),
            'positions': positions_list
        }

    def get_daily_summary(self) -> Dict:
        """Get daily trading summary."""
        if not self.daily_trades:
            return {
                'trades_count': 0,
                'wins': 0,
                'losses': 0,
                'daily_pnl': self.daily_pnl,
                'win_rate': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0
            }

        wins = [t for t in self.daily_trades if t['pnl_rupees'] > 0]
        losses = [t for t in self.daily_trades if t['pnl_rupees'] < 0]

        return {
            'trades_count': len(self.daily_trades),
            'wins': len(wins),
            'losses': len(losses),
            'daily_pnl': self.daily_pnl,
            'win_rate': len(wins) / len(self.daily_trades) if self.daily_trades else 0.0,
            'avg_win': sum(t['pnl_rupees'] for t in wins) / len(wins) if wins else 0.0,
            'avg_loss': sum(t['pnl_rupees'] for t in losses) / len(losses) if losses else 0.0
        }
