"""
Rule-based parameter adaptation for NIFTY 50 options trading.

Adjusts trading parameters based on recent trade performance statistics.
No ML required - pure rule-based adaptation.
"""

import json
from typing import List, Dict, Any, Tuple
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class RuleAdapter:
    """Adapts trading parameters based on recent trade performance."""

    # Default parameter bounds
    PARAM_BOUNDS = {
        "confidence_threshold": (2, 5),
        "position_size_multiplier": (0.5, 1.5),
        "iv_buy_threshold": (20, 50),
        "adx_trend_threshold": (20, 30),
        "target_multiplier": (0.8, 1.5),
    }

    # Default parameters
    DEFAULT_PARAMS = {
        "confidence_threshold": 3,
        "position_size_multiplier": 1.0,
        "iv_buy_threshold": 60,
        "adx_trend_threshold": 25,
        "target_multiplier": 1.0,
        "regime_active": {
            1: True,  # Trending + Low IV
            2: True,  # Trending + High IV
            3: True,  # Range-bound + Low IV (should sit in cash)
            4: True,  # Range-bound + High IV
            5: True,  # Event-driven Volatility
        },
        "regime_confidence": {
            1: 1.0,
            2: 1.0,
            3: 1.0,
            4: 1.0,
            5: 1.0,
        },
    }

    def __init__(self, params_path: str = "params.json"):
        """
        Initialize RuleAdapter.

        Args:
            params_path: Path to parameters JSON file
        """
        self.params_path = Path(params_path)
        self.adaptation_history = []
        self.regime_trade_counts = defaultdict(int)
        self.regime_disabling_schedule = {}  # regime -> trades_until_reenable

    def load_params(self) -> Dict[str, Any]:
        """Load parameters from file or return defaults."""
        if self.params_path.exists():
            try:
                with open(self.params_path, "r") as f:
                    params = json.load(f)
                logger.info(f"Loaded parameters from {self.params_path}")
                return params
            except Exception as e:
                logger.warning(f"Failed to load params: {e}. Using defaults.")
                return self.DEFAULT_PARAMS.copy()
        logger.info("No params file found. Using defaults.")
        return self.DEFAULT_PARAMS.copy()

    def save_params(self, params: Dict[str, Any]) -> None:
        """Save parameters to file with timestamp."""
        params_with_meta = {
            **params,
            "_timestamp": datetime.now().isoformat(),
            "_version": params.get("_version", 0) + 1,
        }
        try:
            self.params_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.params_path, "w") as f:
                json.dump(params_with_meta, f, indent=2)
            logger.info(f"Saved parameters to {self.params_path}")
        except Exception as e:
            logger.error(f"Failed to save params: {e}")

    def _calculate_win_rate(self, trades: List[Dict]) -> float:
        """Calculate win rate from trades."""
        if not trades:
            return 0.5
        winners = sum(1 for t in trades if t.get("pnl_rupees", 0) > 0)
        return winners / len(trades)

    def _calculate_avg_win_loss_ratio(self, trades: List[Dict]) -> Tuple[float, float, float]:
        """
        Calculate average win, average loss, and their ratio.

        Returns:
            (avg_win, avg_loss, ratio)
        """
        if not trades:
            return 0.0, 0.0, 1.0

        wins = [t.get("pnl_rupees", 0) for t in trades if t.get("pnl_rupees", 0) > 0]
        losses = [abs(t.get("pnl_rupees", 0)) for t in trades if t.get("pnl_rupees", 0) < 0]

        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        ratio = avg_win / avg_loss if avg_loss > 0 else 1.0

        return avg_win, avg_loss, ratio

    def _get_consecutive_sls(self, trades: List[Dict]) -> int:
        """Count consecutive stop-losses from end of trade list."""
        count = 0
        for trade in reversed(trades):
            if trade.get("was_stop_loss", False):
                count += 1
            else:
                break
        return count

    def _get_avg_holding_time(self, trades: List[Dict]) -> float:
        """Get average holding time in minutes."""
        if not trades:
            return 0.0
        valid_trades = [t for t in trades if t.get("duration_seconds", 0) > 0]
        if not valid_trades:
            return 0.0
        return sum(t["duration_seconds"] / 60 for t in valid_trades) / len(valid_trades)

    def _get_avg_iv_at_entry(self, trades: List[Dict]) -> float:
        """Get average IV percentile at entry."""
        if not trades:
            return 50.0
        valid_trades = [t for t in trades if "iv_percentile_at_entry" in t]
        if not valid_trades:
            return 50.0
        return sum(t["iv_percentile_at_entry"] for t in valid_trades) / len(valid_trades)

    def _clip_param(self, name: str, value: float) -> float:
        """Clip parameter to valid bounds."""
        if name in self.PARAM_BOUNDS:
            min_val, max_val = self.PARAM_BOUNDS[name]
            return max(min_val, min(max_val, value))
        return value

    def adapt(self, recent_trades: List[Dict], params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapt parameters based on recent trade performance.

        Rules:
        1. Last 10 trades WR < 30% → raise confidence_threshold by 1 (cap 5)
        2. Last 10 trades WR > 60% → lower confidence_threshold by 1 (floor 2)
        3. Last 3 trades all SL → position_size_multiplier *= 0.75 (floor 0.5)
        4. Last 10 trades WR > 55% AND ratio > 1.8 → position_size_multiplier *= 1.1 (cap 1.5)
        5. Per regime: 10+ trades WR < 25% → disable regime for 20 trades
        6. Loser avg hold < 30 min → enforce 45 min min hold
        7. IV at entry > 50 for losses → lower iv_buy_threshold by 5

        Args:
            recent_trades: List of trade dicts
            params: Current parameters

        Returns:
            Updated parameters dict
        """
        old_params = params.copy()
        new_params = params.copy()
        changes = []

        if not recent_trades:
            return new_params

        # Decrement regime disabling schedule
        regimes_to_reenable = []
        for regime, trades_left in list(self.regime_disabling_schedule.items()):
            self.regime_disabling_schedule[regime] -= 1
            if self.regime_disabling_schedule[regime] <= 0:
                regimes_to_reenable.append(regime)
                del self.regime_disabling_schedule[regime]

        for regime in regimes_to_reenable:
            new_params["regime_active"][regime] = True
            changes.append(f"Re-enabled regime {regime}")

        # Rule 1 & 2: Confidence threshold based on last 10 trades
        last_10 = recent_trades[-10:]
        wr_10 = self._calculate_win_rate(last_10)

        if wr_10 < 0.30:
            old_ct = new_params["confidence_threshold"]
            new_params["confidence_threshold"] = self._clip_param(
                "confidence_threshold", old_ct + 1
            )
            if new_params["confidence_threshold"] != old_ct:
                changes.append(
                    f"Rule 1: WR={wr_10:.1%} < 30% → confidence_threshold {old_ct} → {new_params['confidence_threshold']}"
                )

        if wr_10 > 0.60:
            old_ct = new_params["confidence_threshold"]
            new_params["confidence_threshold"] = self._clip_param(
                "confidence_threshold", old_ct - 1
            )
            if new_params["confidence_threshold"] != old_ct:
                changes.append(
                    f"Rule 2: WR={wr_10:.1%} > 60% → confidence_threshold {old_ct} → {new_params['confidence_threshold']}"
                )

        # Rule 3: Last 3 all SL
        last_3 = recent_trades[-3:]
        if len(last_3) == 3 and all(t.get("was_stop_loss", False) for t in last_3):
            old_psm = new_params["position_size_multiplier"]
            new_psm = self._clip_param("position_size_multiplier", old_psm * 0.75)
            new_params["position_size_multiplier"] = new_psm
            changes.append(
                f"Rule 3: 3 consecutive SLs → position_size_multiplier {old_psm:.2f} → {new_psm:.2f}"
            )

        # Rule 4: Last 10 trades WR > 55% AND ratio > 1.8
        avg_win, avg_loss, ratio = self._calculate_avg_win_loss_ratio(last_10)
        if wr_10 > 0.55 and ratio > 1.8:
            old_psm = new_params["position_size_multiplier"]
            new_psm = self._clip_param("position_size_multiplier", old_psm * 1.1)
            new_params["position_size_multiplier"] = new_psm
            changes.append(
                f"Rule 4: WR={wr_10:.1%} & ratio={ratio:.2f} → position_size_multiplier {old_psm:.2f} → {new_psm:.2f}"
            )

        # Rule 5: Per regime - disable if WR < 25% over 10+ trades
        regime_stats = defaultdict(lambda: {"wins": 0, "total": 0})
        for trade in recent_trades:
            regime = trade.get("regime", 1)
            regime_stats[regime]["total"] += 1
            if trade.get("pnl_rupees", 0) > 0:
                regime_stats[regime]["wins"] += 1

        for regime, stats in regime_stats.items():
            if stats["total"] >= 10:
                regime_wr = stats["wins"] / stats["total"]
                if regime_wr < 0.25 and new_params["regime_active"].get(regime, True):
                    new_params["regime_active"][regime] = False
                    self.regime_disabling_schedule[regime] = 20
                    changes.append(
                        f"Rule 5: Regime {regime} WR={regime_wr:.1%} < 25% → DISABLED for 20 trades"
                    )

        # Rule 6: If loser avg hold < 30 min, add min hold constraint
        losers = [t for t in recent_trades if t.get("pnl_rupees", 0) < 0]
        if losers:
            loser_avg_hold = sum(t.get("duration_seconds", 0) / 60 for t in losers) / len(losers)
            if loser_avg_hold < 30 and "_enforce_min_hold" not in new_params:
                new_params["_enforce_min_hold"] = True
                changes.append(
                    f"Rule 6: Loser avg hold={loser_avg_hold:.0f} min < 30 → enforcing 45 min min hold"
                )

        # Rule 7: If IV > 50 for losses, lower iv_buy_threshold
        iv_losses = [
            t.get("iv_percentile_at_entry", 50)
            for t in recent_trades
            if t.get("pnl_rupees", 0) < 0
        ]
        if iv_losses and sum(1 for iv in iv_losses if iv > 50) / len(iv_losses) > 0.7:
            old_ivt = new_params["iv_buy_threshold"]
            new_ivt = self._clip_param("iv_buy_threshold", old_ivt - 5)
            new_params["iv_buy_threshold"] = new_ivt
            if new_ivt != old_ivt:
                changes.append(
                    f"Rule 7: High IV losses detected → iv_buy_threshold {old_ivt} → {new_ivt}"
                )

        # Record adaptation
        self.adaptation_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "n_trades_reviewed": len(recent_trades),
                "changes": changes,
                "old_params": old_params,
                "new_params": new_params,
            }
        )

        logger.info(f"Adaptation complete. {len(changes)} changes applied.")
        return new_params

    def get_adaptation_summary(
        self, old_params: Dict[str, Any], new_params: Dict[str, Any]
    ) -> str:
        """
        Generate human-readable adaptation summary.

        Args:
            old_params: Previous parameters
            new_params: New parameters

        Returns:
            Formatted string summary
        """
        lines = ["=== PARAMETER ADAPTATION SUMMARY ===\n"]

        # Scalar changes
        for key in self.PARAM_BOUNDS.keys():
            old_val = old_params.get(key)
            new_val = new_params.get(key)
            if old_val != new_val:
                lines.append(
                    f"  {key}: {old_val} → {new_val} {'(↑)' if new_val > old_val else '(↓)'}"
                )

        # Regime changes
        old_active = old_params.get("regime_active", {})
        new_active = new_params.get("regime_active", {})
        for regime in range(1, 6):
            old_state = old_active.get(regime, True)
            new_state = new_active.get(regime, True)
            if old_state != new_state:
                status = "ENABLED" if new_state else "DISABLED"
                lines.append(f"  Regime {regime}: {status}")

        # Confidence multipliers
        old_conf = old_params.get("regime_confidence", {})
        new_conf = new_params.get("regime_confidence", {})
        for regime in range(1, 6):
            old_mult = old_conf.get(regime, 1.0)
            new_mult = new_conf.get(regime, 1.0)
            if abs(old_mult - new_mult) > 0.01:
                lines.append(
                    f"  Regime {regime} confidence multiplier: {old_mult:.2f} → {new_mult:.2f}"
                )

        if len(lines) == 1:
            lines.append("  No changes.")

        lines.append("\n")
        return "\n".join(lines)

    def get_adaptation_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Get recent adaptation history.

        Args:
            limit: Max number of recent entries

        Returns:
            List of adaptation records
        """
        return self.adaptation_history[-limit:]

    def reset_adaptation_state(self) -> None:
        """Reset adaptation history and disabling schedule."""
        self.adaptation_history = []
        self.regime_disabling_schedule = {}
        logger.info("Adaptation state reset.")
