"""
Hybrid optimizer combining rule-based + ML-based parameter optimization.

Rule adaptation handles recent performance. ML model predicts win probability
for new trades and suggests parameter adjustments based on feature importance.
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
import logging

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

from .rule_adapter import RuleAdapter

logger = logging.getLogger(__name__)


class HybridOptimizer:
    """Combines rule-based and ML-based optimization."""

    def __init__(self, config: Dict[str, Any], params_path: str = "params.json"):
        """
        Initialize HybridOptimizer.

        Args:
            config: Configuration dict with keys like:
                - update_frequency (trades): how often to run optimization
                - ml_model_type: 'rf' or 'gb'
                - min_trades_for_ml: minimum trades before ML kicks in (default 30)
            params_path: Path to parameters JSON
        """
        self.config = config
        self.params_path = Path(params_path)
        self.rule_adapter = RuleAdapter(params_path)
        self.ml_model = None
        self.ml_trained = False
        self.param_history = []
        self.last_optimization_trade_count = 0

        self.update_frequency = config.get("update_frequency", 5)
        self.model_type = config.get("ml_model_type", "rf")
        self.min_trades_for_ml = config.get("min_trades_for_ml", 30)

    def load_params(self) -> Dict[str, Any]:
        """Load parameters from file."""
        return self.rule_adapter.load_params()

    def save_params(self, params: Dict[str, Any]) -> None:
        """Save parameters to file."""
        self.rule_adapter.save_params(params)

    def _extract_ml_features(self, trade: Dict[str, Any]) -> List[float]:
        """
        Extract ML features from a trade dict.

        Features: iv_percentile, adx, regime, dte, time_of_day_min,
                  vix, day_of_week, confidence_score, spot_vs_vwap_pct,
                  fvg_nearby, ob_nearby

        Args:
            trade: Trade dict

        Returns:
            List of feature values
        """
        features = []

        # IV percentile (0-100)
        iv_pct = trade.get("iv_percentile_at_entry", 50.0)
        features.append(float(iv_pct) / 100.0)

        # ADX (0-100)
        adx = trade.get("adx_at_entry", 25.0)
        features.append(float(adx) / 100.0)

        # Regime (1-5, normalize to 0-1)
        regime = trade.get("regime", 1)
        features.append(float(regime) / 5.0)

        # Days to expiry
        dte = trade.get("dte_at_entry", 7)
        features.append(float(dte) / 30.0)  # Normalize to 0-1

        # Time of day (minutes since 9:15 AM)
        time_min = trade.get("time_of_day_minutes", 0)
        features.append(float(time_min) / 360.0)  # 6 hours = 360 min

        # VIX
        vix = trade.get("vix_at_entry", 20.0)
        features.append(float(vix) / 50.0)  # Normalize

        # Day of week (0-6)
        dow = trade.get("day_of_week", 2)
        features.append(float(dow) / 6.0)

        # Confidence score (0-5)
        conf = trade.get("confidence_score", 3)
        features.append(float(conf) / 5.0)

        # Spot vs VWAP percentage (-5% to +5% range)
        spot_vwap = trade.get("spot_vs_vwap_pct", 0.0)
        features.append((float(spot_vwap) + 5.0) / 10.0)

        # FVG nearby (bool -> 0/1)
        fvg = 1.0 if trade.get("fvg_nearby", False) else 0.0
        features.append(fvg)

        # OB nearby (bool -> 0/1)
        ob = 1.0 if trade.get("ob_nearby", False) else 0.0
        features.append(ob)

        return features

    def _train_ml_model(self, trade_history: List[Dict[str, Any]]) -> bool:
        """
        Train ML model on trade history.

        Args:
            trade_history: List of completed trades

        Returns:
            True if training successful, False otherwise
        """
        if len(trade_history) < self.min_trades_for_ml:
            logger.info(
                f"Insufficient trades for ML: {len(trade_history)} < {self.min_trades_for_ml}"
            )
            return False

        try:
            # Extract features and targets
            X = []
            y = []

            for trade in trade_history:
                features = self._extract_ml_features(trade)
                X.append(features)
                # Target: 1 if profitable, 0 otherwise
                target = 1 if trade.get("pnl_rupees", 0) > 0 else 0
                y.append(target)

            X = np.array(X)
            y = np.array(y)

            # Split data (70/30)
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.3, random_state=42
            )

            # Train model
            if self.model_type == "rf":
                self.ml_model = RandomForestClassifier(
                    n_estimators=50,
                    max_depth=8,
                    random_state=42,
                    n_jobs=-1,
                )
            else:  # gb
                self.ml_model = GradientBoostingClassifier(
                    n_estimators=50,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                )

            self.ml_model.fit(X_train, y_train)

            # Evaluate
            y_pred = self.ml_model.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)

            logger.info(f"ML Model trained. Type: {self.model_type}. Accuracy: {accuracy:.1%}")

            if accuracy < 0.55:
                logger.warning(f"Model accuracy {accuracy:.1%} < 55%. Ignoring ML suggestions.")
                self.ml_trained = False
                return False

            self.ml_trained = True
            return True

        except Exception as e:
            logger.error(f"ML training failed: {e}")
            self.ml_trained = False
            return False

    def get_win_probability(self, trade_features: Dict[str, Any]) -> float:
        """
        Get win probability for a new trade using ML model.

        Args:
            trade_features: Trade feature dict

        Returns:
            Probability 0-1 (0.5 if model not trained)
        """
        if not self.ml_trained or self.ml_model is None:
            return 0.5

        try:
            X = np.array([self._extract_ml_features(trade_features)])
            prob = self.ml_model.predict_proba(X)[0, 1]  # Probability of class 1
            return float(prob)
        except Exception as e:
            logger.warning(f"Error computing win probability: {e}")
            return 0.5

    def _get_ml_suggestions(
        self, trade_history: List[Dict[str, Any]], params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate parameter suggestions based on ML feature importance.

        Args:
            trade_history: Trade history
            params: Current parameters

        Returns:
            Dict of suggested parameter changes
        """
        suggestions = {}

        if not self.ml_trained or self.ml_model is None:
            return suggestions

        try:
            # Get feature importances
            importances = self.ml_model.feature_importances_
            feature_names = [
                "iv_percentile",
                "adx",
                "regime",
                "dte",
                "time_of_day",
                "vix",
                "day_of_week",
                "confidence",
                "spot_vs_vwap",
                "fvg_nearby",
                "ob_nearby",
            ]

            # Find most important features
            top_indices = np.argsort(importances)[-3:][::-1]

            logger.info(
                f"Top 3 features: "
                f"{feature_names[top_indices[0]]} ({importances[top_indices[0]]:.3f}), "
                f"{feature_names[top_indices[1]]} ({importances[top_indices[1]]:.3f}), "
                f"{feature_names[top_indices[2]]} ({importances[top_indices[2]]:.3f})"
            )

            # Get recent trades and stats
            recent_trades = trade_history[-20:]
            iv_at_entry = [
                t.get("iv_percentile_at_entry", 50) for t in recent_trades if t.get("pnl_rupees", 0) > 0
            ]
            avg_win_iv = np.mean(iv_at_entry) if iv_at_entry else 50.0

            # Suggestion 1: Adjust confidence_threshold based on confidence importance
            conf_importance = importances[7]
            if conf_importance > 0.15:
                win_rate = sum(1 for t in recent_trades if t.get("pnl_rupees", 0) > 0) / len(
                    recent_trades
                )
                if win_rate > 0.5:
                    suggestions["confidence_threshold"] = max(2, params["confidence_threshold"] - 1)
                    logger.info("ML: Lower confidence threshold (high win rate)")

            # Suggestion 2: Adjust IV threshold based on IV importance
            iv_importance = importances[0]
            if iv_importance > 0.15:
                if avg_win_iv < 40:
                    suggestions["iv_buy_threshold"] = min(
                        50, params["iv_buy_threshold"] + 5
                    )
                    logger.info("ML: Raise IV threshold (good wins at low IV)")

            return suggestions

        except Exception as e:
            logger.warning(f"ML suggestions generation failed: {e}")
            return {}

    def update(
        self, trade_history: List[Dict[str, Any]], force: bool = False
    ) -> Dict[str, Any]:
        """
        Update parameters based on trade history.

        Called after every N trades (or on demand). Runs rule adaptation first,
        then ML if sufficient trades. Merges results and saves.

        Args:
            trade_history: All trades so far
            force: If True, run optimization regardless of trade count

        Returns:
            Updated parameters
        """
        trade_count = len(trade_history)
        should_update = (
            force
            or (trade_count - self.last_optimization_trade_count) >= self.update_frequency
        )

        if not should_update:
            logger.debug(
                f"Not yet time to update. {trade_count - self.last_optimization_trade_count} / {self.update_frequency} trades."
            )
            return self.load_params()

        logger.info(
            f"Starting optimization. Trade count: {trade_count}. "
            f"Recent trades: {min(20, trade_count)}"
        )

        # Load current params
        current_params = self.load_params()

        # Step 1: Rule-based adaptation
        recent_trades = trade_history[-50:]  # Last 50 trades
        adapted_params = self.rule_adapter.adapt(recent_trades, current_params)

        # Step 2: ML optimization (if enough trades)
        ml_suggestions = {}
        if trade_count >= self.min_trades_for_ml:
            self._train_ml_model(trade_history)
            ml_suggestions = self._get_ml_suggestions(trade_history, adapted_params)

        # Step 3: Merge suggestions
        final_params = adapted_params.copy()
        for key, value in ml_suggestions.items():
            if key in RuleAdapter.PARAM_BOUNDS:
                min_val, max_val = RuleAdapter.PARAM_BOUNDS[key]
                final_params[key] = max(min_val, min(max_val, value))
                logger.info(f"Applied ML suggestion: {key} = {final_params[key]}")

        # Step 4: Save and record
        self.save_params(final_params)
        self.param_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "trade_count": trade_count,
                "params": final_params.copy(),
            }
        )
        self.last_optimization_trade_count = trade_count

        logger.info(f"Optimization complete. {len(ml_suggestions)} ML suggestions applied.")
        return final_params

    def get_param_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Get recent parameter history.

        Args:
            limit: Max recent entries

        Returns:
            List of parameter snapshots
        """
        return self.param_history[-limit:]
