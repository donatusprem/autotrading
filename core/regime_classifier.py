"""
regime_classifier.py

Hybrid regime classification system combining rule-based logic with Hidden Markov Model.
Classifies NIFTY 50 market into 5 regimes based on IV percentile, ADX, volatility structure,
and macro events.

Author: Ajay's Trading Framework
Version: 1.0
"""

from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Any
from enum import IntEnum
from datetime import datetime, timedelta
import pickle
import numpy as np
from pathlib import Path
from loguru import logger

try:
    from hmmlearn import hmm
except ImportError:
    logger.warning("hmmlearn not installed; HMM features disabled. Install: pip install hmmlearn")
    hmm = None


class RegimeEnum(IntEnum):
    """Enum for market regimes."""
    TRENDING_LOW_IV = 1
    TRENDING_HIGH_IV = 2
    RANGE_LOW_IV = 3
    RANGE_HIGH_IV = 4
    EVENT_DRIVEN = 5


REGIME_NAMES = {
    1: "Trending + Low IV",
    2: "Trending + High IV",
    3: "Range + Low IV",
    4: "Range + High IV",
    5: "Event-driven Volatility",
}

REGIME_STRATEGIES = {
    1: "ATM Directional Buy",
    2: "Debit Spread (Bull Call / Bear Put)",
    3: "NO TRADE — Sit in Cash",
    4: "Iron Condor / Credit Spread",
    5: "Straddle / Directional (Post-Event)",
}


@dataclass
class RegimeResult:
    """Output of regime classification."""
    regime_number: int  # 1-5
    regime_name: str
    confidence: float  # 0-1
    recommended_strategy: str
    signals_aligned: List[str] = field(default_factory=list)
    signals_against: List[str] = field(default_factory=list)
    rule_based_regime: int = 1
    hmm_regime: Optional[int] = None
    hmm_confidence: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def __repr__(self) -> str:
        return (
            f"RegimeResult(regime={self.regime_number} '{self.regime_name}', "
            f"confidence={self.confidence:.2f}, strategy='{self.recommended_strategy}')"
        )


class RuleBasedClassifier:
    """Rule-based regime classifier using IV percentile, ADX, BB squeeze, and events."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize rule-based classifier with configurable thresholds.

        Args:
            config: Dict with keys like 'iv_high_threshold', 'iv_low_threshold', 'adx_trend_threshold', etc.
        """
        self.config = config or {}
        self.iv_high_threshold = self.config.get("iv_high_threshold", 60)
        self.iv_low_threshold = self.config.get("iv_low_threshold", 25)
        self.adx_trend_threshold = self.config.get("adx_trend_threshold", 25)
        self.adx_range_threshold = self.config.get("adx_range_threshold", 20)
        self.vix_high_threshold = self.config.get("vix_high_threshold", 25)
        self.event_iv_threshold = self.config.get("event_iv_threshold", 70)

    def classify(
        self,
        iv_percentile: float,
        adx: float,
        adx_direction: str,
        bb_squeeze: bool,
        vix: float,
        macro_event_within_48h: bool,
    ) -> RegimeResult:
        """
        Classify market regime using rule-based logic.

        Args:
            iv_percentile: IV percentile (0-100)
            adx: ADX value from 15-min chart
            adx_direction: "UP", "DOWN", or "SIDEWAYS"
            bb_squeeze: True if Bollinger Band width compressed
            vix: Current India VIX level
            macro_event_within_48h: True if major event within 48 hours

        Returns:
            RegimeResult object
        """
        signals_aligned = []
        signals_against = []

        # Priority: Check for event-driven regime first (Regime 5)
        if macro_event_within_48h and iv_percentile > self.event_iv_threshold:
            signals_aligned.append(f"Macro event within 48h + IV%ile={iv_percentile:.1f} (>{self.event_iv_threshold})")
            logger.info("EVENT-DRIVEN regime detected due to macro event and high IV")
            return RegimeResult(
                regime_number=5,
                regime_name=REGIME_NAMES[5],
                confidence=0.95,
                recommended_strategy=REGIME_STRATEGIES[5],
                signals_aligned=signals_aligned,
                rule_based_regime=5,
            )

        # Determine if trending or range-bound (ADX primary signal)
        is_trending = adx > self.adx_trend_threshold
        is_range_bound = adx < self.adx_range_threshold

        if is_trending:
            signals_aligned.append(f"ADX={adx:.1f} > {self.adx_trend_threshold} (TRENDING)")
        elif is_range_bound:
            signals_aligned.append(f"ADX={adx:.1f} < {self.adx_range_threshold} (RANGE-BOUND)")
        else:
            # Neutral zone: 20 < ADX < 25
            signals_aligned.append(f"ADX={adx:.1f} (TRANSITION ZONE)")
            is_range_bound = True  # Default to range for margin of safety

        # Determine if IV is high or low
        iv_is_high = iv_percentile > self.iv_high_threshold
        iv_is_low = iv_percentile < self.iv_low_threshold

        if iv_is_high:
            signals_aligned.append(f"IV%ile={iv_percentile:.1f} > {self.iv_high_threshold} (HIGH IV)")
        elif iv_is_low:
            signals_aligned.append(f"IV%ile={iv_percentile:.1f} < {self.iv_low_threshold} (LOW IV)")
        else:
            signals_aligned.append(f"IV%ile={iv_percentile:.1f} (NEUTRAL IV)")
            # Default for edge cases
            iv_is_low = True if iv_percentile < 40 else False

        # Additional technical signals
        if bb_squeeze:
            signals_aligned.append("Bollinger Band SQUEEZE detected (volatility contraction)")
        else:
            signals_against.append("BB not in squeeze (volatility expansion)")

        if vix > self.vix_high_threshold:
            signals_aligned.append(f"VIX={vix:.1f} elevated (>={self.vix_high_threshold})")
        else:
            signals_aligned.append(f"VIX={vix:.1f} normal/low")

        # Classification logic
        if is_trending:
            if iv_is_high:
                regime = 2
                confidence = 0.85 if not bb_squeeze else 0.75
            elif iv_is_low:
                regime = 1
                confidence = 0.90 if not bb_squeeze else 0.80
            else:
                # Neutral IV in trending: default to low IV regime
                regime = 1
                confidence = 0.70
        else:  # Range-bound
            if iv_is_high:
                regime = 4
                confidence = 0.85 if bb_squeeze else 0.75
            elif iv_is_low:
                regime = 3
                confidence = 0.90 if bb_squeeze else 0.80
            else:
                regime = 3
                confidence = 0.70

        logger.info(
            f"Rule-based classification: Regime {regime} ({REGIME_NAMES[regime]}), "
            f"confidence={confidence:.2f}"
        )

        return RegimeResult(
            regime_number=regime,
            regime_name=REGIME_NAMES[regime],
            confidence=confidence,
            recommended_strategy=REGIME_STRATEGIES[regime],
            signals_aligned=signals_aligned,
            signals_against=signals_against,
            rule_based_regime=regime,
        )


class HMMRegimeClassifier:
    """Hidden Markov Model-based regime classifier for temporal regime transitions."""

    def __init__(self, n_states: int = 5, random_state: int = 42):
        """
        Initialize HMM classifier.

        Args:
            n_states: Number of HMM states (default 5 for 5 regimes)
            random_state: Random seed for reproducibility
        """
        if hmm is None:
            logger.warning("hmmlearn not available; HMM disabled")
            self.model = None
            return

        self.n_states = n_states
        self.random_state = random_state
        self.model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", random_state=random_state)
        self.is_fitted = False
        self.state_to_regime = {}  # Maps HMM state -> regime number
        self.feature_scaler_mean = None
        self.feature_scaler_std = None

    def fit(self, features_df) -> bool:
        """
        Fit HMM on historical features.

        Args:
            features_df: DataFrame with columns ['returns', 'realized_vol', 'vix_change', 'adx_normalized']
                         Must have at least 200 rows

        Returns:
            True if fitting succeeded, False otherwise
        """
        if self.model is None:
            logger.warning("HMM model not initialized (hmmlearn missing)")
            return False

        if len(features_df) < 200:
            logger.warning(f"Insufficient data for HMM fitting: {len(features_df)} < 200 samples")
            return False

        required_cols = ["returns", "realized_vol", "vix_change", "adx_normalized"]
        if not all(col in features_df.columns for col in required_cols):
            logger.error(f"Missing required columns. Need: {required_cols}")
            return False

        try:
            X = features_df[required_cols].values
            # Standardize features
            self.feature_scaler_mean = X.mean(axis=0)
            self.feature_scaler_std = X.std(axis=0) + 1e-6
            X_scaled = (X - self.feature_scaler_mean) / self.feature_scaler_std

            # Fit HMM
            self.model.fit(X_scaled)
            self.is_fitted = True

            # Map HMM states to regimes based on learned properties
            # States with high volatility → Regime 2 (High IV)
            # States with low volatility → Regime 1 (Low IV)
            # States with high VIX → Regime 5 (Event)
            state_means = self.model.means_
            state_covars = self.model.covars_
            vix_change_idx = 2

            regimes = []
            for state_idx in range(self.n_states):
                vix_signal = state_means[state_idx, vix_change_idx]
                volatility_signal = state_means[state_idx, 1]

                if vix_signal > 1.0:  # High VIX change
                    regime = 5
                elif volatility_signal > 0.5:
                    regime = 2
                else:
                    regime = 1
                regimes.append(regime)

            self.state_to_regime = {i: regimes[i] for i in range(self.n_states)}
            logger.info(f"HMM fitted successfully. State->Regime mapping: {self.state_to_regime}")
            return True

        except Exception as e:
            logger.error(f"HMM fitting failed: {e}")
            self.is_fitted = False
            return False

    def predict(self, features_df) -> Optional[int]:
        """
        Predict most likely current HMM state and map to regime.

        Args:
            features_df: DataFrame with same columns as fit()

        Returns:
            Regime number (1-5) or None if prediction fails
        """
        if not self.is_fitted or self.model is None:
            return None

        required_cols = ["returns", "realized_vol", "vix_change", "adx_normalized"]
        try:
            X = features_df[required_cols].tail(30).values  # Use last 30 samples
            X_scaled = (X - self.feature_scaler_mean) / self.feature_scaler_std

            # Predict state
            state = self.model.predict(X_scaled)[-1]  # Most recent state
            regime = self.state_to_regime.get(state, 1)
            logger.debug(f"HMM prediction: state={state} → regime={regime}")
            return regime

        except Exception as e:
            logger.error(f"HMM prediction failed: {e}")
            return None

    def save(self, path: str) -> bool:
        """Save HMM model to disk."""
        try:
            with open(path, "wb") as f:
                pickle.dump(
                    {
                        "model": self.model,
                        "state_to_regime": self.state_to_regime,
                        "scaler_mean": self.feature_scaler_mean,
                        "scaler_std": self.feature_scaler_std,
                        "is_fitted": self.is_fitted,
                    },
                    f,
                )
            logger.info(f"HMM model saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save HMM model: {e}")
            return False

    def load(self, path: str) -> bool:
        """Load HMM model from disk."""
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.state_to_regime = data["state_to_regime"]
            self.feature_scaler_mean = data["scaler_mean"]
            self.feature_scaler_std = data["scaler_std"]
            self.is_fitted = data["is_fitted"]
            logger.info(f"HMM model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load HMM model: {e}")
            return False


class RegimeClassifier:
    """
    Orchestrator combining rule-based and HMM classifiers.
    Uses weighted voting: Rule (70%) + HMM (30%).
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize regime classifier with both rule-based and HMM components.

        Args:
            config: Configuration dict for thresholds and weights
        """
        self.config = config or {}
        self.rule_classifier = RuleBasedClassifier(config)
        self.hmm_classifier = HMMRegimeClassifier(n_states=5)
        self.rule_weight = self.config.get("rule_weight", 0.7)
        self.hmm_weight = self.config.get("hmm_weight", 0.3)

    def classify(
        self,
        iv_percentile: float,
        adx: float,
        adx_direction: str,
        bb_squeeze: bool,
        vix: float,
        macro_event_within_48h: bool,
        features_df=None,
    ) -> RegimeResult:
        """
        Classify market regime using hybrid approach.

        Args:
            iv_percentile: IV percentile (0-100)
            adx: ADX value from 15-min chart
            adx_direction: "UP", "DOWN", or "SIDEWAYS"
            bb_squeeze: True if BB width compressed
            vix: Current India VIX level
            macro_event_within_48h: True if major event within 48h
            features_df: Optional DataFrame with historical features for HMM

        Returns:
            RegimeResult combining both approaches
        """
        # Rule-based classification
        rule_result = self.rule_classifier.classify(
            iv_percentile=iv_percentile,
            adx=adx,
            adx_direction=adx_direction,
            bb_squeeze=bb_squeeze,
            vix=vix,
            macro_event_within_48h=macro_event_within_48h,
        )

        # HMM-based classification (if fitted and data available)
        hmm_regime = None
        hmm_confidence = None

        if features_df is not None and len(features_df) >= 30:
            hmm_regime = self.hmm_classifier.predict(features_df)
            if hmm_regime is not None:
                hmm_confidence = 0.65  # HMM base confidence

        # Weighted combination
        if hmm_regime is not None:
            combined_regime = int(
                round(self.rule_weight * rule_result.regime_number + self.hmm_weight * hmm_regime)
            )
            combined_regime = max(1, min(5, combined_regime))  # Clamp to 1-5
            combined_confidence = (
                self.rule_weight * rule_result.confidence + self.hmm_weight * hmm_confidence
            )
            final_regime = combined_regime
        else:
            final_regime = rule_result.regime_number
            combined_confidence = rule_result.confidence

        # Return enhanced result
        final_result = RegimeResult(
            regime_number=final_regime,
            regime_name=REGIME_NAMES[final_regime],
            confidence=combined_confidence,
            recommended_strategy=REGIME_STRATEGIES[final_regime],
            signals_aligned=rule_result.signals_aligned,
            signals_against=rule_result.signals_against,
            rule_based_regime=rule_result.regime_number,
            hmm_regime=hmm_regime,
            hmm_confidence=hmm_confidence,
        )

        logger.info(
            f"Hybrid classification: Rule→{rule_result.regime_number}, "
            f"HMM→{hmm_regime}, Final→{final_result.regime_number}, "
            f"confidence={final_result.confidence:.2f}"
        )

        return final_result

    def fit_hmm(self, features_df) -> bool:
        """Fit HMM on historical data."""
        return self.hmm_classifier.fit(features_df)

    def save_hmm(self, path: str) -> bool:
        """Save HMM model."""
        return self.hmm_classifier.save(path)

    def load_hmm(self, path: str) -> bool:
        """Load HMM model."""
        return self.hmm_classifier.load(path)
