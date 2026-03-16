"""
Hidden Markov Model for NIFTY 50 Market Regime Detection.
Trained on: returns, realized volatility, VIX change, ADX normalized.
Maps 5 HMM states → 5 trading regimes.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import pickle
import logging

try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    GaussianHMM = None

logger = logging.getLogger(__name__)


class NiftyHMM:
    """Hidden Markov Model for market regime detection."""
    
    def __init__(self, n_states=5, random_state=42):
        """
        Initialize HMM model.
        
        Args:
            n_states (int): Number of hidden states. Default 5.
            random_state (int): Random seed for reproducibility.
        """
        self.n_states = n_states
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.state_to_regime = {}
        self._is_fitted = False
        
        if not HMM_AVAILABLE:
            logger.warning("hmmlearn not available. HMM regime detection disabled.")
    
    def prepare_features(self, ohlcv_df: pd.DataFrame, vix_series: pd.Series) -> np.ndarray:
        """
        Prepare feature matrix for HMM.
        
        Features:
        1. Log returns (1-period)
        2. Realized volatility (10-period rolling std of returns)
        3. VIX percent change (1-period)
        4. ADX normalized (0-1, calculated externally or derived)
        
        Args:
            ohlcv_df (pd.DataFrame): OHLCV data with columns: open, high, low, close, volume
            vix_series (pd.Series): VIX series aligned with ohlcv_df
        
        Returns:
            np.ndarray: Feature matrix, shape (n_samples, 4)
        """
        df = ohlcv_df.copy()
        
        # Feature 1: Log returns (1-period)
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Feature 2: Realized volatility (10-period rolling std)
        df['realized_vol'] = df['log_returns'].rolling(window=10).std()
        
        # Feature 3: VIX percent change
        vix_pct_change = vix_series.pct_change()
        df['vix_pct_change'] = vix_pct_change
        
        # Feature 4: ADX normalized (if present in df, else compute simple momentum)
        if 'adx' in df.columns:
            # Normalize ADX to 0-1
            df['adx_normalized'] = df['adx'] / 100.0
        else:
            # Fallback: use momentum-based proxy
            df['adx_normalized'] = (df['close'] - df['close'].rolling(14).min()) / \
                                  (df['close'].rolling(14).max() - df['close'].rolling(14).min() + 1e-6)
        
        # Select features and drop NaN rows
        features = df[['log_returns', 'realized_vol', 'vix_pct_change', 'adx_normalized']].values
        
        # Remove NaN rows (first ~15 rows due to rolling calculations)
        valid_idx = ~np.isnan(features).any(axis=1)
        features = features[valid_idx]
        
        logger.info(f"Prepared {features.shape[0]} feature vectors with {features.shape[1]} features.")
        return features
    
    def fit(self, ohlcv_df: pd.DataFrame, vix_series: pd.Series) -> dict:
        """
        Fit HMM model to historical data.
        
        Args:
            ohlcv_df (pd.DataFrame): OHLCV data
            vix_series (pd.Series): VIX series
        
        Returns:
            dict: Training metrics including convergence, BIC, AIC
        """
        if not HMM_AVAILABLE:
            logger.error("hmmlearn not available. Cannot fit HMM.")
            return {"error": "hmmlearn_not_available"}
        
        features = self.prepare_features(ohlcv_df, vix_series)
        
        if features.shape[0] < 200:
            logger.warning(f"Only {features.shape[0]} samples. Minimum 200 required.")
            return {"error": f"insufficient_samples: {features.shape[0]}"}
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Fit GaussianHMM
        try:
            self.model = GaussianHMM(n_components=self.n_states, 
                                     covariance_type="full",
                                     n_iter=100,
                                     random_state=self.random_state)
            self.model.fit(features_scaled)
            self._is_fitted = True
            
            # Auto-map HMM states to trading regimes
            self._map_states_to_regimes(features_scaled)
            
            metrics = {
                "converged": self.model.monitor_.converged,
                "n_iter": self.model.monitor_.iter,
                "bic": self.model.bic(features_scaled),
                "aic": self.model.aic(features_scaled),
                "state_mapping": self.state_to_regime
            }
            
            logger.info(f"HMM fitted. Converged: {metrics['converged']}. "
                       f"States → Regimes: {self.state_to_regime}")
            return metrics
        
        except Exception as e:
            logger.error(f"HMM fit failed: {e}")
            return {"error": str(e)}
    
    def _map_states_to_regimes(self, features_scaled: np.ndarray):
        """
        Auto-map HMM states to trading regimes based on state characteristics.
        
        Regime mapping:
        - Low vol + trending (ADX high) = Regime 1
        - High vol + trending (ADX high) = Regime 2
        - Low vol + choppy (ADX low) = Regime 3
        - High vol + choppy (ADX low) = Regime 4
        - Extreme vol = Regime 5
        
        Args:
            features_scaled (np.ndarray): Scaled feature matrix
        """
        self.state_to_regime = {}
        
        # Predict states for all samples
        hidden_states = self.model.predict(features_scaled)
        
        # Compute mean characteristics per state
        state_chars = {}
        for state in range(self.n_states):
            mask = hidden_states == state
            state_chars[state] = {
                'vol': np.mean(features_scaled[mask, 1]),  # realized_vol
                'adx': np.mean(features_scaled[mask, 3]),  # adx_normalized
                'vix_change': np.mean(features_scaled[mask, 2])  # vix_pct_change
            }
        
        # Sort states by characteristics and assign regimes
        regime_assignments = {}
        for state, chars in state_chars.items():
            vol = chars['vol']
            adx = chars['adx']
            vix_change = chars['vix_change']
            
            # Classify regime
            if abs(vix_change) > 0.5:  # Extreme volatility
                regime = 5
            elif vol > np.median([state_chars[s]['vol'] for s in state_chars]):
                # High volatility
                if adx > 0.5:
                    regime = 2  # High vol + trending
                else:
                    regime = 4  # High vol + choppy
            else:
                # Low volatility
                if adx > 0.5:
                    regime = 1  # Low vol + trending
                else:
                    regime = 3  # Low vol + choppy
            
            regime_assignments[state] = regime
        
        self.state_to_regime = regime_assignments
    
    def predict_current_state(self, recent_df: pd.DataFrame, vix_series: pd.Series) \
            -> tuple:
        """
        Predict current HMM state and mapped regime.
        
        Args:
            recent_df (pd.DataFrame): Recent OHLCV data (last 50+ candles)
            vix_series (pd.Series): Recent VIX series
        
        Returns:
            tuple: (hmm_state, regime_number, confidence)
                   hmm_state: 0-4 (raw state)
                   regime_number: 1-5 (trading regime)
                   confidence: posterior probability (0-1)
        """
        if not self._is_fitted:
            logger.warning("HMM not fitted. Cannot predict state.")
            return (None, None, 0.0)
        
        if recent_df.shape[0] < 50:
            logger.warning(f"Only {recent_df.shape[0]} samples. Need 50+ for prediction.")
            return (None, None, 0.0)
        
        try:
            features = self.prepare_features(recent_df, vix_series)
            
            if features.shape[0] < 10:
                logger.warning("Insufficient valid features after preparation.")
                return (None, None, 0.0)
            
            features_scaled = self.scaler.transform(features)
            
            # Predict state for last sample
            current_state = self.model.predict(features_scaled)[-1]
            
            # Get confidence (posterior probability)
            posteriors = self.model.predict_proba(features_scaled)
            confidence = posteriors[-1, current_state]
            
            # Map to regime
            regime = self.state_to_regime.get(current_state, None)
            
            if regime is None:
                logger.error(f"State {current_state} not mapped to regime.")
                return (current_state, None, confidence)
            
            return (current_state, regime, float(confidence))
        
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return (None, None, 0.0)
    
    def save(self, path: str):
        """Save model to pickle file."""
        try:
            with open(path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'state_to_regime': self.state_to_regime,
                    'n_states': self.n_states,
                    'timestamp': datetime.now().isoformat()
                }, f)
            logger.info(f"HMM model saved to {path}")
        except Exception as e:
            logger.error(f"Failed to save HMM model: {e}")
    
    def load(self, path: str) -> bool:
        """Load model from pickle file."""
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.state_to_regime = data['state_to_regime']
            self.n_states = data['n_states']
            self._is_fitted = True
            logger.info(f"HMM model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load HMM model: {e}")
            return False
    
    @property
    def is_fitted(self) -> bool:
        """Check if model is fitted."""
        return self._is_fitted
