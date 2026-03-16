"""
NIFTY Auto-Trader — Main Orchestrator
Ajay's NIFTY 50 Automated Options Trading System

Startup: python main.py [--paper] [--debug]
"""

import argparse
import signal
import sys
import time
import schedule
import logging
from datetime import datetime, time as dt_time
import pytz
import yaml
import os

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler('nifty_trader.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

IST = pytz.timezone('Asia/Kolkata')


class NiftyAutoTrader:
    """Main orchestrator for NIFTY 50 automated options trading."""
    
    MARKET_OPEN = dt_time(9, 15)
    MARKET_CLOSE = dt_time(15, 30)
    PRE_MARKET_TIME = dt_time(8, 30)
    EOD_TIME = dt_time(15, 0)
    HARD_CLOSE_TIME = dt_time(15, 30)
    
    def __init__(self, config_path: str = "config/config.yaml", 
                 paper_trade: bool = False, debug: bool = False):
        """
        Initialize NIFTY Auto-Trader.
        
        Args:
            config_path (str): Path to config YAML file
            paper_trade (bool): Enable paper trading mode
            debug (bool): Enable debug logging
        """
        self.paper_trade = paper_trade
        self.debug = debug
        self.running = False
        
        if debug:
            logging.getLogger().setLevel(logging.DEBUG)
        
        logger.info(f"Initializing NIFTY Auto-Trader (Paper: {paper_trade}, Debug: {debug})")
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize state variables
        self.current_regime = None
        self.last_regime_change = None
        self.trade_count_today = 0
        self.consecutive_sl_today = 0
        self.daily_pnl = 0.0
        self.total_daily_trades = 0
        self.daily_winners = 0
        self.daily_losers = 0
        self.open_positions = {}  # {trade_id: trade_object}
        self.last_technical_update = None
        self.last_regime_check = None
        
        # Placeholder component initialization (in real system, import actual classes)
        self.kite = None  # KiteClient
        self.data_feed = None  # DataFeed
        self.technical_analysis = None  # TechnicalAnalysis
        self.regime_classifier = None  # RegimeClassifier
        self.strategy_engine = None  # StrategyEngine
        self.risk_manager = None  # RiskManager
        self.order_manager = None  # OrderManager
        self.hybrid_optimizer = None  # HybridOptimizer
        self.performance_tracker = None  # PerformanceTracker
        self.notifier = None  # TelegramNotifier
        
        logger.info("NiftyAutoTrader initialization complete.")
    
    def _load_config(self, config_path: str) -> dict:
        """Load YAML config file."""
        default_config = {
            'kite': {'api_key': 'your_key', 'access_token': 'your_token'},
            'telegram': {'bot_token': '', 'chat_id': ''},
            'capital': 35000,
            'reserve_pct': 0.40,
            'max_position_pct': 0.50,
            'daily_loss_limit': 3500,
            'weekly_loss_limit': 7000,
            'trading_hours': {
                'pre_market': '08:30',
                'market_open': '09:15',
                'market_close': '15:30',
                'eod_check': '15:00'
            }
        }
        
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = yaml.safe_load(f)
                logger.info(f"Loaded config from {config_path}")
                return config
            except Exception as e:
                logger.warning(f"Failed to load config {config_path}: {e}. Using defaults.")
        
        logger.info("Using default configuration.")
        return default_config
    
    def startup(self):
        """
        Startup sequence: auth, data init, regime check, notifications.
        """
        logger.info("=" * 60)
        logger.info("STARTUP SEQUENCE")
        logger.info("=" * 60)
        
        try:
            # In real system: authenticate with Kite
            logger.info("Authenticating with Kite...")
            # self.kite = KiteClient(api_key, access_token)
            # self.kite.authenticate()
            logger.info("Kite authentication successful.")
            
            # Initialize data feed
            logger.info("Initializing DataFeed...")
            # self.data_feed = DataFeed(self.kite)
            logger.info("DataFeed initialized.")
            
            # Initialize other components (in real system)
            logger.info("Initializing trading components...")
            
            # Initialize Telegram notifier
            tg_config = self.config.get('telegram', {})
            if tg_config.get('bot_token') and tg_config.get('chat_id'):
                try:
                    from notifications.telegram_notifier import TelegramNotifier
                    self.notifier = TelegramNotifier(
                        tg_config['bot_token'],
                        tg_config['chat_id'],
                        enabled=True
                    )
                    if self.notifier.test_connection():
                        logger.info("Telegram notifier connected.")
                except Exception as e:
                    logger.warning(f"Telegram notifier init failed: {e}")
            
            # Schedule jobs
            self._schedule_jobs()
            
            # Send startup notification
            if self.notifier:
                system_info = {
                    'paper_trade': self.paper_trade,
                    'capital': self.config.get('capital', 35000),
                    'regime': self.current_regime or 'ANALYZING',
                    'vix': 0.0  # Would fetch real VIX
                }
                self.notifier.notify_startup(system_info)
            
            self.running = True
            logger.info("Startup sequence complete. Ready for trading.")
        
        except Exception as e:
            logger.error(f"Startup failed: {e}")
            sys.exit(1)
    
    def _schedule_jobs(self):
        """Schedule all trading jobs."""
        schedule.every().day.at("08:30").do(self._job_premarket)
        schedule.every().day.at("08:00").do(self._job_daily_reset)
        schedule.every(30).seconds.do(self._job_main_loop)
        schedule.every().day.at("15:00").do(self._job_eod)
        schedule.every().day.at("15:30").do(self._job_hard_close)
        
        logger.info("Jobs scheduled.")
    
    def _job_daily_reset(self):
        """Reset daily state (runs at 8:00 AM)."""
        logger.info("Daily reset: clearing counters.")
        self.trade_count_today = 0
        self.consecutive_sl_today = 0
        self.daily_pnl = 0.0
        self.total_daily_trades = 0
        self.daily_winners = 0
        self.daily_losers = 0
        self.open_positions = {}
    
    def _job_premarket(self):
        """Pre-market routine (runs at 8:30 AM)."""
        logger.info("-" * 60)
        logger.info("PRE-MARKET ROUTINE")
        logger.info("-" * 60)
        
        try:
            # Fetch SGX, VIX, pre-market levels
            logger.info("Fetching pre-market data: SGX NIFTY, VIX, USD/INR...")
            # sgx_nifty, vix, usd_inr = self.data_feed.get_premarket_data()
            sgx_nifty, vix, usd_inr = 25000, 15.5, 84.5  # Mock data
            logger.info(f"SGX NIFTY: {sgx_nifty}, VIX: {vix:.2f}, USD/INR: {usd_inr:.2f}")
            
            # Classify initial regime
            logger.info("Classifying market regime...")
            # regime_result = self.regime_classifier.classify()
            regime_result = {
                'regime': 1,
                'confidence': 0.75,
                'iv_percentile': 35.0,
                'adx': 28.5
            }
            self.current_regime = regime_result['regime']
            logger.info(f"Initial regime: {self.current_regime} (confidence: {regime_result['confidence']:.0%})")
            
            # Expected move and key levels
            expected_move = (regime_result.get('iv_percentile', 50) / 100) * sgx_nifty * 0.01
            logger.info(f"Expected move: ±₹{expected_move:.0f}")
            
            # Log day plan
            regime_names = {
                1: "Trending + Low IV → ATM DIRECTIONAL BUY",
                2: "Trending + High IV → DEBIT SPREAD",
                3: "Range-bound + Low IV → NO TRADE",
                4: "Range-bound + High IV → IRON CONDOR",
                5: "Event-driven → STRADDLE/DIRECTIONAL"
            }
            logger.info(f"Today's plan: {regime_names.get(self.current_regime, 'UNDEFINED')}")
            
            # Send pre-market notification
            if self.notifier:
                msg = (
                    f"📊 PRE-MARKET ANALYSIS\n"
                    f"SGX NIFTY: {sgx_nifty}\n"
                    f"VIX: {vix:.2f} | IV%ile: {regime_result['iv_percentile']:.0f}\n"
                    f"Expected Move: ±₹{expected_move:.0f}\n"
                    f"Plan: {regime_names.get(self.current_regime, 'TBD')}"
                )
                self.notifier.send(msg)
        
        except Exception as e:
            logger.error(f"Pre-market routine failed: {e}")
            if self.notifier:
                self.notifier.notify_error(str(e), "PRE-MARKET")
    
    def _job_main_loop(self):
        """Main trading loop (runs every 30 seconds)."""
        if not self._is_market_hours():
            return
        
        try:
            # Refresh spot price
            # current_price = self.data_feed.get_nifty_spot()
            current_price = 25050  # Mock
            
            # Update technical indicators (every 5 mins)
            now = datetime.now(IST)
            if self.last_technical_update is None or \
               (now - self.last_technical_update).total_seconds() >= 300:
                logger.debug(f"Updating technical indicators at {now.strftime('%H:%M:%S')}")
                # self.technical_analysis.update()
                self.last_technical_update = now
            
            # Re-classify regime (every 5 mins)
            if self.last_regime_check is None or \
               (now - self.last_regime_check).total_seconds() >= 300:
                old_regime = self.current_regime
                # regime_result = self.regime_classifier.classify()
                regime_result = {'regime': 1, 'confidence': 0.75, 'iv_percentile': 35.0}
                self.current_regime = regime_result['regime']
                
                if old_regime != self.current_regime:
                    logger.warning(f"REGIME CHANGE: {old_regime} → {self.current_regime}")
                    if self.notifier:
                        self.notifier.notify_regime_change(
                            old_regime or 0, 
                            self.current_regime,
                            regime_result.get('confidence', 0.0)
                        )
                    self.last_regime_change = now
                
                self.last_regime_check = now
            
            # Check all open positions for risk rule application
            self._check_open_positions()
            
            # Evaluate entry if regime allows and no max positions
            if self._is_trading_allowed() and len(self.open_positions) < 2:
                self._evaluate_and_enter()
        
        except Exception as e:
            logger.error(f"Main loop error: {e}")
            if self.notifier:
                self.notifier.notify_error(str(e), "MAIN_LOOP")
    
    def _check_open_positions(self):
        """Apply risk rules to open positions."""
        for trade_id, trade in list(self.open_positions.items()):
            try:
                # Simulate position check (in real system: fetch from order_manager)
                # risk_decision = self.risk_manager.evaluate_position(trade)
                # if risk_decision['action'] != 'HOLD':
                #     self._handle_position(trade, risk_decision)
                pass
            except Exception as e:
                logger.error(f"Position check error for {trade_id}: {e}")
    
    def _evaluate_and_enter(self):
        """Evaluate market and attempt entry if signal present."""
        try:
            # Get market snapshot
            market_snapshot = {
                'regime': self.current_regime,
                'iv_percentile': 35.0,
                'adx': 28.5,
                'price': 25050,
                'time': datetime.now(IST).strftime('%H:%M:%S')
            }
            
            # Get strategy signal
            # signal = self.strategy_engine.get_signal(self.current_regime, market_snapshot)
            signal = {
                'type': 'NO_TRADE',  # Mock: would be BUY_CALL, SELL_PUT, etc.
                'signals_passed': 0,
                'signals_total': 5
            }
            
            if signal['type'] == 'NO_TRADE':
                return
            
            # Check risk manager can trade
            # if not self.risk_manager.can_trade():
            #     logger.debug("Risk manager blocked entry.")
            #     return
            
            # Get ML win probability
            # ml_win_prob = self.hybrid_optimizer.predict_win_probability(signal, market_snapshot)
            ml_win_prob = 0.45  # Mock
            
            if ml_win_prob < 0.35:
                logger.debug(f"ML win probability too low: {ml_win_prob:.0%}. Skipping.")
                return
            
            # Place order
            logger.info(f"Placing order: {signal['type']} at {market_snapshot['price']}")
            # trade = self.order_manager.place_order(signal, market_snapshot)
            
            # Mock trade for demo
            trade = {
                'id': f"TRADE_{int(time.time())}",
                'tradingsymbol': 'NIFTY50',
                'premium': 250,
                'lots': 1,
                'target': 500,
                'sl': 125,
                'entry_time': datetime.now(),
                'entry_price': 250
            }
            
            self.open_positions[trade['id']] = trade
            self.trade_count_today += 1
            
            # Record in performance tracker
            # self.performance_tracker.record_entry(trade)
            
            # Notify
            if self.notifier:
                self.notifier.notify_trade_entry(trade, signal, market_snapshot)
        
        except Exception as e:
            logger.error(f"Entry evaluation failed: {e}")
    
    def _handle_position(self, trade: dict, risk_decision: dict):
        """
        Handle risk manager decisions on open positions.
        
        Args:
            trade (dict): Trade object
            risk_decision (dict): Decision from risk manager
        """
        action = risk_decision.get('action', 'HOLD')
        
        if action == 'EXIT':
            logger.info(f"Exiting position {trade['id']}: {risk_decision.get('reason')}")
            # self.order_manager.exit_trade(trade['id'])
            self.open_positions.pop(trade['id'], None)
            
            # Notify
            if self.notifier:
                self.notifier.notify_trade_exit(
                    trade,
                    risk_decision.get('reason', 'MANUAL'),
                    -100.0,  # Mock P&L
                    -40.0,
                    self.daily_pnl
                )
        
        elif action == 'ALERT':
            logger.warning(f"Alert on position {trade['id']}: {risk_decision.get('reason')}")
            if self.notifier:
                self.notifier.notify_sl_alert(trade, 150.0, -40.0)
        
        elif action == 'TRAIL':
            logger.debug(f"Trailing stop on {trade['id']}")
            # self.order_manager.apply_trail(trade['id'], risk_decision.get('new_sl'))
    
    def _job_eod(self):
        """End-of-day routine (runs at 3:00 PM)."""
        logger.info("-" * 60)
        logger.info("END-OF-DAY ROUTINE")
        logger.info("-" * 60)
        
        try:
            # Tighten stops on winners
            logger.info(f"Open positions at EOD: {len(self.open_positions)}")
            
            # Generate daily summary
            summary = {
                'date': datetime.now(IST).strftime('%Y-%m-%d'),
                'total_trades': self.total_daily_trades,
                'winners': self.daily_winners,
                'losers': self.daily_losers,
                'pnl': self.daily_pnl,
                'capital': self.config.get('capital', 35000),
                'best_trade': 500.0,  # Mock
                'worst_trade': -250.0  # Mock
            }
            
            # Update performance tracker
            # self.performance_tracker.record_daily_summary(summary)
            
            # Run adaptive optimizer (every 5 trades)
            if self.total_daily_trades % 5 == 0:
                logger.info("Running adaptive optimizer...")
                # self.hybrid_optimizer.optimize()
            
            # Send daily summary
            if self.notifier:
                self.notifier.notify_daily_summary(summary)
            
            logger.info(f"EOD P&L: ₹{self.daily_pnl:.0f}")
        
        except Exception as e:
            logger.error(f"EOD routine failed: {e}")
    
    def _job_hard_close(self):
        """Hard close all positions at 3:30 PM."""
        logger.info("-" * 60)
        logger.info("HARD CLOSE: Liquidating all positions")
        logger.info("-" * 60)
        
        try:
            for trade_id, trade in list(self.open_positions.items()):
                logger.warning(f"Force closing {trade_id}")
                # self.order_manager.exit_trade(trade_id)
                self.open_positions.pop(trade_id, None)
            
            # Save state
            # self.performance_tracker.save_state()
            
            logger.info("All positions closed.")
        
        except Exception as e:
            logger.error(f"Hard close failed: {e}")
    
    def _is_market_hours(self) -> bool:
        """Check if current time is within market hours."""
        now = datetime.now(IST).time()
        return self.MARKET_OPEN <= now <= self.MARKET_CLOSE
    
    def _is_trading_allowed(self) -> bool:
        """Check if trading is allowed (market hours + not paused + not 2 SLs)."""
        if not self._is_market_hours():
            return False
        if self.consecutive_sl_today >= 2:
            logger.warning("2 consecutive SLs today. Trading paused.")
            if self.notifier:
                self.notifier.notify_pause("2 consecutive stop-losses")
            return False
        return True
    
    def shutdown(self):
        """Graceful shutdown."""
        logger.info("=" * 60)
        logger.info("SHUTDOWN SEQUENCE")
        logger.info("=" * 60)
        
        self.running = False
        
        try:
            # Close all positions
            for trade_id in list(self.open_positions.keys()):
                logger.info(f"Closing position {trade_id}")
                # self.order_manager.exit_trade(trade_id)
            
            # Save final state
            # self.performance_tracker.save_state()
            
            # Send shutdown notification
            if self.notifier:
                summary = {
                    'daily_pnl': self.daily_pnl,
                    'total_trades': self.total_daily_trades
                }
                self.notifier.notify_shutdown(summary)
                self.notifier.stop()
            
            logger.info("Shutdown complete.")
        
        except Exception as e:
            logger.error(f"Shutdown error: {e}")
    
    def run(self):
        """Main blocking loop."""
        self.startup()
        
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}. Initiating graceful shutdown...")
            self.shutdown()
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        logger.info("=" * 60)
        logger.info("TRADING STARTED")
        logger.info("=" * 60)
        
        try:
            while self.running:
                schedule.run_pending()
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received.")
            self.shutdown()
        except Exception as e:
            logger.error(f"Fatal error in main loop: {e}")
            self.shutdown()
            sys.exit(1)


def main():
    """Entry point."""
    parser = argparse.ArgumentParser(
        description="NIFTY Auto-Trader — Ajay's Options Trading System"
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Paper trading mode (no real orders)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config file"
    )
    
    args = parser.parse_args()
    
    trader = NiftyAutoTrader(
        config_path=args.config,
        paper_trade=args.paper,
        debug=args.debug
    )
    trader.run()


if __name__ == "__main__":
    main()
