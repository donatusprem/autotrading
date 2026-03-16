"""
Telegram Notifier — Real-time alerts for trade events.
Uses requests (HTTP) to send messages via Telegram Bot API.
Non-blocking async sends using threading.
"""

import requests
import threading
import queue
import logging
from datetime import datetime
from typing import Optional, Dict, Any
import time

logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Telegram notification system for trade alerts."""
    
    TELEGRAM_API_URL = "https://api.telegram.org/bot{token}/sendMessage"
    TIMEOUT = 5
    MAX_RETRIES = 3
    
    def __init__(self, bot_token: str, chat_id: str, enabled: bool = True):
        """
        Initialize Telegram notifier.
        
        Args:
            bot_token (str): Telegram Bot API token
            chat_id (str): Target chat ID
            enabled (bool): Enable/disable notifications
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = enabled
        self.message_queue = queue.Queue()
        self.worker_thread = None
        self.running = False
        
        if self.enabled:
            self._start_worker()
    
    def _start_worker(self):
        """Start background worker thread for async message sending."""
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        logger.info("Telegram notifier worker started.")
    
    def _worker(self):
        """Background worker processing message queue."""
        while self.running:
            try:
                message = self.message_queue.get(timeout=1)
                if message is None:  # Shutdown signal
                    break
                self._send_with_retry(message)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Worker error: {e}")
    
    def _send_with_retry(self, message: str) -> bool:
        """
        Send message with retry logic.
        
        Args:
            message (str): Message text
        
        Returns:
            bool: True if sent successfully
        """
        for attempt in range(self.MAX_RETRIES):
            try:
                url = self.TELEGRAM_API_URL.format(token=self.bot_token)
                response = requests.post(
                    url,
                    json={"chat_id": self.chat_id, "text": message},
                    timeout=self.TIMEOUT
                )
                
                if response.status_code == 200:
                    logger.debug(f"Telegram message sent successfully.")
                    return True
                else:
                    logger.warning(f"Telegram API error: {response.status_code} - {response.text}")
            
            except requests.exceptions.Timeout:
                logger.warning(f"Telegram send timeout (attempt {attempt + 1}/{self.MAX_RETRIES})")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Telegram send failed (attempt {attempt + 1}/{self.MAX_RETRIES}): {e}")
            
            if attempt < self.MAX_RETRIES - 1:
                time.sleep(1)  # Brief delay before retry
        
        logger.error(f"Failed to send Telegram message after {self.MAX_RETRIES} retries.")
        return False
    
    def send(self, message: str):
        """
        Queue message for async sending.
        
        Args:
            message (str): Message text
        """
        if not self.enabled:
            return
        
        try:
            self.message_queue.put(message, block=False)
        except queue.Full:
            logger.error("Telegram message queue full. Skipping message.")
    
    def test_connection(self) -> bool:
        """
        Test Telegram connection.
        
        Returns:
            bool: True if connection successful
        """
        test_message = "🤖 Connection test from NIFTY Auto-Trader"
        return self._send_with_retry(test_message)
    
    def notify_trade_entry(self, trade: Dict[str, Any], signal: Dict[str, Any],
                          market_snapshot: Dict[str, Any]):
        """
        Notify on trade entry.
        
        Args:
            trade (dict): Trade execution details (premium, lots, target, sl)
            signal (dict): Signal details (type, signals_passed, signals_total)
            market_snapshot (dict): Market state (regime, iv_pct, adx, time)
        """
        signal_type = signal.get('type', 'UNKNOWN')
        tradingsymbol = trade.get('tradingsymbol', 'N/A')
        premium = trade.get('premium', 0)
        lots = trade.get('lots', 1)
        total_spend = premium * lots
        target = trade.get('target', 0)
        sl = trade.get('sl', 0)
        regime = market_snapshot.get('regime', 'N/A')
        iv_pct = market_snapshot.get('iv_percentile', 0)
        adx = market_snapshot.get('adx', 0)
        signals_passed = signal.get('signals_passed', 0)
        signals_total = signal.get('signals_total', 0)
        timestamp = market_snapshot.get('time', datetime.now().strftime('%H:%M:%S'))
        
        message = (
            f"🟢 ENTRY | {signal_type}\n"
            f"📍 {tradingsymbol}\n"
            f"💰 Premium: ₹{premium:.0f}/unit | Lots: {lots} | Spend: ₹{total_spend:.0f}\n"
            f"🎯 Target: ₹{target:.0f} | 🛑 SL: ₹{sl:.0f}\n"
            f"📊 Regime {regime} | IV%ile: {iv_pct:.0f} | ADX: {adx:.1f}\n"
            f"🔢 Confidence: {signals_passed}/{signals_total}\n"
            f"🕐 {timestamp}"
        )
        self.send(message)
    
    def notify_trade_exit(self, trade: Dict[str, Any], exit_reason: str,
                         pnl_rupees: float, pnl_pct: float, daily_pnl: float):
        """
        Notify on trade exit.
        
        Args:
            trade (dict): Trade details
            exit_reason (str): Reason for exit (TARGET, SL, TIME, MANUAL)
            pnl_rupees (float): P&L in rupees
            pnl_pct (float): P&L percentage
            daily_pnl (float): Daily P&L total
        """
        tradingsymbol = trade.get('tradingsymbol', 'N/A')
        entry_time = trade.get('entry_time', datetime.now())
        exit_time = datetime.now()
        
        if isinstance(entry_time, str):
            try:
                entry_time = datetime.fromisoformat(entry_time)
            except:
                entry_time = datetime.now()
        
        duration_min = int((exit_time - entry_time).total_seconds() / 60)
        
        # Emoji based on outcome
        emoji = "🟢" if pnl_rupees >= 0 else "🔴"
        
        message = (
            f"{emoji} EXIT | {exit_reason}\n"
            f"📍 {tradingsymbol}\n"
            f"💵 P&L: ₹{pnl_rupees:.0f} ({pnl_pct:+.1f}%)\n"
            f"⏱ Duration: {duration_min}min\n"
            f"📈 Running total today: ₹{daily_pnl:.0f}"
        )
        self.send(message)
    
    def notify_regime_change(self, old_regime: int, new_regime: int, confidence: float):
        """
        Notify on market regime change.
        
        Args:
            old_regime (int): Previous regime number
            new_regime (int): New regime number
            confidence (float): Model confidence (0-1)
        """
        regime_names = {
            1: "Trending + Low IV (ATM BUY)",
            2: "Trending + High IV (DEBIT SPREAD)",
            3: "Range-bound + Low IV (NO TRADE)",
            4: "Range-bound + High IV (IRON CONDOR)",
            5: "Event-driven Volatility (STRADDLE)"
        }
        
        old_name = regime_names.get(old_regime, f"Regime {old_regime}")
        new_name = regime_names.get(new_regime, f"Regime {new_regime}")
        
        message = (
            f"🔄 REGIME CHANGE\n"
            f"{old_name}\n"
            f"↓\n"
            f"{new_name}\n"
            f"Confidence: {confidence:.0%}"
        )
        self.send(message)
    
    def notify_sl_alert(self, trade: Dict[str, Any], current_premium: float,
                       pnl_pct: float):
        """
        Notify when position hits -40% alert threshold.
        
        Args:
            trade (dict): Trade details
            current_premium (float): Current premium
            pnl_pct (float): Current loss percentage
        """
        tradingsymbol = trade.get('tradingsymbol', 'N/A')
        entry_premium = trade.get('premium', 0)
        loss_rupees = (entry_premium - current_premium)
        
        message = (
            f"⚠️ SL ALERT (-40%)\n"
            f"📍 {tradingsymbol}\n"
            f"📉 Current: ₹{current_premium:.0f} | Entry: ₹{entry_premium:.0f}\n"
            f"Loss: ₹{loss_rupees:.0f} ({pnl_pct:.1f}%) — WATCHING"
        )
        self.send(message)
    
    def notify_daily_summary(self, summary: Dict[str, Any]):
        """
        Notify daily trading summary.
        
        Args:
            summary (dict): Daily metrics
        """
        date = summary.get('date', datetime.now().strftime('%Y-%m-%d'))
        total_trades = summary.get('total_trades', 0)
        winners = summary.get('winners', 0)
        losers = summary.get('losers', 0)
        pnl = summary.get('pnl', 0)
        capital = summary.get('capital', 0)
        win_rate = (winners / total_trades * 100) if total_trades > 0 else 0
        best_trade = summary.get('best_trade', 0)
        worst_trade = summary.get('worst_trade', 0)
        
        emoji = "🟢" if pnl >= 0 else "🔴"
        
        message = (
            f"📋 DAILY SUMMARY — {date}\n"
            f"Trades: {total_trades} | W:{winners} L:{losers}\n"
            f"{emoji} P&L: ₹{pnl:.0f} | Capital: ₹{capital:.0f}\n"
            f"Win Rate: {win_rate:.0f}%\n"
            f"Best: ₹{best_trade:.0f} | Worst: ₹{worst_trade:.0f}"
        )
        self.send(message)
    
    def notify_error(self, error_msg: str, context: str):
        """
        Notify on error.
        
        Args:
            error_msg (str): Error message
            context (str): Context/location of error
        """
        message = (
            f"🚨 ERROR\n"
            f"{context}\n"
            f"{error_msg}"
        )
        self.send(message)
    
    def notify_pause(self, reason: str):
        """
        Notify when trading is paused.
        
        Args:
            reason (str): Reason for pause
        """
        message = (
            f"⏸ TRADING PAUSED\n"
            f"Reason: {reason}"
        )
        self.send(message)
    
    def notify_startup(self, system_info: Dict[str, Any]):
        """
        Notify system startup.
        
        Args:
            system_info (dict): System initialization info
        """
        mode = "PAPER TRADE" if system_info.get('paper_trade') else "LIVE TRADE"
        capital = system_info.get('capital', 0)
        
        message = (
            f"🚀 NIFTY AUTO-TRADER STARTED\n"
            f"Mode: {mode}\n"
            f"Capital: ₹{capital:.0f}\n"
            f"Regime: {system_info.get('regime', 'N/A')}\n"
            f"VIX: {system_info.get('vix', 0):.1f}\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}"
        )
        self.send(message)
    
    def notify_shutdown(self, summary: Dict[str, Any]):
        """
        Notify system shutdown.
        
        Args:
            summary (dict): Final summary stats
        """
        message = (
            f"⏹ NIFTY AUTO-TRADER STOPPED\n"
            f"Daily P&L: ₹{summary.get('daily_pnl', 0):.0f}\n"
            f"Trades: {summary.get('total_trades', 0)}\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}"
        )
        self.send(message)
    
    def stop(self):
        """Stop worker thread gracefully."""
        if self.running:
            self.running = False
            self.message_queue.put(None)  # Shutdown signal
            if self.worker_thread:
                self.worker_thread.join(timeout=5)
            logger.info("Telegram notifier stopped.")
