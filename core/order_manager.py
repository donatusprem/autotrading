"""
Order Manager — Complete order lifecycle management.

Handles:
- Order placement (entry + exit)
- Order tracking (pending → filled → complete)
- Partial exits (trail logic)
- Position reconciliation with Kite
- Order book / DOM analysis for entry timing

Author: Ajay (NIFTY 50 Options Trader)
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, TYPE_CHECKING
from enum import Enum
import uuid
import pytz
from loguru import logger

if TYPE_CHECKING:
    from nifty_trader.core.strategy import TradeSignal

# IST timezone
IST = pytz.timezone('Asia/Kolkata')

# Standard NIFTY lot size
NIFTY_LOT_SIZE = 50


class OrderStatus(Enum):
    """Order status states."""
    PENDING = "PENDING"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class TradeStatus(Enum):
    """Trade execution status."""
    OPEN = "OPEN"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


@dataclass
class Order:
    """Represents a single order."""
    order_id: str
    tradingsymbol: str  # e.g., "NIFTY50"
    transaction_type: str  # "BUY" or "SELL"
    quantity: int  # Number of lots
    order_type: str  # "MARKET" or "LIMIT"
    price: Optional[float] = None  # Limit price
    trigger_price: Optional[float] = None  # For SL orders
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: int = 0
    avg_price: Optional[float] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(IST))
    updated_at: datetime = field(default_factory=lambda: datetime.now(IST))
    tag: Optional[str] = None
    is_sl_order: bool = False
    parent_order_id: Optional[str] = None
    kite_order_id: Optional[str] = None
    rejection_reason: Optional[str] = None

    def is_filled(self) -> bool:
        """Check if order is fully filled."""
        return self.status == OrderStatus.FILLED and self.filled_qty == self.quantity

    def fill_pct(self) -> float:
        """Get fill percentage."""
        return (self.filled_qty / self.quantity * 100) if self.quantity > 0 else 0.0


@dataclass
class TradeExecution:
    """Represents a complete trade (entry + exit)."""
    trade_id: str
    entry_order: Order
    exit_order: Optional[Order] = None
    tradingsymbol: str = ""
    strike: int = 0
    option_type: str = ""  # "CE" or "PE"
    lots: int = 0
    lot_size: int = NIFTY_LOT_SIZE
    entry_premium: float = 0.0
    exit_premium: Optional[float] = None
    pnl_per_unit: float = 0.0
    pnl_rupees: float = 0.0
    entry_time: datetime = field(default_factory=lambda: datetime.now(IST))
    exit_time: Optional[datetime] = None
    duration_seconds: int = 0
    status: TradeStatus = TradeStatus.OPEN
    sl_price: Optional[float] = None
    target_price: Optional[float] = None
    stage: str = ""  # "growth", "survival", etc.
    regime: str = ""  # Market regime at entry
    signal_confidence: int = 0  # 1-5 signals
    reason_for_exit: Optional[str] = None
    exit_pct: float = 1.0  # Percentage of position exited (1.0 = 100%)

    @property
    def is_active(self) -> bool:
        """True if trade is still open."""
        return self.status in (TradeStatus.OPEN, TradeStatus.PARTIALLY_CLOSED)

    @property
    def duration_minutes(self) -> float:
        """Duration in minutes."""
        return self.duration_seconds / 60.0

    def close(self, exit_premium: float, exit_time: datetime, reason: str = ""):
        """Mark trade as closed and calculate P&L."""
        self.exit_premium = exit_premium
        self.exit_time = exit_time
        self.reason_for_exit = reason
        self.duration_seconds = int((exit_time - self.entry_time).total_seconds())

        # P&L calculation
        self.pnl_per_unit = (exit_premium - self.entry_premium) * self.exit_pct
        self.pnl_rupees = self.pnl_per_unit * self.lot_size * self.lots

        if self.exit_pct >= 1.0:
            self.status = TradeStatus.CLOSED
        else:
            self.status = TradeStatus.PARTIALLY_CLOSED

        logger.info(
            f"Trade {self.trade_id} closed: {self.option_type} {self.strike} | "
            f"P&L: ₹{self.pnl_rupees:.2f} ({self.pnl_per_unit:.2f} per unit) | "
            f"Duration: {self.duration_minutes:.1f} min"
        )

    def get_summary(self) -> Dict:
        """Get trade summary as dict."""
        return {
            'trade_id': self.trade_id,
            'tradingsymbol': self.tradingsymbol,
            'strike': self.strike,
            'option_type': self.option_type,
            'lots': self.lots,
            'entry_premium': self.entry_premium,
            'exit_premium': self.exit_premium,
            'pnl_rupees': self.pnl_rupees,
            'pnl_per_unit': self.pnl_per_unit,
            'entry_time': self.entry_time.isoformat(),
            'exit_time': self.exit_time.isoformat() if self.exit_time else None,
            'duration_seconds': self.duration_seconds,
            'status': self.status.value,
            'regime': self.regime,
            'signal_confidence': self.signal_confidence,
            'reason_for_exit': self.reason_for_exit
        }


class OrderManager:
    """
    Manages complete order lifecycle from entry through exit.

    Usage:
        om = OrderManager(kite_client, config, notifier)

        # Enter trade from signal
        trade = om.enter_trade(signal, dry_run=False)

        # Exit full position
        success = om.exit_trade(trade.trade_id, reason="Target hit")

        # Partial exit with trail
        success = om.exit_trade(trade.trade_id, reason="Trail", partial_pct=0.5)
    """

    def __init__(self, kite_client, config, notifier=None):
        """
        Initialize OrderManager.

        Args:
            kite_client: Zerodha Kite API client
            config: Order/trading configuration
            notifier: Optional notification handler
        """
        self.kite = kite_client
        self.config = config
        self.notifier = notifier

        # State
        self.active_trades: Dict[str, TradeExecution] = {}
        self.closed_trades: List[TradeExecution] = []
        self.order_cache: Dict[str, Order] = {}

        logger.info("OrderManager initialized")

    def enter_trade(
        self,
        signal: 'TradeSignal',
        dry_run: bool = False
    ) -> Optional[TradeExecution]:
        """
        Place entry order for a trade signal.

        Args:
            signal: TradeSignal with recommended entry
            dry_run: If True, simulate fill without actually placing order

        Returns:
            TradeExecution if successful, None if failed
        """
        try:
            logger.info(
                f"Entering trade: {signal.option_type} {signal.strike} | "
                f"Recommended premium: ₹{signal.recommended_premium:.2f} | "
                f"Confidence: {signal.signal_confidence}/5"
            )

            # Validate signal
            if not self._validate_signal(signal):
                logger.error(f"Invalid signal: {signal}")
                return None

            # Create entry order
            trade_id = str(uuid.uuid4())[:8]
            entry_order = Order(
                order_id=f"ENTRY_{trade_id}",
                tradingsymbol=signal.tradingsymbol,
                transaction_type="BUY",
                quantity=signal.lots,
                order_type="LIMIT",
                price=signal.recommended_premium * 1.01,  # 1% above recommended
                tag=f"ENTRY_{signal.option_type}_{signal.strike}"
            )

            # Place order
            if dry_run:
                # Simulate fill
                entry_order.status = OrderStatus.FILLED
                entry_order.filled_qty = entry_order.quantity
                entry_order.avg_price = signal.recommended_premium
                entry_order.kite_order_id = f"DRY_{trade_id}"
                logger.info(f"DRY RUN: Order {entry_order.order_id} simulated as filled")
            else:
                # Actually place order
                kite_order_id = self._place_kite_order(entry_order)
                if not kite_order_id:
                    logger.error(f"Failed to place order for signal {signal}")
                    return None

                entry_order.kite_order_id = kite_order_id

                # Wait for fill confirmation
                if not self._wait_for_fill(entry_order, timeout_seconds=30):
                    logger.error(f"Order {entry_order.order_id} not filled within timeout")
                    self._cancel_order(entry_order)
                    return None

            # Order filled — create TradeExecution
            trade = TradeExecution(
                trade_id=trade_id,
                entry_order=entry_order,
                tradingsymbol=signal.tradingsymbol,
                strike=signal.strike,
                option_type=signal.option_type,
                lots=signal.lots,
                entry_premium=entry_order.avg_price or signal.recommended_premium,
                entry_time=datetime.now(IST),
                sl_price=signal.stop_loss_premium,
                target_price=signal.target_premium,
                stage=signal.stage,
                regime=signal.regime,
                signal_confidence=signal.signal_confidence
            )

            # Store trade
            self.active_trades[trade_id] = trade
            self.order_cache[entry_order.order_id] = entry_order

            # Notify
            if self.notifier:
                self.notifier.notify_trade_entry(trade)

            logger.info(
                f"Trade {trade_id} entered successfully | "
                f"Entry premium: ₹{trade.entry_premium:.2f} | "
                f"SL: ₹{trade.sl_price:.2f} | Target: ₹{trade.target_price:.2f}"
            )

            return trade

        except Exception as e:
            logger.exception(f"Error entering trade: {e}")
            return None

    def exit_trade(
        self,
        trade_id: str,
        reason: str,
        partial_pct: float = 1.0,
        use_market: bool = True
    ) -> bool:
        """
        Exit a position (fully or partially).

        Args:
            trade_id: Trade ID to exit
            reason: Reason for exit
            partial_pct: Percentage to exit (0.5 = 50%)
            use_market: Use MARKET order (vs LIMIT)

        Returns:
            True if exit successful
        """
        try:
            if trade_id not in self.active_trades:
                logger.error(f"Trade {trade_id} not found in active trades")
                return False

            trade = self.active_trades[trade_id]

            logger.info(
                f"Exiting trade {trade_id}: {trade.option_type} {trade.strike} | "
                f"Percentage: {partial_pct*100:.0f}% | Reason: {reason}"
            )

            # Get current premium (this would query Kite in production)
            current_premium = self._get_current_premium(trade)
            if current_premium is None:
                logger.error(f"Could not get current premium for {trade.option_type} {trade.strike}")
                return False

            # Create exit order
            exit_qty = max(1, int(trade.lots * partial_pct))
            exit_order = Order(
                order_id=f"EXIT_{trade_id}",
                tradingsymbol=trade.tradingsymbol,
                transaction_type="SELL",
                quantity=exit_qty,
                order_type="MARKET" if use_market else "LIMIT",
                price=current_premium if not use_market else None,
                tag=f"EXIT_{reason}"
            )

            # Place order
            kite_order_id = self._place_kite_order(exit_order)
            if not kite_order_id:
                logger.error(f"Failed to place exit order for trade {trade_id}")
                return False

            exit_order.kite_order_id = kite_order_id

            # Wait for fill
            if not self._wait_for_fill(exit_order, timeout_seconds=20):
                logger.error(f"Exit order {exit_order.order_id} not filled within timeout")
                return False

            # Update trade
            trade.exit_order = exit_order
            trade.exit_pct = partial_pct
            trade.close(
                exit_premium=exit_order.avg_price or current_premium,
                exit_time=datetime.now(IST),
                reason=reason
            )

            # Move to closed trades if fully exited
            if partial_pct >= 1.0:
                del self.active_trades[trade_id]
                self.closed_trades.append(trade)
            else:
                # Update remaining lot size for partial exit
                trade.lots = trade.lots - exit_qty
                trade.entry_capital_spent = trade.entry_premium * NIFTY_LOT_SIZE * trade.lots

            # Store order
            self.order_cache[exit_order.order_id] = exit_order

            # Notify
            if self.notifier:
                self.notifier.notify_trade_exit(trade)

            return True

        except Exception as e:
            logger.exception(f"Error exiting trade {trade_id}: {e}")
            return False

    def apply_trail(self, trade_id: str, new_sl_premium: float) -> bool:
        """
        Update stop-loss (trail) for an open trade.

        Args:
            trade_id: Trade ID
            new_sl_premium: New stop-loss premium

        Returns:
            True if update successful
        """
        try:
            if trade_id not in self.active_trades:
                logger.error(f"Trade {trade_id} not found")
                return False

            trade = self.active_trades[trade_id]

            # Only trail upward (tighten SL)
            if trade.sl_price and new_sl_premium >= trade.sl_price:
                logger.debug(
                    f"Trail for {trade_id}: SL moved from ₹{trade.sl_price:.2f} "
                    f"to ₹{new_sl_premium:.2f}"
                )
                trade.sl_price = new_sl_premium
                return True
            else:
                logger.warning(f"Cannot trail SL downward for trade {trade_id}")
                return False

        except Exception as e:
            logger.exception(f"Error trailing SL for trade {trade_id}: {e}")
            return False

    def check_and_update_orders(self) -> List[str]:
        """
        Poll Kite for order status updates.

        Returns:
            List of trade_ids that changed status
        """
        try:
            changed_trades = []

            # Get all orders from Kite
            kite_orders = self.kite.orders()

            for order_id, order in self.order_cache.items():
                if not order.kite_order_id:
                    continue

                # Find matching Kite order
                kite_order = next(
                    (o for o in kite_orders if o['order_id'] == order.kite_order_id),
                    None
                )

                if not kite_order:
                    continue

                # Update from Kite
                old_status = order.status
                order.status = OrderStatus(kite_order['status'].upper())
                order.filled_qty = kite_order['filled_quantity']
                order.avg_price = kite_order['average_price']
                order.updated_at = datetime.now(IST)

                if old_status != order.status:
                    logger.debug(
                        f"Order {order_id} status changed: {old_status.value} → {order.status.value}"
                    )

                    # Find corresponding trade
                    for trade_id, trade in self.active_trades.items():
                        if order_id == f"ENTRY_{trade_id}" or order_id == f"EXIT_{trade_id}":
                            if trade_id not in changed_trades:
                                changed_trades.append(trade_id)

            return changed_trades

        except Exception as e:
            logger.exception(f"Error checking orders: {e}")
            return []

    def get_active_trades(self) -> List[TradeExecution]:
        """Get list of all active trades."""
        return list(self.active_trades.values())

    def get_closed_trades(self) -> List[TradeExecution]:
        """Get list of closed trades."""
        return self.closed_trades

    def get_total_deployed_capital(self) -> float:
        """
        Get total capital deployed in active positions.

        Returns:
            Total premium spent
        """
        return sum(
            t.entry_premium * NIFTY_LOT_SIZE * t.lots
            for t in self.active_trades.values()
        )

    def reconcile_with_kite(self) -> Dict:
        """
        Compare internal state with Kite positions.

        Returns:
            {
                'orphaned_positions': [...],
                'missing_positions': [...],
                'reconciled': bool
            }
        """
        try:
            logger.info("Reconciling with Kite...")

            kite_positions = self.kite.positions()
            if not kite_positions:
                kite_positions = {'net': []}

            kite_position_keys = set()
            for pos in kite_positions.get('net', []):
                key = f"{pos['tradingsymbol']}_{pos['instrument_token']}"
                kite_position_keys.add(key)

            # Check for orphaned positions (in Kite but not in our tracking)
            orphaned = []
            for pos in kite_positions.get('net', []):
                if pos['quantity'] == 0:
                    continue
                position_key = f"{pos['tradingsymbol']}_{pos['instrument_token']}"
                # Check if we have a corresponding active trade
                found = False
                for trade in self.active_trades.values():
                    if trade.tradingsymbol == pos['tradingsymbol']:
                        found = True
                        break
                if not found:
                    orphaned.append({
                        'symbol': pos['tradingsymbol'],
                        'qty': pos['quantity'],
                        'price': pos['average_price']
                    })

            # Check for missing positions (in our tracking but not in Kite)
            missing = []
            for trade in self.active_trades.values():
                found = False
                for pos in kite_positions.get('net', []):
                    if pos['tradingsymbol'] == trade.tradingsymbol and pos['quantity'] > 0:
                        found = True
                        break
                if not found:
                    missing.append({
                        'trade_id': trade.trade_id,
                        'symbol': trade.tradingsymbol,
                        'lots': trade.lots
                    })

            reconciled = len(orphaned) == 0 and len(missing) == 0

            result = {
                'orphaned_positions': orphaned,
                'missing_positions': missing,
                'reconciled': reconciled
            }

            if not reconciled:
                logger.warning(f"Reconciliation issues: {result}")
            else:
                logger.info("Reconciliation complete — all positions matched")

            return result

        except Exception as e:
            logger.exception(f"Error reconciling with Kite: {e}")
            return {
                'orphaned_positions': [],
                'missing_positions': [],
                'reconciled': False
            }

    def emergency_exit_all(self, reason: str = "EOD") -> List[str]:
        """
        Force close all open positions immediately.

        Args:
            reason: Reason for emergency exit

        Returns:
            List of trade IDs that were exited
        """
        try:
            logger.critical(f"EMERGENCY EXIT ALL: {reason}")

            exited_trades = []

            for trade_id in list(self.active_trades.keys()):
                success = self.exit_trade(
                    trade_id,
                    reason=reason,
                    partial_pct=1.0,
                    use_market=True
                )
                if success:
                    exited_trades.append(trade_id)

            logger.info(f"Emergency exit completed: {len(exited_trades)} trades closed")
            return exited_trades

        except Exception as e:
            logger.exception(f"Error in emergency exit: {e}")
            return []

    # ========== Private helper methods ==========

    def _validate_signal(self, signal: 'TradeSignal') -> bool:
        """Validate signal before entry."""
        try:
            assert signal.tradingsymbol, "Missing tradingsymbol"
            assert signal.option_type in ("CE", "PE"), "Invalid option_type"
            assert signal.strike > 0, "Invalid strike"
            assert signal.lots > 0, "Invalid lots"
            assert signal.recommended_premium > 0, "Invalid premium"
            assert signal.stop_loss_premium > 0, "Invalid SL"
            assert signal.target_premium > 0, "Invalid target"
            assert signal.signal_confidence > 0, "Invalid confidence"
            return True
        except AssertionError as e:
            logger.error(f"Signal validation failed: {e}")
            return False

    def _place_kite_order(self, order: Order) -> Optional[str]:
        """
        Place order on Kite API.

        Returns:
            Kite order_id if successful, None if failed
        """
        try:
            logger.debug(f"Placing Kite order: {order.transaction_type} {order.quantity} @ {order.price}")

            kite_order_id = self.kite.place_order(
                variety="regular",
                exchange="NFO",
                tradingsymbol=order.tradingsymbol,
                transaction_type=order.transaction_type,
                quantity=order.quantity * NIFTY_LOT_SIZE,  # Convert lots to quantity
                order_type=order.order_type,
                price=order.price,
                trigger_price=order.trigger_price,
                tag=order.tag
            )

            logger.info(f"Kite order placed: {kite_order_id}")
            return kite_order_id

        except Exception as e:
            logger.exception(f"Error placing Kite order: {e}")
            return None

    def _wait_for_fill(self, order: Order, timeout_seconds: int = 30) -> bool:
        """
        Wait for order to be filled.

        Args:
            order: Order to wait for
            timeout_seconds: Max wait time

        Returns:
            True if filled, False if timeout
        """
        try:
            start_time = datetime.now(IST)
            while True:
                elapsed = (datetime.now(IST) - start_time).total_seconds()
                if elapsed > timeout_seconds:
                    logger.warning(f"Order {order.order_id} fill timeout after {elapsed:.1f}s")
                    return False

                # In production, fetch actual order status from Kite
                if order.kite_order_id:
                    try:
                        kite_orders = self.kite.orders()
                        kite_order = next(
                            (o for o in kite_orders if o['order_id'] == order.kite_order_id),
                            None
                        )
                        if kite_order:
                            if kite_order['status'] == 'COMPLETE':
                                order.status = OrderStatus.FILLED
                                order.filled_qty = kite_order['filled_quantity']
                                order.avg_price = kite_order['average_price']
                                logger.info(f"Order {order.order_id} filled at ₹{order.avg_price:.2f}")
                                return True
                            elif kite_order['status'] in ('REJECTED', 'CANCELLED', 'EXPIRED'):
                                order.status = OrderStatus(kite_order['status'].upper())
                                order.rejection_reason = kite_order.get('status_message', 'Unknown')
                                return False
                    except Exception as e:
                        logger.debug(f"Error checking order status: {e}")

                # Wait before polling again
                import time
                time.sleep(0.5)

        except Exception as e:
            logger.exception(f"Error waiting for fill: {e}")
            return False

    def _cancel_order(self, order: Order) -> bool:
        """Cancel an order on Kite."""
        try:
            if not order.kite_order_id:
                return False

            self.kite.cancel_order(
                variety="regular",
                order_id=order.kite_order_id
            )
            order.status = OrderStatus.CANCELLED
            logger.info(f"Order {order.order_id} cancelled")
            return True

        except Exception as e:
            logger.exception(f"Error cancelling order: {e}")
            return False

    def _get_current_premium(self, trade: TradeExecution) -> Optional[float]:
        """
        Get current premium for an option.

        In production, this queries the Kite API for live quotes.
        """
        try:
            instrument = f"NFO:{trade.tradingsymbol}{trade.entry_time.strftime('%d%b%y')}{trade.option_type}{trade.strike}"
            quotes = self.kite.quote(instrument=instrument)
            if quotes and instrument in quotes:
                return quotes[instrument]['last_price']
            return None
        except Exception as e:
            logger.debug(f"Error getting current premium: {e}")
            return None
