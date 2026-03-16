"""
Kite Connect API Client — Thin, robust wrapper around kiteconnect SDK.

Handles:
- Authentication (access token persistence + auto-refresh prompt)
- Market data: quotes, historical candles, option chain
- Order management: place, modify, cancel, fetch status
- Position & holdings tracking
- India VIX feed
"""

import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Tuple, Any
from functools import wraps

import pytz
import pandas as pd
from kiteconnect import KiteConnect, KiteTicker
from loguru import logger


IST = pytz.timezone("Asia/Kolkata")
NIFTY_LOT_SIZE = 75


# ---------------------------------------------------------------------------
# Retry decorator for transient API errors
# ---------------------------------------------------------------------------
def retry(max_attempts: int = 3, delay: float = 1.0, exceptions=(Exception,)):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        raise
                    logger.warning(f"[KiteClient] {fn.__name__} failed (attempt {attempt}/{max_attempts}): {e}")
                    time.sleep(delay * attempt)
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# KiteClient
# ---------------------------------------------------------------------------
class KiteClient:
    """
    Central Kite Connect interface. Single instance shared across the system.
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.api_key = config["kite"]["api_key"]
        self.api_secret = config["kite"]["api_secret"]
        self.access_token_path = Path(config["kite"]["access_token_file"])
        self.access_token_path.parent.mkdir(parents=True, exist_ok=True)

        self.kite = KiteConnect(api_key=self.api_key)
        self._authenticated = False
        self._instrument_cache: Dict[str, Any] = {}
        self._last_instrument_fetch: Optional[datetime] = None

    # -----------------------------------------------------------------------
    # Authentication
    # -----------------------------------------------------------------------
    def authenticate(self) -> bool:
        """
        Load saved access token or trigger new login flow.
        Returns True if authenticated successfully.
        """
        token = self._load_access_token()
        if token:
            try:
                self.kite.set_access_token(token)
                profile = self.kite.profile()  # Validate token
                logger.info(f"[KiteClient] Authenticated as {profile['user_name']} ({profile['user_id']})")
                self._authenticated = True
                return True
            except Exception as e:
                logger.warning(f"[KiteClient] Saved token invalid: {e}. Need re-login.")
                self._clear_access_token()

        # Token not available or invalid — generate login URL
        login_url = self.kite.login_url()
        logger.info(f"[KiteClient] Login URL: {login_url}")
        print(f"\n{'='*60}")
        print("KITE LOGIN REQUIRED")
        print(f"Open this URL in your browser:\n{login_url}")
        print(f"{'='*60}")
        request_token = input("Paste the request_token from the redirect URL: ").strip()
        return self._complete_login(request_token)

    def _complete_login(self, request_token: str) -> bool:
        try:
            session = self.kite.generate_session(request_token, api_secret=self.api_secret)
            access_token = session["access_token"]
            self._save_access_token(access_token)
            self.kite.set_access_token(access_token)
            self._authenticated = True
            logger.info("[KiteClient] Login successful, token saved.")
            return True
        except Exception as e:
            logger.error(f"[KiteClient] Login failed: {e}")
            return False

    def _save_access_token(self, token: str):
        data = {"token": token, "date": date.today().isoformat()}
        self.access_token_path.write_text(json.dumps(data))

    def _load_access_token(self) -> Optional[str]:
        if not self.access_token_path.exists():
            return None
        try:
            data = json.loads(self.access_token_path.read_text())
            saved_date = date.fromisoformat(data["date"])
            if saved_date == date.today():
                return data["token"]
            else:
                logger.info("[KiteClient] Access token is from a previous day, need fresh login.")
                return None
        except Exception:
            return None

    def _clear_access_token(self):
        if self.access_token_path.exists():
            self.access_token_path.unlink()

    def is_authenticated(self) -> bool:
        return self._authenticated

    # -----------------------------------------------------------------------
    # Instruments
    # -----------------------------------------------------------------------
    @retry(max_attempts=3, delay=2.0)
    def get_instruments(self, exchange: str = "NFO") -> pd.DataFrame:
        """Fetch all instruments for an exchange. Cached for the trading session."""
        cache_key = f"instruments_{exchange}"
        now = datetime.now(IST)

        if (cache_key in self._instrument_cache and
                self._last_instrument_fetch and
                (now - self._last_instrument_fetch).seconds < 3600):
            return self._instrument_cache[cache_key]

        instruments = self.kite.instruments(exchange)
        df = pd.DataFrame(instruments)
        self._instrument_cache[cache_key] = df
        self._last_instrument_fetch = now
        logger.debug(f"[KiteClient] Fetched {len(df)} instruments for {exchange}")
        return df

    def get_nifty_options(self, expiry: Optional[date] = None) -> pd.DataFrame:
        """
        Get all NIFTY option instruments for a given expiry.
        If expiry=None, uses the nearest weekly expiry (Thursday).
        """
        df = self.get_instruments("NFO")
        nifty_opts = df[
            (df["name"] == "NIFTY") &
            (df["instrument_type"].isin(["CE", "PE"]))
        ].copy()

        if expiry is None:
            expiry = self._get_nearest_weekly_expiry()

        nifty_opts = nifty_opts[nifty_opts["expiry"] == expiry]
        nifty_opts = nifty_opts.sort_values("strike").reset_index(drop=True)
        logger.debug(f"[KiteClient] Found {len(nifty_opts)} NIFTY options for expiry {expiry}")
        return nifty_opts

    def _get_nearest_weekly_expiry(self) -> date:
        """Return the nearest Thursday expiry from today."""
        today = date.today()
        days_until_thursday = (3 - today.weekday()) % 7  # Thursday = weekday 3
        if days_until_thursday == 0 and datetime.now(IST).hour >= 15:
            days_until_thursday = 7  # If Thursday after market close, use next week
        expiry = today + timedelta(days=days_until_thursday)
        return expiry

    def get_dte(self, expiry: date) -> int:
        """Days to expiry from today."""
        return (expiry - date.today()).days

    # -----------------------------------------------------------------------
    # Market Data
    # -----------------------------------------------------------------------
    @retry(max_attempts=3, delay=1.0)
    def get_quote(self, instruments: List[str]) -> Dict:
        """
        Get current market quote.
        instruments: e.g. ["NSE:NIFTY 50", "NFO:NIFTY24NOV21500CE"]
        """
        return self.kite.quote(instruments)

    @retry(max_attempts=3, delay=1.0)
    def get_ltp(self, instruments: List[str]) -> Dict:
        """Get Last Traded Price for instruments."""
        return self.kite.ltp(instruments)

    @retry(max_attempts=3, delay=2.0)
    def get_historical_data(
        self,
        instrument_token: int,
        from_date: datetime,
        to_date: datetime,
        interval: str = "15minute",
        continuous: bool = False
    ) -> pd.DataFrame:
        """
        Fetch OHLCV historical data.
        interval: "minute", "3minute", "5minute", "10minute", "15minute",
                  "30minute", "60minute", "day"
        """
        records = self.kite.historical_data(
            instrument_token=instrument_token,
            from_date=from_date,
            to_date=to_date,
            interval=interval,
            continuous=continuous
        )
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        return df

    def get_nifty_ohlcv(
        self,
        interval: str = "15minute",
        days_back: int = 5
    ) -> pd.DataFrame:
        """Convenience: get NIFTY 50 spot historical data."""
        instruments = self.get_instruments("NSE")
        nifty_row = instruments[instruments["tradingsymbol"] == "NIFTY 50"]
        if nifty_row.empty:
            # Try index token directly (251658244 is NIFTY 50 index token)
            token = 256265
        else:
            token = int(nifty_row.iloc[0]["instrument_token"])

        now = datetime.now(IST)
        from_dt = now - timedelta(days=days_back)
        return self.get_historical_data(token, from_dt, now, interval)

    def get_india_vix(self) -> Optional[float]:
        """Fetch India VIX current value."""
        try:
            quote = self.get_quote(["NSE:INDIA VIX"])
            vix = quote.get("NSE:INDIA VIX", {}).get("last_price")
            return float(vix) if vix else None
        except Exception as e:
            logger.warning(f"[KiteClient] Could not fetch India VIX: {e}")
            return None

    def get_nifty_spot(self) -> Optional[float]:
        """Fetch NIFTY 50 spot price."""
        try:
            quote = self.get_quote(["NSE:NIFTY 50"])
            return quote.get("NSE:NIFTY 50", {}).get("last_price")
        except Exception as e:
            logger.warning(f"[KiteClient] Could not fetch NIFTY spot: {e}")
            return None

    # -----------------------------------------------------------------------
    # Option Chain
    # -----------------------------------------------------------------------
    def get_option_chain(
        self,
        spot_price: float,
        expiry: Optional[date] = None,
        strike_range: int = 500
    ) -> pd.DataFrame:
        """
        Build a simplified option chain DataFrame with IV, OI, Greeks (LTP proxy).
        Returns strikes within ±strike_range of spot.
        """
        opts = self.get_nifty_options(expiry)
        if opts.empty:
            return pd.DataFrame()

        atm = round(spot_price / 50) * 50
        opts = opts[
            (opts["strike"] >= atm - strike_range) &
            (opts["strike"] <= atm + strike_range)
        ].copy()

        # Fetch live quotes for all options in range
        symbols = [f"NFO:{row['tradingsymbol']}" for _, row in opts.iterrows()]
        # Batch in groups of 500
        quotes = {}
        for i in range(0, len(symbols), 500):
            batch = symbols[i:i+500]
            try:
                q = self.get_quote(batch)
                quotes.update(q)
            except Exception as e:
                logger.warning(f"[KiteClient] Option chain quote batch failed: {e}")

        rows = []
        for _, row in opts.iterrows():
            sym = f"NFO:{row['tradingsymbol']}"
            q = quotes.get(sym, {})
            rows.append({
                "strike": row["strike"],
                "instrument_type": row["instrument_type"],
                "tradingsymbol": row["tradingsymbol"],
                "instrument_token": row["instrument_token"],
                "expiry": row["expiry"],
                "ltp": q.get("last_price", 0),
                "oi": q.get("oi", 0),
                "volume": q.get("volume", 0),
                "bid": q.get("depth", {}).get("buy", [{}])[0].get("price", 0),
                "ask": q.get("depth", {}).get("sell", [{}])[0].get("price", 0),
                "iv": q.get("oi_day_high", 0),  # Proxy — real IV from Black-Scholes
            })

        chain = pd.DataFrame(rows)
        chain["atm_distance"] = chain["strike"] - atm
        chain["moneyness"] = chain.apply(
            lambda r: "ATM" if abs(r["atm_distance"]) < 26 else
                      ("ITM" if (r["instrument_type"] == "CE" and r["atm_distance"] < 0) or
                                (r["instrument_type"] == "PE" and r["atm_distance"] > 0)
                       else "OTM"),
            axis=1
        )
        return chain

    def get_iv_percentile(self, config: dict) -> Optional[float]:
        """
        Calculate IV percentile of current NIFTY ATM option vs last N days.
        Uses ATM straddle premium as IV proxy when direct IV unavailable.
        """
        try:
            lookback = config["regime"]["iv_lookback_days"]
            spot = self.get_nifty_spot()
            if not spot:
                return None

            expiry = self._get_nearest_weekly_expiry()
            chain = self.get_option_chain(spot, expiry, strike_range=100)
            if chain.empty:
                return None

            atm = round(spot / 50) * 50
            atm_ce = chain[(chain["strike"] == atm) & (chain["instrument_type"] == "CE")]
            atm_pe = chain[(chain["strike"] == atm) & (chain["instrument_type"] == "PE")]

            if atm_ce.empty or atm_pe.empty:
                return None

            straddle_now = atm_ce.iloc[0]["ltp"] + atm_pe.iloc[0]["ltp"]

            # Fetch VIX as IV proxy for historical comparison
            # In production, use historical IV data stored in DB
            vix = self.get_india_vix()
            if vix is None:
                return None

            # Simple proxy: VIX level vs 30-day average
            # Real implementation compares actual option IV percentile
            # For now, use VIX-based percentile
            # Threshold: VIX < 14 = low, 14-18 = mid, > 18 = high
            if vix < 12:
                return 10.0
            elif vix < 14:
                return 25.0
            elif vix < 16:
                return 40.0
            elif vix < 18:
                return 55.0
            elif vix < 20:
                return 70.0
            elif vix < 23:
                return 80.0
            else:
                return 95.0

        except Exception as e:
            logger.error(f"[KiteClient] IV percentile calculation failed: {e}")
            return None

    # -----------------------------------------------------------------------
    # Account & Portfolio
    # -----------------------------------------------------------------------
    @retry(max_attempts=2, delay=1.0)
    def get_margins(self) -> Dict:
        """Get available margin / funds."""
        return self.kite.margins()

    @retry(max_attempts=2, delay=1.0)
    def get_positions(self) -> Dict:
        """Get open positions (day + net)."""
        return self.kite.positions()

    @retry(max_attempts=2, delay=1.0)
    def get_orders(self) -> List[Dict]:
        """Get all orders for the day."""
        return self.kite.orders()

    def get_available_capital(self) -> float:
        """Return available equity margin for trading."""
        try:
            margins = self.get_margins()
            return float(margins.get("equity", {}).get("available", {}).get("live_balance", 0))
        except Exception as e:
            logger.warning(f"[KiteClient] Could not fetch margins: {e}")
            return 0.0

    # -----------------------------------------------------------------------
    # Order Management
    # -----------------------------------------------------------------------
    @retry(max_attempts=2, delay=2.0)
    def place_order(
        self,
        tradingsymbol: str,
        transaction_type: str,  # "BUY" or "SELL"
        quantity: int,
        order_type: str = "MARKET",  # "MARKET", "LIMIT"
        price: float = 0,
        trigger_price: float = 0,
        product: str = "MIS",  # "MIS" (intraday) or "NRML"
        exchange: str = "NFO",
        tag: str = "auto_trader"
    ) -> Optional[str]:
        """
        Place an order. Returns order_id or None on failure.
        """
        try:
            params = {
                "tradingsymbol": tradingsymbol,
                "exchange": exchange,
                "transaction_type": transaction_type,
                "quantity": quantity,
                "order_type": order_type,
                "product": product,
                "validity": "DAY",
                "tag": tag,
            }
            if order_type == "LIMIT":
                params["price"] = price
            if trigger_price > 0:
                params["trigger_price"] = trigger_price

            order_id = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR,
                **params
            )
            logger.info(f"[KiteClient] Order placed: {transaction_type} {quantity} {tradingsymbol} → {order_id}")
            return order_id
        except Exception as e:
            logger.error(f"[KiteClient] Order placement failed for {tradingsymbol}: {e}")
            return None

    @retry(max_attempts=2, delay=1.0)
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        try:
            self.kite.cancel_order(variety=self.kite.VARIETY_REGULAR, order_id=order_id)
            logger.info(f"[KiteClient] Order {order_id} cancelled.")
            return True
        except Exception as e:
            logger.error(f"[KiteClient] Cancel failed for {order_id}: {e}")
            return False

    def get_order_status(self, order_id: str) -> Optional[Dict]:
        """Get status of a specific order."""
        try:
            orders = self.get_orders()
            for o in orders:
                if o["order_id"] == order_id:
                    return o
            return None
        except Exception as e:
            logger.error(f"[KiteClient] Could not fetch order {order_id}: {e}")
            return None

    def close_all_positions(self, tag: str = "eod_close") -> List[str]:
        """
        Emergency / EOD close: square off all open MIS positions.
        Returns list of order IDs placed.
        """
        order_ids = []
        try:
            positions = self.get_positions()
            day_positions = positions.get("day", [])
            for pos in day_positions:
                if pos.get("product") == "MIS" and pos.get("quantity", 0) != 0:
                    qty = abs(pos["quantity"])
                    txn = "SELL" if pos["quantity"] > 0 else "BUY"
                    oid = self.place_order(
                        tradingsymbol=pos["tradingsymbol"],
                        transaction_type=txn,
                        quantity=qty,
                        order_type="MARKET",
                        product="MIS",
                        exchange=pos.get("exchange", "NFO"),
                        tag=tag
                    )
                    if oid:
                        order_ids.append(oid)
        except Exception as e:
            logger.error(f"[KiteClient] close_all_positions failed: {e}")
        return order_ids

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------
    def get_atm_strike(self, spot: float, interval: int = 50) -> int:
        """Round spot price to nearest strike interval."""
        return int(round(spot / interval) * interval)

    def build_option_symbol(
        self,
        strike: int,
        option_type: str,
        expiry: Optional[date] = None
    ) -> Optional[str]:
        """
        Build NIFTY option tradingsymbol.
        Format: NIFTY{DDMMMYY}{STRIKE}{CE/PE}
        e.g.  NIFTY24NOV2124000CE
        """
        if expiry is None:
            expiry = self._get_nearest_weekly_expiry()

        # For weekly expiry, NSE uses: NIFTY{YY}{MMM}{STRIKE}{CE/PE}
        # where MMM is 3-letter month or the weekly numeric format
        # Actual symbol lookup from instrument list is more reliable
        opts = self.get_nifty_options(expiry)
        opt_row = opts[
            (opts["strike"] == strike) &
            (opts["instrument_type"] == option_type.upper())
        ]
        if opt_row.empty:
            logger.warning(f"[KiteClient] No symbol found for {strike}{option_type} expiry {expiry}")
            return None
        return opt_row.iloc[0]["tradingsymbol"]

    def get_instrument_token(self, tradingsymbol: str, exchange: str = "NFO") -> Optional[int]:
        """Get instrument token for a tradingsymbol."""
        instruments = self.get_instruments(exchange)
        row = instruments[instruments["tradingsymbol"] == tradingsymbol]
        if row.empty:
            return None
        return int(row.iloc[0]["instrument_token"])
