"""
Black-Scholes Options Pricer for NIFTY 50 Backtesting.

Used to estimate realistic option premiums from:
- NIFTY spot price (historical)
- India VIX as IV proxy
- Strike, expiry, risk-free rate

Also provides Greeks (Delta, Gamma, Theta, Vega).

Reference:
- Black-Scholes formula for European options
- VIX as proxy for 30-day annualized IV
- Adjustments for Indian option market microstructure
"""

import math
import numpy as np
from scipy.stats import norm
from typing import List, Dict, Optional


class BSPricer:
    """Black-Scholes option pricer for NIFTY 50 options."""

    def __init__(self, risk_free_rate: float = 0.065):
        """
        Initialize the Black-Scholes pricer.

        Args:
            risk_free_rate: Annual risk-free rate (India 10-year G-sec ≈ 6.5%)
        """
        self.r = risk_free_rate

    def price(
        self,
        spot: float,
        strike: float,
        tte_years: float,
        iv: float,
        option_type: str = "CE",
    ) -> float:
        """
        Calculate option premium using Black-Scholes formula.

        Args:
            spot: Current spot price
            strike: Strike price
            tte_years: Time to expiry in years (e.g., 3/365 = 3 days)
            iv: Implied volatility as decimal (e.g., 0.15 for 15%)
            option_type: "CE" for call, "PE" for put

        Returns:
            Option premium per unit (in ₹)
        """
        if tte_years <= 0 or iv <= 0:
            return 0.0

        d1 = (
            math.log(spot / strike) + (self.r + 0.5 * iv**2) * tte_years
        ) / (iv * math.sqrt(tte_years))
        d2 = d1 - iv * math.sqrt(tte_years)

        if option_type == "CE":
            premium = spot * norm.cdf(d1) - strike * math.exp(
                -self.r * tte_years
            ) * norm.cdf(d2)
        elif option_type == "PE":
            premium = strike * math.exp(-self.r * tte_years) * norm.cdf(
                -d2
            ) - spot * norm.cdf(-d1)
        else:
            raise ValueError(f"Invalid option_type: {option_type}")

        return max(premium, 0.01)  # Floor at 0.01 to avoid zero premiums

    def delta(
        self,
        spot: float,
        strike: float,
        tte_years: float,
        iv: float,
        option_type: str = "CE",
    ) -> float:
        """
        Calculate delta (rate of change of premium w.r.t. spot price).

        Args:
            spot: Current spot price
            strike: Strike price
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal
            option_type: "CE" for call, "PE" for put

        Returns:
            Delta as float (0-1 for calls, -1-0 for puts)
        """
        if tte_years <= 0 or iv <= 0:
            return 1.0 if option_type == "CE" else -1.0

        d1 = (
            math.log(spot / strike) + (self.r + 0.5 * iv**2) * tte_years
        ) / (iv * math.sqrt(tte_years))

        if option_type == "CE":
            return norm.cdf(d1)
        elif option_type == "PE":
            return norm.cdf(d1) - 1.0
        else:
            raise ValueError(f"Invalid option_type: {option_type}")

    def gamma(
        self, spot: float, strike: float, tte_years: float, iv: float
    ) -> float:
        """
        Calculate gamma (rate of change of delta).

        Args:
            spot: Current spot price
            strike: Strike price
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal

        Returns:
            Gamma as float (same for calls and puts)
        """
        if tte_years <= 0 or iv <= 0:
            return 0.0

        d1 = (
            math.log(spot / strike) + (self.r + 0.5 * iv**2) * tte_years
        ) / (iv * math.sqrt(tte_years))

        gamma = norm.pdf(d1) / (spot * iv * math.sqrt(tte_years))
        return gamma

    def theta(
        self,
        spot: float,
        strike: float,
        tte_years: float,
        iv: float,
        option_type: str = "CE",
    ) -> float:
        """
        Calculate theta (time decay per day).

        Args:
            spot: Current spot price
            strike: Strike price
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal
            option_type: "CE" for call, "PE" for put

        Returns:
            Theta per day (negative = decay) in ₹
        """
        if tte_years <= 0 or iv <= 0:
            return 0.0

        d1 = (
            math.log(spot / strike) + (self.r + 0.5 * iv**2) * tte_years
        ) / (iv * math.sqrt(tte_years))
        d2 = d1 - iv * math.sqrt(tte_years)

        if option_type == "CE":
            theta = (
                -(spot * norm.pdf(d1) * iv) / (2 * math.sqrt(tte_years))
                - self.r
                * strike
                * math.exp(-self.r * tte_years)
                * norm.cdf(d2)
            )
        elif option_type == "PE":
            theta = (
                -(spot * norm.pdf(d1) * iv) / (2 * math.sqrt(tte_years))
                + self.r
                * strike
                * math.exp(-self.r * tte_years)
                * norm.cdf(-d2)
            )
        else:
            raise ValueError(f"Invalid option_type: {option_type}")

        # Convert to per day (divide by 365)
        return theta / 365.0

    def vega(
        self, spot: float, strike: float, tte_years: float, iv: float
    ) -> float:
        """
        Calculate vega (sensitivity to IV change of 1%).

        Args:
            spot: Current spot price
            strike: Strike price
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal

        Returns:
            Vega per 1% IV change (same for calls and puts) in ₹
        """
        if tte_years <= 0 or iv <= 0:
            return 0.0

        d1 = (
            math.log(spot / strike) + (self.r + 0.5 * iv**2) * tte_years
        ) / (iv * math.sqrt(tte_years))

        # Vega is per 1% IV change, so we scale by 0.01
        vega = spot * norm.pdf(d1) * math.sqrt(tte_years) * 0.01
        return vega

    def iv_from_vix(self, vix_level: float, weeks_to_expiry: int = 1) -> float:
        """
        Convert VIX level to implied volatility for options.

        VIX is annualized 30-day IV. For shorter-term options (weekly), apply
        a slight upward adjustment to match market microstructure.

        Args:
            vix_level: Current India VIX level (e.g., 20 for 20%)
            weeks_to_expiry: Weeks to option expiry (1 for weekly, 4+ for monthly)

        Returns:
            Implied volatility as decimal (e.g., 0.20 for 20%)
        """
        iv = vix_level / 100.0

        # Weekly options typically trade at slightly higher IV than 30-day
        # due to term structure and spot variance adjustments
        if weeks_to_expiry <= 1:
            iv *= 1.15  # +15% upward adjustment for weekly
        elif weeks_to_expiry == 2:
            iv *= 1.08
        # For 3+ weeks, use VIX level as-is

        return iv

    def get_atm_straddle_premium(
        self, spot: float, tte_years: float, iv: float
    ) -> float:
        """
        Calculate ATM straddle premium (CE + PE).

        Quick proxy: straddle ≈ spot × iv × sqrt(tte_years) × 0.8
        Also validates with full BS pricing.

        Args:
            spot: Current spot price
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal

        Returns:
            Total straddle premium (call + put) at ATM strike
        """
        if tte_years <= 0 or iv <= 0:
            return 0.0

        atm_strike = (spot // 50) * 50  # Round to nearest 50
        ce_premium = self.price(spot, atm_strike, tte_years, iv, "CE")
        pe_premium = self.price(spot, atm_strike, tte_years, iv, "PE")

        return ce_premium + pe_premium

    def get_affordable_strikes(
        self,
        spot: float,
        budget: float,
        tte_years: float,
        iv: float,
        lot_size: int = 75,
        direction: str = "CE",
    ) -> List[Dict]:
        """
        Get list of strikes that are affordable within budget.

        Args:
            spot: Current spot price
            budget: Maximum ₹ budget for entire lot
            tte_years: Time to expiry in years
            iv: Implied volatility as decimal
            lot_size: Lot size (default 75 for NIFTY options)
            direction: "CE" for calls (above ATM) or "PE" for puts (below ATM)

        Returns:
            List of dicts with keys: strike, premium_per_unit, total_cost, delta, moneyness
            Sorted by total_cost ascending (cheapest first)
        """
        atm_strike = (spot // 50) * 50
        strikes = []

        if direction == "CE":
            # ATM to ATM+500 in steps of 50
            strike_range = np.arange(atm_strike, atm_strike + 550, 50)
        else:  # PE
            # ATM-500 to ATM in steps of 50
            strike_range = np.arange(atm_strike - 500, atm_strike + 50, 50)

        for strike in strike_range:
            if strike <= 0:
                continue

            premium = self.price(spot, strike, tte_years, iv, direction)
            total_cost = premium * lot_size

            if total_cost <= budget:
                delta = abs(self.delta(spot, strike, tte_years, iv, direction))
                moneyness = strike / spot

                strikes.append(
                    {
                        "strike": int(strike),
                        "premium_per_unit": round(premium, 2),
                        "total_cost": round(total_cost, 2),
                        "delta": round(delta, 3),
                        "moneyness": round(moneyness, 3),
                    }
                )

        # Sort by total cost ascending
        strikes.sort(key=lambda x: x["total_cost"])
        return strikes

    def estimate_exit_premium(
        self,
        entry_premium: float,
        entry_spot: float,
        exit_spot: float,
        entry_tte: float,
        exit_tte: float,
        entry_iv: float,
        exit_iv: float,
        strike: float,
        option_type: str = "CE",
    ) -> float:
        """
        Estimate what the premium would be at exit conditions.

        Accounts for:
        - Change in spot price
        - Time decay
        - Change in IV

        Args:
            entry_premium: Premium paid at entry
            entry_spot: Spot price at entry
            exit_spot: Spot price at exit
            entry_tte: Time to expiry (years) at entry
            exit_tte: Time to expiry (years) at exit
            entry_iv: IV at entry (decimal)
            exit_iv: IV at exit (decimal)
            strike: Strike price
            option_type: "CE" or "PE"

        Returns:
            Estimated exit premium (in ₹)
        """
        if exit_tte <= 0:
            # Expired, intrinsic value only
            if option_type == "CE":
                return max(exit_spot - strike, 0.0)
            else:
                return max(strike - exit_spot, 0.0)

        exit_premium = self.price(exit_spot, strike, exit_tte, exit_iv, option_type)
        return max(exit_premium, 0.01)
