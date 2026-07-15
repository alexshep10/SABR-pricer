"""
Black (Black–76) formula for European options on a forward price.

The same normal CDF structure as Black–Scholes, with the forward F in place of
the discounted spot. For a non-dividend stock, F = S * exp(r * T).
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

from scipy.stats import norm

OptionType = Literal["call", "put"]


def _forward_from_inputs(
    F: Optional[float],
    S: Optional[float],
    r: float,
    T: float,
) -> float:
    """Resolve forward F from explicit F or from spot S (no dividends)."""
    if F is not None:
        return float(F)
    if S is not None:
        return float(S) * math.exp(float(r) * float(T))
    raise ValueError("Provide either forward F or spot S.")


def black_d1_d2(F: float, K: float, T: float, sigma: float) -> Tuple[float, float]:
    """
    Black model d1 and d2 (log-moneyness in the forward measure).

    d1 = (ln(F/K) + 0.5 * sigma^2 * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    """
    F, K, T, sigma = float(F), float(K), float(T), float(sigma)
    if sigma <= 0.0 or T <= 0.0:
        # Caller should use intrinsic branch; return finite placeholders.
        return 0.0, 0.0
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def price_black_option(
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType,
    *,
    F: Optional[float] = None,
    S: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Price a European call or put using the Black (forward) formula.

    Black call / put on forward F (discount factor exp(-rT))::

        C = exp(-rT) * [ F * N(d1) - K * N(d2) ]
        P = exp(-rT) * [ K * N(-d2) - F * N(-d1) ]

    Parameters
    ----------
    K
        Strike.
    T
        Time to expiry in years.
    r
        Continuously compounded risk-free rate (used only in discounting).
    sigma
        Black implied volatility (annualised).
    option_type
        ``\"call\"`` or ``\"put\"``.
    F
        Forward price. If omitted, ``S`` must be given.
    S
        Spot price. Forward is taken as ``S * exp(r * T)`` (no dividends).

    Returns
    -------
    price, d1, d2
        Option price and the usual Black d1, d2 (zeros if intrinsic branch used).

    Edge cases
    ----------
    - ``T <= 0``: undiscounted intrinsic (expiry value).
    - ``sigma <= 0``: intrinsic under the model (no vol smile contribution).
    - ``K <= 0``: call tends to discounted forward; put is zero if ``K <= 0``.
    """
    if option_type not in ("call", "put"):
        raise ValueError('option_type must be "call" or "put".')

    Ff = _forward_from_inputs(F, S, r, T)
    K, T, r, sigma = float(K), float(T), float(r), float(sigma)

    # Discount: for non-positive T, treat as immediate exercise (no discount).
    discount = math.exp(-r * T) if T > 0.0 else 1.0

    def intrinsic_call() -> float:
        return max(Ff - K, 0.0)

    def intrinsic_put() -> float:
        return max(K - Ff, 0.0)

    # Strike non-positive: put has no intrinsic if K <= 0; call is full forward leg.
    if K <= 0.0:
        if option_type == "call":
            return discount * Ff, float("inf"), float("inf")
        return 0.0, float("-inf"), float("-inf")

    # Expired or zero/negative time: intrinsic only.
    if T <= 0.0:
        if option_type == "call":
            return intrinsic_call(), 0.0, 0.0
        return intrinsic_put(), 0.0, 0.0

    # Zero or negative volatility: model collapses to step payoff at F vs K.
    if sigma <= 0.0:
        if option_type == "call":
            ic = intrinsic_call()
            return discount * ic, 0.0, 0.0
        ip = intrinsic_put()
        return discount * ip, 0.0, 0.0

    d1, d2 = black_d1_d2(Ff, K, T, sigma)
    if option_type == "call":
        price = discount * (Ff * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = discount * (K * norm.cdf(-d2) - Ff * norm.cdf(-d1))
    return float(price), float(d1), float(d2)
