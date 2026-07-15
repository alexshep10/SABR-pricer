"""
SABR implied volatility via Hagan et al. lognormal (beta in [0, 1]) approximation.

Dynamics (abstracting away the natural numeraire choice)::

    dF_t = alpha_t * F_t^beta * dW_t
    d alpha_t = nu * alpha_t * dZ_t
    dW_t dZ_t = rho dt

The returned quantity is the Black (forward) implied volatility sigma(K, T)
that matches the SABR marginal distribution to leading order in T.
"""

from __future__ import annotations

import math
from typing import Tuple

from black_scholes import OptionType, price_black_option

# Near-ATM: Hagan's general formula divides by log(F/K); use ATM expansion when tiny.
_ATM_LOG_ABS_TOL = 1e-10
# When |z| is tiny, the (z / x_z) ratio is ill-conditioned; fall back to ATM.
_Z_ABS_TOL = 1e-14


def sabr_implied_vol(
    F: float,
    K: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """
    Black implied volatility from the Hagan lognormal SABR approximation.

    Parameters
    ----------
    F, K
        Forward and strike (must be strictly positive).
    T
        Time to expiry (years); must be non-negative.
    alpha, beta, rho, nu
        SABR parameters (beta in [0, 1] for this implementation).

    Returns
    -------
    float
        Implied Black volatility (annualised).

    Notes
    -----
    For F very close to K, the general formula contains ``log(F/K)`` terms; we
    switch to Hagan's ATM expansion in that region. If ``nu`` is zero, ``z`` is
    zero and the non-ATM branch is undefined; we then use the ATM formula when
    F and K are sufficiently close, otherwise we still use ATM as a stable limit
    when ``|z|`` is negligible.
    """
    F, K, T = float(F), float(K), float(T)
    alpha, beta, rho, nu = float(alpha), float(beta), float(rho), float(nu)

    if F <= 0.0 or K <= 0.0:
        return float("nan")
    if T < 0.0:
        return float("nan")
    if alpha <= 0.0:
        return float("nan")
    if not (0.0 <= beta <= 1.0):
        return float("nan")
    if nu < 0.0:
        return float("nan")
    if not (-1.0 < rho < 1.0):
        return float("nan")

    log_fk = math.log(F / K)
    if abs(log_fk) <= _ATM_LOG_ABS_TOL:
        return _sabr_iv_atm_hagan(F, T, alpha, beta, rho, nu)

    fk = F * K
    fk_half = math.pow(fk, (1.0 - beta) / 2.0)

    # z = (nu / alpha) * (F*K)^((1-beta)/2) * log(F/K)
    if nu == 0.0:
        z = 0.0
    else:
        z = (nu / alpha) * fk_half * log_fk

    if abs(z) <= _Z_ABS_TOL:
        return _sabr_iv_atm_hagan(F, T, alpha, beta, rho, nu)

    # x(z) = log( (sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho) )
    disc = 1.0 - 2.0 * rho * z + z * z
    if disc < 0.0:
        disc = 0.0
    inner = (math.sqrt(disc) + z - rho) / (1.0 - rho)
    if inner <= 0.0:
        return _sabr_iv_atm_hagan(F, T, alpha, beta, rho, nu)
    x_z = math.log(inner)

    if abs(x_z) <= _Z_ABS_TOL:
        return _sabr_iv_atm_hagan(F, T, alpha, beta, rho, nu)

    log_fk_sq = log_fk * log_fk
    log_fk_4 = log_fk_sq * log_fk_sq

    denom_inner = (
        1.0
        + ((1.0 - beta) ** 2 / 24.0) * log_fk_sq
        + ((1.0 - beta) ** 4 / 1920.0) * log_fk_4
    )
    denominator = fk_half * denom_inner

    pow_fk_1mb = math.pow(fk, 1.0 - beta)
    time_correction = 1.0 + T * (
        ((1.0 - beta) ** 2 / 24.0) * (alpha ** 2) / pow_fk_1mb
        + (rho * beta * nu * alpha / 4.0) / fk_half
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu ** 2)
    )

    sigma = (alpha / denominator) * (z / x_z) * time_correction
    if sigma <= 0.0 or not math.isfinite(sigma):
        return float("nan")
    return float(sigma)


def _sabr_iv_atm_hagan(
    F: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """
    Hagan ATM implied vol (F ≈ K), using forward F in the expansion::

        sigma_ATM = alpha / F^(1-beta) * {
            1 + T * [
                ((1-beta)^2 / 24) * alpha^2 / F^(2 - 2 beta)
                + (rho * beta * nu * alpha / 4) / F^(1 - beta)
                + ((2 - 3 rho^2) / 24) * nu^2
            ]
        }
    """
    if F <= 0.0 or alpha <= 0.0:
        return float("nan")
    pow_f_1mb = math.pow(F, 1.0 - beta)
    if pow_f_1mb == 0.0 and beta < 1.0:
        return float("nan")

    term_t = (
        ((1.0 - beta) ** 2 / 24.0) * (alpha ** 2) / math.pow(F, 2.0 - 2.0 * beta)
        + (rho * beta * nu * alpha / 4.0) / pow_f_1mb
        + ((2.0 - 3.0 * rho * rho) / 24.0) * (nu ** 2)
    )
    sigma_atm = (alpha / pow_f_1mb) * (1.0 + T * term_t)
    if sigma_atm <= 0.0 or not math.isfinite(sigma_atm):
        return float("nan")
    return float(sigma_atm)


def price_option_sabr(
    F: float,
    K: float,
    T: float,
    r: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    option_type: OptionType,
) -> Tuple[float, float, float, float]:
    """
    Price a European option by injecting SABR Black implied vol into the Black formula.

    Returns
    -------
    price, sigma_imp, d1, d2
        Option price, SABR implied volatility, and Black d1, d2.
    """
    sigma_imp = sabr_implied_vol(F, K, T, alpha, beta, rho, nu)
    price, d1, d2 = price_black_option(
        K, T, r, sigma_imp, option_type, F=F
    )
    return price, sigma_imp, d1, d2
