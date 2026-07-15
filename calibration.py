"""
Calibration of SABR parameters to a grid of market implied volatilities.

This module sets up a least-squares objective and uses ``scipy.optimize.minimize``
with box constraints. A production calibrator would add arbitrage checks,
weighting, and multi-expiry joint fits.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from sabr import sabr_implied_vol


def calibrate_sabr_to_market(
    F: float,
    strikes: Sequence[float],
    expiries: Sequence[float],
    market_vols: Sequence[float],
    *,
    x0: Tuple[float, float, float, float] = (0.2, 0.5, 0.0, 0.3),
) -> Tuple[float, float, float, float]:
    """
    Fit SABR (alpha, beta, rho, nu) to market Black implied vols by least squares.

    Parameters
    ----------
    F
        Forward common to the quotes (single slice; extend for full surfaces).
    strikes, expiries, market_vols
        Equal-length sequences of strikes, expiries (years), and market IVs.
    x0
        Initial guess ``(alpha, beta, rho, nu)``.

    Returns
    -------
    alpha, beta, rho, nu
        Calibrated parameters.

    Constraints (enforced via bounds)
    ---------------------------------
    - ``alpha > 0``, ``nu > 0``
    - ``0 <= beta <= 1``
    - ``-0.999 <= rho <= 0.999``

    Notes
    -----
    The objective is sum_i ( sigma_SABR(F, K_i, T_i, ...) - sigma_market_i )^2.
    This is a placeholder-style calibrator: no Jacobian, no global search, and a
    single forward level.
    """
    Ks = np.asarray(strikes, dtype=float).ravel()
    Ts = np.asarray(expiries, dtype=float).ravel()
    vmkt = np.asarray(market_vols, dtype=float).ravel()
    if not (Ks.size == Ts.size == vmkt.size):
        raise ValueError("strikes, expiries, and market_vols must have the same length.")

    def objective(theta: np.ndarray) -> float:
        alpha, beta, rho, nu = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        se = 0.0
        for K, T, v in zip(Ks, Ts, vmkt):
            v_model = sabr_implied_vol(F, float(K), float(T), alpha, beta, rho, nu)
            if not np.isfinite(v_model):
                return 1e12
            dv = v_model - float(v)
            se += dv * dv
        return se

    # alpha, nu strictly positive; beta in [0,1]; rho in (-1,1)
    bounds = [
        (1e-8, 5.0),  # alpha
        (0.0, 1.0),  # beta
        (-0.999, 0.999),  # rho
        (1e-8, 5.0),  # nu
    ]

    res = minimize(
        objective,
        x0=np.asarray(x0, dtype=float),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not res.success:
        # Still return best found; caller can inspect res.message in extensions.
        pass
    alpha, beta, rho, nu = (float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]))
    return alpha, beta, rho, nu
