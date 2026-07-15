"""
Synthetic-data calibration demo: generate a SABR smile, fit parameters back,
and compare market vs model vols.

Run from this directory::

    python demo_calibration.py
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import pandas as pd

from calibration import calibrate_sabr_to_market
from sabr import sabr_implied_vol


def main() -> None:
    # True parameters used to build the "market" smile
    F = 100.0
    T = 1.0
    true = (0.25, 0.6, -0.35, 0.45)  # alpha, beta, rho, nu
    alpha_t, beta_t, rho_t, nu_t = true

    strikes = [70, 80, 90, 95, 100, 105, 110, 120, 130]
    market_vols = [
        sabr_implied_vol(F, float(K), T, alpha_t, beta_t, rho_t, nu_t)
        for K in strikes
    ]
    expiries = [T] * len(strikes)

    # Deliberately off initial guess so the optimiser has work to do
    x0 = (0.15, 0.5, 0.0, 0.25)
    alpha, beta, rho, nu = calibrate_sabr_to_market(
        F, strikes, expiries, market_vols, x0=x0
    )

    fitted_vols = [
        sabr_implied_vol(F, float(K), T, alpha, beta, rho, nu) for K in strikes
    ]
    residuals = [f - m for f, m in zip(fitted_vols, market_vols)]
    rmse = (sum(r * r for r in residuals) / len(residuals)) ** 0.5
    max_abs = max(abs(r) for r in residuals)

    pd.set_option("display.width", 100)
    pd.set_option("display.float_format", lambda x: f"{x:,.6f}")

    print("\nSABR calibration demo (synthetic single-expiry smile)\n")
    print(f"Forward F = {F}, maturity T = {T}")
    print(
        f"True:     alpha={alpha_t:.6f}, beta={beta_t:.6f}, "
        f"rho={rho_t:.6f}, nu={nu_t:.6f}"
    )
    print(
        f"Fitted:   alpha={alpha:.6f}, beta={beta:.6f}, "
        f"rho={rho:.6f}, nu={nu:.6f}"
    )
    print(f"Start x0: alpha={x0[0]}, beta={x0[1]}, rho={x0[2]}, nu={x0[3]}")
    print(f"\nVol RMSE = {rmse:.3e}   |max residual| = {max_abs:.3e}\n")

    df = pd.DataFrame(
        {
            "Strike": strikes,
            "Market IV": market_vols,
            "Fitted IV": fitted_vols,
            "Residual": residuals,
        }
    )
    print(df.to_string(index=False))

    plt.figure(figsize=(8, 5))
    plt.plot(strikes, market_vols, "o", label="Synthetic market", color="tab:blue")
    plt.plot(strikes, fitted_vols, "-", label="Fitted SABR", color="tab:orange")
    plt.xlabel("Strike K")
    plt.ylabel("Implied volatility")
    plt.title("Calibration: market smile vs fitted SABR")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = "sabr_calibration.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved calibration plot to: {out_path}")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
