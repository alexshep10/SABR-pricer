"""
Example: SABR implied-vol smiles across tenors, a (K, T) surface, and Black prices.

Run from this directory::

    python main.py
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  — registers 3D projection

from sabr import price_option_sabr, sabr_implied_vol


def build_sabr_vol_surface(
    F: float,
    strikes: list[float],
    tenors: list[float],
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> np.ndarray:
    """
    SABR Black implied vol on a strike × tenor grid.

    Returns
    -------
    ndarray, shape (n_tenors, n_strikes)
    """
    surface = np.empty((len(tenors), len(strikes)), dtype=float)
    for i, T in enumerate(tenors):
        for j, K in enumerate(strikes):
            surface[i, j] = sabr_implied_vol(
                F, float(K), float(T), alpha, beta, rho, nu
            )
    return surface


def main() -> None:
    F = 100.0
    r = 0.05
    alpha = 0.2
    beta = 1.0
    rho = -0.3
    nu = 0.5

    strikes = [70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0]
    tenors = [0.25, 0.5, 1.0, 2.0, 5.0]

    vol_surface = build_sabr_vol_surface(
        F, strikes, tenors, alpha, beta, rho, nu
    )

    pd.set_option("display.max_rows", 40)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:,.6f}")

    print("\nSABR implied volatility surface (rows = tenor T, columns = strike K)\n")
    print(f"Forward F = {F}, rate r = {r}")
    print(f"SABR: alpha = {alpha}, beta = {beta}, rho = {rho}, nu = {nu}\n")

    vol_df = pd.DataFrame(
        vol_surface,
        index=[f"T={T:g}y" for T in tenors],
        columns=[f"K={int(K)}" for K in strikes],
    )
    print(vol_df.to_string())

    # Prices on the full grid (Black with SABR vol)
    price_rows = []
    for T in tenors:
        for K in strikes:
            sigma = sabr_implied_vol(F, K, T, alpha, beta, rho, nu)
            c_price, _, _, _ = price_option_sabr(
                F, K, T, r, alpha, beta, rho, nu, "call"
            )
            p_price, _, _, _ = price_option_sabr(
                F, K, T, r, alpha, beta, rho, nu, "put"
            )
            price_rows.append(
                {
                    "Tenor": T,
                    "Strike": K,
                    "SABR IV": sigma,
                    "Call": c_price,
                    "Put": p_price,
                }
            )
    price_df = pd.DataFrame(price_rows)
    print("\nEuropean prices (Black formula + SABR IV) on the (K, T) grid\n")
    print(price_df.to_string(index=False))

    # --- 2D: one smile per tenor ---
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    for i, T in enumerate(tenors):
        ax1.plot(
            strikes,
            vol_surface[i, :],
            marker="o",
            linestyle="-",
            label=f"T = {T:g}y",
        )
    ax1.set_xlabel("Strike K")
    ax1.set_ylabel("SABR implied volatility")
    ax1.set_title("SABR smiles by tenor")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    smile_path = "sabr_smile.png"
    fig1.savefig(smile_path, dpi=150)
    print(f"\nSaved multi-tenor smiles to: {smile_path}")

    # --- 3D: vol surface ---
    K_mesh, T_mesh = np.meshgrid(strikes, tenors)
    fig2 = plt.figure(figsize=(9, 6))
    ax2 = fig2.add_subplot(111, projection="3d")
    surf = ax2.plot_surface(
        K_mesh,
        T_mesh,
        vol_surface,
        cmap="viridis",
        edgecolor="none",
        alpha=0.9,
    )
    ax2.set_xlabel("Strike K")
    ax2.set_ylabel("Tenor T (years)")
    ax2.set_zlabel("Implied vol")
    ax2.set_title("SABR implied volatility surface")
    fig2.colorbar(surf, ax=ax2, shrink=0.6, label="IV")
    fig2.tight_layout()
    surface_path = "sabr_surface.png"
    fig2.savefig(surface_path, dpi=150)
    print(f"Saved vol surface to: {surface_path}")

    try:
        plt.show()
    except Exception:
        pass
    finally:
        plt.close("all")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
