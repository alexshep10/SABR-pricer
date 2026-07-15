"""
Smoke / correctness checks for SABR implied vol and Black pricing.

Run from this directory::

    python -m unittest test_pricer -v
"""

from __future__ import annotations

import math
import unittest

from black_scholes import price_black_option
from sabr import price_option_sabr, sabr_implied_vol, _sabr_iv_atm_hagan


class TestSabrAtmBranch(unittest.TestCase):
    def test_exact_atm_matches_hagan_atm_formula(self) -> None:
        F = 100.0
        T = 1.0
        alpha, beta, rho, nu = 0.25, 0.5, -0.2, 0.4
        iv = sabr_implied_vol(F, F, T, alpha, beta, rho, nu)
        atm = _sabr_iv_atm_hagan(F, T, alpha, beta, rho, nu)
        self.assertTrue(math.isfinite(iv))
        self.assertAlmostEqual(iv, atm, places=12)

    def test_near_atm_matches_exact_atm(self) -> None:
        F = 100.0
        T = 0.5
        alpha, beta, rho, nu = 0.2, 1.0, -0.3, 0.5
        iv_atm = sabr_implied_vol(F, F, T, alpha, beta, rho, nu)
        iv_near = sabr_implied_vol(F, F * (1.0 + 1e-12), T, alpha, beta, rho, nu)
        self.assertAlmostEqual(iv_near, iv_atm, places=10)


class TestFlatSmileLimit(unittest.TestCase):
    def test_nu_zero_gives_flat_smile(self) -> None:
        """When nu = 0 the implementation collapses to the ATM expansion for all K."""
        F = 100.0
        T = 1.0
        alpha, beta, rho, nu = 0.22, 0.7, -0.1, 0.0
        strikes = [70.0, 85.0, 100.0, 115.0, 140.0]
        vols = [sabr_implied_vol(F, K, T, alpha, beta, rho, nu) for K in strikes]
        self.assertTrue(all(math.isfinite(v) for v in vols))
        for v in vols[1:]:
            self.assertAlmostEqual(v, vols[0], places=12)

    def test_beta_one_nu_zero_recovers_black_level_alpha(self) -> None:
        """beta=1, nu=0 => ATM (and flat) Black vol equals alpha."""
        F = 100.0
        T = 1.25
        alpha = 0.18
        iv = sabr_implied_vol(F, F, T, alpha, beta=1.0, rho=0.0, nu=0.0)
        self.assertAlmostEqual(iv, alpha, places=12)


class TestPutCallParity(unittest.TestCase):
    def test_black_parity_on_strike_grid(self) -> None:
        F, r, T, sigma = 100.0, 0.05, 1.0, 0.25
        discount = math.exp(-r * T)
        for K in (70.0, 90.0, 100.0, 110.0, 130.0):
            call, _, _ = price_black_option(K, T, r, sigma, "call", F=F)
            put, _, _ = price_black_option(K, T, r, sigma, "put", F=F)
            self.assertAlmostEqual(call - put, discount * (F - K), places=10)

    def test_sabr_priced_parity_on_strike_grid(self) -> None:
        F, r, T = 100.0, 0.04, 0.75
        alpha, beta, rho, nu = 0.2, 1.0, -0.3, 0.5
        discount = math.exp(-r * T)
        for K in (80.0, 95.0, 100.0, 105.0, 120.0):
            call, _, _, _ = price_option_sabr(
                F, K, T, r, alpha, beta, rho, nu, "call"
            )
            put, _, _, _ = price_option_sabr(
                F, K, T, r, alpha, beta, rho, nu, "put"
            )
            self.assertAlmostEqual(call - put, discount * (F - K), places=10)


if __name__ == "__main__":
    unittest.main()
