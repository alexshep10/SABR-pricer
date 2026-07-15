# SABR + Black option pricer

This small Python project prices **European** options on a **forward** in two steps:

1. **SABR (Hagan approximation)** produces a strike- and maturity-dependent **Black implied volatility** \(\sigma_{\mathrm{imp}}(K, T)\).
2. That volatility is fed into the **Black (Black–76) formula** (the forward version of Black–Scholes) to obtain the option price.

## Why two models?

- **Black–Scholes / Black** assumes a **constant** volatility: the smile is flat.
- **SABR** captures a realistic **volatility smile**: implied volatility changes with strike and expiry.

Here, SABR does not replace the pricing formula; it **parameterises the smile** that Black then uses.

## SABR parameters (intuition)

| Parameter | Role |
|-----------|------|
| **alpha** | Overall level of volatility (initial stochastic volatility scale). |
| **beta** | Backbone of the smile in the CEV-like term \(F^\beta\): \(\beta=1\) is lognormal-like in the underlying dynamics; lower \(\beta\) pushes skew differently. |
| **rho** | Correlation between the underlying and volatility shocks: typically negative **equity skew** when \(\rho < 0\). |
| **nu** | Volatility of volatility: larger \(\nu\) means a more curved smile. |

## Layout

- `black_scholes.py` — Black formula on \(F\), with `F` or spot `S` input; edge cases for \(T\), \(\sigma\), \(K\).
- `sabr.py` — Hagan lognormal implied vol (`beta` in \([0,1]\)), ATM branch, and `price_option_sabr`.
- `calibration.py` — Least-squares `calibrate_sabr_to_market` using `scipy.optimize.minimize`.
- `main.py` — Multi-tenor smiles, \((K, T)\) vol surface plot, and Black prices on the grid.
- `demo_calibration.py` — Fit SABR to a synthetic smile and recover vols.
- `test_pricer.py` — ATM branch, flat-smile limit, and put–call parity checks.

## Run

```bash
cd sabr_bs_pricer
pip install -r requirements.txt
python main.py
python demo_calibration.py
python -m unittest test_pricer -v
```

- `main.py` builds SABR vols over several tenors and strikes, prints the surface and prices, and writes `sabr_smile.png` (smiles by tenor) plus `sabr_surface.png` (3D \((K, T)\) surface).
- `demo_calibration.py` builds a synthetic market smile from known parameters, calibrates back, prints residuals, and writes `sabr_calibration.png`.

## Limitations

This is a teaching / portfolio pipeline, not production pricing infrastructure. The SABR layer uses the **Hagan lognormal approximation**, which is first-order in maturity and can misbehave for very long expiries or extreme strikes. The multi-tenor surface in `main.py` uses **one shared** \((\alpha, \beta, \rho, \nu)\) across expiries (a demo of the Hagan formula, not a market-style term structure of parameters). Calibration is **single-expiry least squares** on one forward level (no per-slice or joint surface fits, no quote weights, no butterfly/calendar **arbitrage** filters). Optimizer failure is not surfaced to the caller. There are no Greeks, no local-vol / PDE comparison, and no claim of market-ready speed or robustness.
