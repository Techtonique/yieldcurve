"""Diagnostic plots for fitted CurveStripper models (mirrors laguerre's plot_curve_diagnostics)."""
from typing import Optional

import numpy as np


def _fwd(maturities: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Discrete forward rates between consecutive maturities (NaN where undefined)."""
    df = np.asarray(df, dtype=float)
    out = np.full(len(maturities) - 1, np.nan)
    ok = (df[:-1] > 0) & (df[1:] > 0)
    out[ok] = -np.log(df[1:][ok] / df[:-1][ok]) / np.diff(maturities)[ok]
    return out


def plot_curve_diagnostics(model, bootstrap=None, bumped=None,
                           maturities_plus: Optional[np.ndarray] = None,
                           label: str = "", penalty: float = 1e-6):
    """Six-panel diagnostic figure for a fitted ``CurveStripper``.

    Panels
    ------
    1. Spot curve vs bootstrap (and the estimator's own curve, if ``exact_repricing``).
    2. Forward curve before / after the no-static-arbitrage projection, with violation count.
    3. Par-rate errors per swap in bp (before / after the repricing correction).
    4. Linearization bias of ``1 - rT`` vs ``exp(-rT)`` in bp, over the extended grid.
    5. Repricing correction ``h(t) = p(t) / mu(t) - 1`` (Wilson-function correction).
    6. Bump sensitivity: spot(bumped) - spot(base), if ``bumped`` is given.

    Parameters
    ----------
    model : fitted CurveStripper
    bootstrap : fitted CurveStripper, optional
        Bootstrap reference; fitted on the same quotes if omitted.
    bumped : fitted CurveStripper, optional
        Same configuration fitted on bumped quotes.
    maturities_plus : array, optional
        Grid for interpolation + extrapolation (default: payment dates + 20y).
    label : str
        Title prefix.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from ..stripcurve import CurveStripper

    mats = (model._default_maturities_plus() if maturities_plus is None
            else np.sort(np.asarray(maturities_plus, dtype=float)))
    T = np.asarray(model.maturities, dtype=float)
    t_last = float(np.asarray(model.cashflow_dates_)[-1])
    corrected = getattr(model, "repricing_weights_", None) is not None

    if bootstrap is None:
        bootstrap = CurveStripper().fit(T, np.asarray(model.swap_rates), tenor_swaps=model.tenor_swaps)

    curve = model.predict(mats)
    prior = model._predict_prior(mats) if corrected else None
    diag = model.repricing_diagnostics(penalty=penalty, maturities_plus=mats)

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax = ax.ravel()
    c_model, c_prior, c_boot, c_raw = "#1f6fb4", "#9aa5b1", "#d1495b", "#e6a23c"

    # 1. spot curve vs bootstrap
    a = ax[0]
    if corrected:
        a.plot(mats, prior.spot_rates * 100, "--", color=c_prior, lw=1.5, label="estimator alone (prior)")
    a.plot(mats, curve.spot_rates * 100, color=c_model, lw=2, label="model")
    boot = bootstrap.predict(T)
    a.plot(T, boot.spot_rates * 100, "o", color=c_boot, ms=4, label="bootstrap")
    a.axvline(t_last, color="k", ls=":", lw=1)
    a.set_title("Spot rates")
    a.set_ylabel("%")
    a.legend(fontsize=8)

    # 2. forward curve raw vs projected
    a = ax[1]
    raw = curve.discount_factors_raw if curve.discount_factors_raw is not None else curve.discount_factors
    a.plot(mats[1:], _fwd(mats, raw) * 100, color=c_raw, lw=1.2, label="before projection")
    a.plot(mats[1:], _fwd(mats, curve.discount_factors) * 100, color=c_model, lw=2, label="after projection")
    if corrected:
        a.plot(mats[1:], _fwd(mats, prior.discount_factors) * 100, "--", color=c_prior, lw=1.2,
               label="estimator alone (prior)")
    a.axhline(0, color="k", lw=0.6)
    a.axvline(t_last, color="k", ls=":", lw=1)
    a.set_title(f"Forward rates (no-arbitrage violations: {diag['n_arbitrage_violations_plus']})")
    a.set_ylabel("%")
    a.legend(fontsize=8)

    # 3. par-rate errors per swap
    a = ax[2]
    x = np.arange(len(T))
    w = 0.4 if corrected else 0.8
    if corrected:
        a.bar(x - w / 2, diag["par_rate_errors_bp_prior"], w, color=c_prior,
              label=f"estimator alone (max {diag['max_abs_par_error_bp_prior']:.1f} bp)")
        a.bar(x + w / 2, diag["par_rate_errors_bp"], w, color=c_model,
              label=f"corrected (max {diag['max_abs_par_error_bp']:.2g} bp)")
    else:
        a.bar(x, diag["par_rate_errors_bp"], w, color=c_model,
              label=f"model (max {diag['max_abs_par_error_bp']:.1f} bp)")
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x)
    a.set_xticklabels([f"{t:g}" for t in T], fontsize=7, rotation=90 if len(T) > 15 else 0)
    a.set_title(f"Par-rate errors (repricing RMSE {diag['RMSE']:.1e})")
    a.set_xlabel("swap maturity (years)")
    a.set_ylabel("model par rate - quote (bp)")
    a.legend(fontsize=8)

    # 4. linearization bias
    a = ax[3]
    r = (prior if corrected else curve).spot_rates
    lin = 1 - mats * r
    bias = np.full_like(mats, np.nan)
    ok = lin > 0
    bias[ok] = (-np.log(lin[ok]) / mats[ok] - r[ok]) * 1e4
    a.plot(mats, bias, color="k", lw=1.5)
    if np.any(~ok):
        a.plot(mats[~ok], np.zeros((~ok).sum()), "x", color=c_boot, label="1 - rT <= 0 (approximation invalid)")
        a.legend(fontsize=8)
    a.axvline(t_last, color="k", ls=":", lw=1)
    a.set_title("Linearization bias: 1 - rT vs exp(-rT)")
    a.set_ylabel("implied-rate bias (bp)")

    # 5. repricing correction h(t)
    a = ax[4]
    if corrected:
        h = curve.discount_factors_raw / prior.discount_factors - 1
        a.plot(mats, h * 100, color=c_model, lw=2)
        a.axhline(0, color="k", lw=0.6)
        a.axvline(t_last, color="k", ls=":", lw=1)
        a.set_title(f"Correction h(t) = p/mu - 1  (||h|| = {diag['correction_norm']:.3g})")
        a.set_ylabel("%")
    else:
        a.text(0.5, 0.5, "exact_repricing=False\n(no correction)", ha="center", va="center",
               transform=a.transAxes, color="0.4")
        a.set_title("Correction h(t)")

    # 6. bump sensitivity
    a = ax[5]
    if bumped is not None:
        d = (bumped.predict(mats).spot_rates - curve.spot_rates) * 1e4
        a.plot(mats, d, color=c_model, lw=2)
        a.axhline(0, color="k", lw=0.6)
        a.axvline(t_last, color="k", ls=":", lw=1)
        a.set_title("Bump sensitivity: spot(bumped) - spot(base)")
        a.set_ylabel("bp")
    else:
        a.text(0.5, 0.5, "no bumped model given", ha="center", va="center",
               transform=a.transAxes, color="0.4")
        a.set_title("Bump sensitivity")

    for a in ax:
        a.grid(alpha=0.3)
    for a in ax[3:]:
        a.set_xlabel("maturity (years)")
    fig.suptitle(f"{label}  |  curvature penalty {diag['fwd_curvature_penalty']:.3g}, "
                 f"violations at payment dates {diag['n_arbitrage_violations']}", fontsize=11)
    fig.tight_layout()
    return fig
