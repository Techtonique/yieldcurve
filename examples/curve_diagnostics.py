"""Repricing / no-arbitrage diagnostics and plots, with and without exact_repricing.

Bump tests follow the paper: AP10 2y par rate +1bp, And07 5y par rate +10bp.
Figures are written to ./diagnostics/ ; a summary table is printed.
"""
import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from tabulate import tabulate

from yieldcurveml.stripcurve import CurveStripper
from yieldcurveml.utils import get_swap_rates, plot_curve_diagnostics

warnings.filterwarnings("ignore")
OUT = "diagnostics"
os.makedirs(OUT, exist_ok=True)

BUMPS = {"ap10": (2, 1e-4), "and07": (5, 10e-4)}
ESTIMATORS = {
    "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=100, random_state=42),
    "Ridge": lambda: Ridge(alpha=1e-6),
}


def main():
    rows = []
    for dataset, (bump_T, bump) in BUMPS.items():
        d = get_swap_rates(dataset)
        rates_bumped = d.rate.copy()
        rates_bumped[list(d.maturity).index(bump_T)] += bump
        boot = CurveStripper().fit(d.maturity, d.rate)
        for est_name, make in ESTIMATORS.items():
            for exact in (False, True):
                kw = dict(type_regressors="laguerre", lambda1=2.5, lambda2=4.5, exact_repricing=exact)
                m = CurveStripper(estimator=make(), **kw).fit(d.maturity, d.rate)
                mb = CurveStripper(estimator=make(), **kw).fit(d.maturity, rates_bumped)
                label = f"{dataset} / Laguerre + {est_name} / exact_repricing={exact}"
                fig = plot_curve_diagnostics(m, bootstrap=boot, bumped=mb, label=label)
                fig.savefig(f"{OUT}/{dataset}_{est_name}_{'exact' if exact else 'base'}.png", dpi=110)
                plt.close(fig)
                dg = m.repricing_diagnostics()
                rows.append([dataset, est_name, exact, f"{dg['RMSE']:.1e}", f"{dg['RMSE_raw']:.1e}",
                             f"{dg['max_abs_par_error_bp']:.2f}", f"{dg['fwd_curvature_penalty']:.3g}",
                             dg["n_arbitrage_violations"], dg["n_arbitrage_violations_plus"],
                             f"{dg.get('correction_norm', np.nan):.3g}"])
    print(tabulate(rows, headers=["data", "estimator", "exact", "RMSE", "RMSE raw", "max |par err| bp",
                                  "fwd curvature", "violations", "violations plus", "||h||"],
                   tablefmt="github"))


if __name__ == "__main__":
    main()
