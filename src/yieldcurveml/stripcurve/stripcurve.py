import numpy as np
import pandas as pd
import warnings
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from typing import Literal, Optional, Union
from dataclasses import dataclass
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    max_error
)
from ..utils.utils import swap_cashflows_matrix, enforce_no_static_arbitrage
from ..utils.kernels import generate_kernel, smith_wilson_kernel
from .bootstrapcurve import RateCurveBootstrapper
from tabulate import tabulate
from scipy.optimize import newton
from scipy.interpolate import interp1d
from ..utils.datastructures import RatesContainer, CurveRates, RegressionDiagnostics


class CurveStripper(BaseEstimator, RegressorMixin):
    """Yield curve stripping estimator.
    
    Parameters
    ----------
    estimator : sklearn estimator, default=None
        Scikit-learn estimator to use for fitting. If None, uses bootstrap method.
    lambda1 : float, default=2.5
        First lambda parameter for NSS function
    lambda2 : float, default=4.5
        Second lambda parameter for NSS function
    type_regressors : str, default=None
        Type of basis functions, one of "laguerre", "cubic", "kernel", or None for bootstrap
    kernel_type : str, default=None
        Type of kernel to use if type_regressors is "kernel"
    interpolation : str, default='linear'
        Interpolation method for bootstrap
    exact_repricing : bool, default=False
        If True, the curve produced by the estimator is used as a prior mu(t)
        and corrected so that C @ p = V holds exactly (up to repricing_lambda):
            p(t) = mu(t) + mu(t) * sum_j W(t, u_j) mu(u_j) (C^T zeta)_j
        with W the Wilson kernel and zeta = (C K C^T + lambda I)^{-1} (V - C mu).
        This is Smith-Wilson with the ML curve in place of the flat UFR curve,
        so beyond the last cash flow the forward curve reverts to the ML forward.
    repricing_alpha : float, default=0.1
        Convergence speed of the Wilson kernel used for the correction.
    repricing_lambda : float, default=1e-10
        Ridge term on the correction system (0 = exact interpolation).
    **kwargs : dict
        Additional parameters for kernel generation
    """
    def __init__(
        self,
        estimator=None,
        lambda1: float = 2.5,
        lambda2: float = 4.5,
        type_regressors: Optional[Literal["laguerre", "cubic", "kernel"]] = None,
        kernel_type: Optional[Literal['matern', 'rbf', 'rationalquadratic', 'smithwilson']] = None,
        interpolation: Literal['linear', 'cubic'] = 'linear',
        exact_repricing: bool = False,
        repricing_alpha: float = 0.1,
        repricing_lambda: float = 1e-10,
        **kwargs
    ):
        self.estimator = estimator
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.type_regressors = type_regressors
        self.kernel_type = kernel_type
        self.interpolation = interpolation
        self.exact_repricing = exact_repricing
        self.repricing_alpha = repricing_alpha
        self.repricing_lambda = repricing_lambda
        self.repricing_weights_ = None
        self.cashflow_dates_ = None
        
        # Validate configuration
        if type_regressors in ["laguerre", "cubic"] and estimator is None:
            warnings.warn("For basis regression methods, an estimator should be provided. Falling back to bootstrap method.")
            self.type_regressors = None
        
        # Clear kernel_type if not using kernel regression
        if self.type_regressors != "kernel":
            self.kernel_type = None
            
        self.maturities = None
        self.swap_rates = None
        self.tenor_swaps = None
        self.T_UFR = None
        self.kernel_params_ = kwargs  # Store kernel parameters
        self.coef_ = None
        self.cashflows_ = None
        self.cashflow_dates_ = None
        self.curve_rates_ = None

    def _get_basis_functions(self, maturities: np.ndarray) -> np.ndarray:
        """Generate basis functions for the regression."""
        if self.type_regressors == "laguerre":
            temp1 = maturities / self.lambda1
            temp = np.exp(-temp1)
            temp2 = maturities / self.lambda2
            return np.column_stack([
                np.ones_like(maturities),
                temp,
                temp1 * temp,
                temp2 * np.exp(-temp2)
            ])
        elif self.type_regressors == "cubic":  # cubic
            return  np.column_stack([
                maturities,
                maturities**2,
                maturities**3
            ])
        elif self.type_regressors == "kernel":
            return generate_kernel(maturities, kernel_type=self.kernel_type, 
                              **self.kernel_params_)        
    
    def fit(
        self, 
        maturities: np.ndarray, 
        swap_rates: np.ndarray,
        tenor_swaps: Literal["1m", "3m", "6m", "1y"] = "6m",
        T_UFR: Optional[float] = None
    ) -> "CurveStripper":
        """Fit the curve stripper model.
        
        Parameters
        ----------
        maturities : np.ndarray
            Maturities of the swap rates
        swap_rates : np.ndarray
            Swap rates
        tenor_swaps : Literal["1m", "3m", "6m", "1y"], default="6m"
            Tenor of the swaps to use for the bootstrap
        T_UFR : float, default=None
            UFR to use for the Smith-Wilson method

        Returns
        -------
        self : CurveStripper
            Fitted curve stripper model
        """
        self.maturities = maturities
        self.swap_rates = swap_rates
        self.tenor_swaps = tenor_swaps
        self.T_UFR = T_UFR
        # Store inputs
        self.rates_ = RatesContainer(
            maturities=np.asarray(maturities),
            swap_rates=np.asarray(swap_rates)
        )
        # Get cashflows and store them
        self.cashflows_ = swap_cashflows_matrix(
            swap_rates=self.swap_rates,
            maturities=self.maturities,
            tenor_swaps=self.tenor_swaps
        )
        self.cashflow_dates_ = self.cashflows_.cashflow_dates[-1]        
        
        # Handle different fitting methods
        if self.type_regressors is None and self.estimator is None:
            # Bootstrap method
            bootstrapper = RateCurveBootstrapper(interpolation=self.interpolation)
            self.curve_rates_ = bootstrapper.fit(
                maturities=self.rates_.maturities,
                swap_rates=self.rates_.swap_rates,
                tenor_swaps=self.tenor_swaps
            )
            
        elif self.type_regressors == "kernel":
            if self.estimator is None:
                # Direct kernel solver (kernel inversion)
                lambda_reg = self.kernel_params_.get('lambda_reg', 1e-6)                
                # Generate kernel matrix using maturities
                K = generate_kernel(
                    self.cashflow_dates_,
                    kernel_type=self.kernel_type,
                    **self.kernel_params_
                )                
                # Calculate coefficients (solving the system)
                C = self.cashflows_.cashflow_matrix
                V = np.ones_like(self.maturities)
                if self.kernel_type == "smithwilson":
                    # For Smith-Wilson, include UFR adjustment
                    ufr = self.kernel_params_.get('ufr', 0.03)
                    mu = np.exp(-ufr * self.cashflow_dates_)
                    target = V - C @ mu              
                    # Solve the system using C @ K @ C.T to get correct dimensions
                    A = C @ K @ C.T + lambda_reg * np.eye(len(C))  # Now A is (n_maturities × n_maturities)
                    self.coef_ = np.linalg.solve(A, target)  # Now dimensions match                    
                else:          
                    A = C @ K @ C.T + lambda_reg * np.eye(len(C))
                    A = (A + A.T) / 2  # Ensure symmetry
                    self.coef_ = np.linalg.solve(A, V)
            else:
                # Kernel regression (using kernel as features)
                X = generate_kernel(
                    maturities.reshape(-1, 1),
                    kernel_type=self.kernel_type,
                    **self.kernel_params_
                )
                y = (self.cashflows_.cashflow_matrix.sum(axis=1) - 1) / maturities
                self.estimator.fit(X, y)
        else:
            # Standard basis regression (laguerre / cubic) : fit estimator before prediction
            if self.estimator is not None:
                X_train = self._get_basis_functions(np.asarray(self.maturities).reshape(-1))
                y_train = (self.cashflows_.cashflow_matrix.sum(axis=1) - 1) / np.asarray(self.maturities)
                # Ensure numpy arrays and correct shapes
                X_train = np.asarray(X_train)
                y_train = np.asarray(y_train).reshape(-1)
                # Fit the provided estimator
                self.estimator.fit(X_train, y_train)
        
        self.repricing_weights_ = None
        if self.exact_repricing and self.estimator is not None:
            self._fit_repricing_correction()

        # Calculate initial rates for all methods
        if self.curve_rates_ is None:
            self.curve_rates_ = self.predict(np.asarray(self.maturities, dtype=float))
        return self

    def _fit_repricing_correction(self, V: Optional[np.ndarray] = None) -> None:
        """Solve for the Smith-Wilson-type correction that makes C @ p = V hold."""
        C = self.cashflows_.cashflow_matrix
        u = np.asarray(self.cashflow_dates_, dtype=float)
        V = np.ones(C.shape[0]) if V is None else np.asarray(V, dtype=float)
        mu_u = self._predict_prior(u).discount_factors
        W0 = smith_wilson_kernel(u, u, alpha=self.repricing_alpha, ufr=None)
        K = mu_u[:, None] * W0 * mu_u[None, :]
        A = C @ K @ C.T
        A = (A + A.T) / 2 + self.repricing_lambda * np.trace(A) / len(A) * np.eye(len(A))
        zeta = np.linalg.solve(A, V - C @ mu_u)
        self._repricing_mu_u = mu_u
        self.repricing_weights_ = C.T @ zeta

    def _apply_repricing_correction(self, maturities: np.ndarray, prior: CurveRates) -> CurveRates:
        u = np.asarray(self.cashflow_dates_, dtype=float)
        W0 = smith_wilson_kernel(maturities, u, alpha=self.repricing_alpha, ufr=None)
        mu_t = prior.discount_factors
        df = mu_t * (1.0 + W0 @ (self._repricing_mu_u * self.repricing_weights_))
        df_raw = df.copy()
        if np.any(df <= 0):
            warnings.warn("Repricing correction produced non-positive discount factors; "
                          "try a larger repricing_alpha or repricing_lambda.")
            df = np.maximum(df, 1e-12)
        df = enforce_no_static_arbitrage(maturities, df)
        return CurveRates(
            maturities=maturities,
            spot_rates=-np.log(df) / maturities,
            forward_rates=self._calculate_forward_rates(maturities, df),
            discount_factors=df,
            discount_factors_raw=df_raw,
        )
    
    def _calculate_rates(self, maturities: np.ndarray, X: Optional[np.ndarray] = None) -> CurveRates:
        """Calculate spot rates, forward rates, and discount factors."""
        # Handle bootstrap case first
        if self.type_regressors is None and self.estimator is None:
            return self.curve_rates_

        # Handle kernel methods
        if self.type_regressors == "kernel":
            if self.estimator is None:
                # Direct kernel prediction
                K_interp = generate_kernel(
                    maturities,
                    kernel_type=self.kernel_type,
                    nodal_points=self.cashflow_dates_,
                    **{k: v for k, v in self.kernel_params_.items() if k != 'nodal_points'}
                )            
                # Calculate discount factors
                if self.kernel_type == "smithwilson":
                    ufr = self.kernel_params_.get('ufr', 0.03)
                    mu_interp = np.exp(-ufr * maturities)
                    # Use cashflow matrix for final calculation
                    C = self.cashflows_.cashflow_matrix
                    discount_factors = mu_interp + K_interp @ C.T @ self.coef_
                else:
                    discount_factors = K_interp @ self.coef_  

                discount_factors_raw = np.asarray(discount_factors, dtype=float).copy()
                discount_factors = enforce_no_static_arbitrage(maturities, discount_factors)

            else:
                # Kernel regression prediction
                if X is None:
                    nodal_points_2d = self.maturities.reshape(-1, 1)
                    maturities_2d = maturities.reshape(-1, 1)
                    X = generate_kernel(
                        maturities_2d,
                        kernel_type=self.kernel_type,
                        nodal_points=nodal_points_2d,
                        **{k: v for k, v in self.kernel_params_.items() if k != 'nodal_points'}
                    )
                spot_rates = self.estimator.predict(X)
                discount_factors = np.exp(-maturities * spot_rates)
                discount_factors_raw = discount_factors.copy()
                discount_factors = enforce_no_static_arbitrage(maturities, discount_factors)
                spot_rates = -np.log(discount_factors)/maturities
                
                # Calculate forward rates
                forward_rates = self._calculate_forward_rates(maturities, discount_factors)
                
                return CurveRates(
                    maturities=maturities,
                    spot_rates=spot_rates,
                    forward_rates=forward_rates,
                    discount_factors=discount_factors,
                    discount_factors_raw=discount_factors_raw
                )
        else:
            # Basis regression methods (laguerre/cubic)
            if X is None:
                X = self._get_basis_functions(maturities)
            
            if self.estimator is None:
                # This should not happen due to validation in __init__, but handle gracefully
                raise ValueError("Estimator is required for basis regression methods")
                
            spot_rates = self.estimator.predict(X)
            discount_factors = np.exp(-maturities * spot_rates)
            discount_factors_raw = discount_factors.copy()
            discount_factors = enforce_no_static_arbitrage(maturities, discount_factors)
            spot_rates = -np.log(discount_factors)/maturities
    
        # Calculate spot rates from discount factors (for direct kernel methods)
        if self.type_regressors == "kernel" and self.estimator is None:
            spot_rates = -np.log(discount_factors) / maturities
    
        # Calculate forward rates
        forward_rates = self._calculate_forward_rates(maturities, discount_factors)
    
        return CurveRates(
            maturities=maturities,
            spot_rates=spot_rates,
            forward_rates=forward_rates,
            discount_factors=discount_factors,
            discount_factors_raw=discount_factors_raw
        )

    def _calculate_forward_rates(self, maturities: np.ndarray, discount_factors: np.ndarray) -> np.ndarray:
        """Calculate pairwise forward rates between consecutive maturities. Length = len(maturities) - 1."""
        if len(maturities) <= 1:
            return np.array([])
        
        t1, t2 = maturities[:-1], maturities[1:]
        df1, df2 = discount_factors[:-1], discount_factors[1:]
        
        forward_rates = np.zeros(len(maturities) - 1)
        valid = (t2 > t1) & (df1 > 0) & (df2 > 0)
        forward_rates[valid] = -np.log(df2[valid] / df1[valid]) / (t2[valid] - t1[valid])
        return forward_rates    
        
    def _interpolate_bootstrap_rates(self, maturities: np.ndarray) -> CurveRates:
        """Interpolate bootstrap rates for requested maturities."""
        if np.array_equal(maturities, self.curve_rates_.maturities):
            return self.curve_rates_
            
        # Interpolate spot rates
        spot_rate_interpolator = interp1d(
            self.curve_rates_.maturities,
            self.curve_rates_.spot_rates,
            kind=self.interpolation,
            fill_value='extrapolate',
            bounds_error=False
        )
        spot_rates = spot_rate_interpolator(maturities)
        
        # Calculate discount factors and forward rates
        discount_factors = np.exp(-maturities * spot_rates)
        discount_factors_raw = discount_factors.copy()
        discount_factors = enforce_no_static_arbitrage(maturities, discount_factors)
        forward_rates = self._calculate_forward_rates(maturities, discount_factors)

        return CurveRates(
            maturities=maturities,
            spot_rates=spot_rates,
            forward_rates=forward_rates,
            discount_factors=discount_factors,
            discount_factors_raw=discount_factors_raw
        )
    
    def predict(self, maturities: np.ndarray) -> CurveRates:
        """Predict rates for given maturities."""
        check_is_fitted(self)
        maturities = np.asarray(maturities, dtype=float).reshape(-1)
        prior = self._predict_prior(maturities)
        if self.repricing_weights_ is None:
            return prior
        return self._apply_repricing_correction(maturities, prior)

    def _predict_prior(self, maturities: np.ndarray) -> CurveRates:
        """Curve implied by the estimator alone (no repricing correction)."""
        # Ensure maturities is 2D for kernel methods
        maturities = np.asarray(maturities).reshape(-1)  # First ensure 1D        
        if self.type_regressors is None and self.estimator is None:
            # Interpolate bootstrap results using scipy's interp1d
            return self._interpolate_bootstrap_rates(maturities)
        
        if self.type_regressors == "kernel":
            if self.estimator is None:
                # Direct kernel prediction
                return self._calculate_rates(maturities)
            else:
                # Ensure both inputs are 2D for kernel generation
                maturities_2d = maturities.reshape(-1, 1)
                nodal_points_2d = self.maturities.reshape(-1, 1)
                
                X = generate_kernel(
                    maturities_2d,
                    kernel_type=self.kernel_type,
                    nodal_points=nodal_points_2d,
                    **{k: v for k, v in self.kernel_params_.items() if k != 'nodal_points'}
                )
                return self._calculate_rates(maturities, X)
        else:
            # Standard basis functions
            X = self._get_basis_functions(maturities.ravel())
            return self._calculate_rates(maturities.ravel(), X)
    
    def get_diagnostics(
        self,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None
    ) -> Union[RegressionDiagnostics, tuple[RegressionDiagnostics, RegressionDiagnostics]]:
        """Calculate detailed regression diagnostics."""
        def calculate_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionDiagnostics:
            residuals = y_true - y_pred
            abs_residuals = np.abs(residuals)
            
            residuals_summary = {
                'mean': np.mean(residuals),
                'std': np.std(residuals),
                'median': np.median(residuals),
                'mad': np.median(abs_residuals),
                'skewness': float(np.mean(((residuals - np.mean(residuals)) / np.std(residuals)) ** 3)),
                'kurtosis': float(np.mean(((residuals - np.mean(residuals)) / np.std(residuals)) ** 4) - 3),
                'percentiles': {
                    '1%': np.percentile(residuals, 1),
                    '5%': np.percentile(residuals, 5),
                    '25%': np.percentile(residuals, 25),
                    '75%': np.percentile(residuals, 75),
                    '95%': np.percentile(residuals, 95),
                    '99%': np.percentile(residuals, 99)
                }
            }
            
            return RegressionDiagnostics(
                r2_score=r2_score(y_true, y_pred),
                rmse=np.sqrt(mean_squared_error(y_true, y_pred)),
                mae=mean_absolute_error(y_true, y_pred),
                max_error=max_error(y_true, y_pred),
                min_error=float(np.min(abs_residuals)),
                residuals=residuals,
                fitted_values=y_pred,
                actual_values=y_true,
                n_samples=len(y_true),
                residuals_summary=residuals_summary
            )
        
        # Training set diagnostics
        if self.estimator is None and self.type_regressors is None:
            # For bootstrap method, compare original swap rates with reconstructed rates
            y_train = self.rates_.swap_rates
            y_train_pred = self.predict(self.rates_.maturities).spot_rates
        else:
            # For regression methods
            if self.type_regressors == "kernel" and self.estimator is not None:
                X_train = generate_kernel(
                    self.maturities.reshape(-1, 1),
                    kernel_type=self.kernel_type,
                    **self.kernel_params_
                )
            else:
                X_train = self._get_basis_functions(self.rates_.maturities)
            y_train = (self.cashflows_.cashflow_matrix.sum(axis=1) - 1) / self.rates_.maturities
            y_train_pred = self.estimator.predict(X_train)
        
        train_diagnostics = calculate_diagnostics(y_train, y_train_pred)
        
        # Test set diagnostics if provided
        if X_test is not None and y_test is not None:
            if self.estimator is None and self.type_regressors is None:
                y_test_pred = self.predict(X_test).spot_rates
            else:
                if self.type_regressors == "kernel" and self.estimator is not None:
                    X_test_basis = generate_kernel(
                        X_test.reshape(-1, 1),
                        kernel_type=self.kernel_type,
                        **self.kernel_params_
                    )
                else:
                    X_test_basis = self._get_basis_functions(X_test)
                y_test_pred = self.estimator.predict(X_test_basis)
            test_diagnostics = calculate_diagnostics(y_test, y_test_pred)
            return train_diagnostics, test_diagnostics
        
        return train_diagnostics
    
    def _second_derivative_penalty(self, fwd_rates: np.ndarray, fwd_maturities: np.ndarray) -> float:
        """RMS of the discretized second derivative of forward rates,
        accounting for unevenly-spaced maturities."""
        n = len(fwd_rates)
        if n < 3:
            return 0.0
        h = np.diff(fwd_maturities)
        second_deriv = np.array([
            2 * ((fwd_rates[i+1] - fwd_rates[i]) / h[i] -
                (fwd_rates[i] - fwd_rates[i-1]) / h[i-1]) / (h[i-1] + h[i])
            for i in range(1, n - 1)
        ])
        return float(np.sqrt(np.mean(second_deriv ** 2)))

    def _default_maturities_plus(self, horizon: float = 20.0) -> np.ndarray:
        """Payment dates extended by `horizon` years at the same frequency."""
        u = np.asarray(self.cashflow_dates_, dtype=float)
        freq = u[0]
        ext = np.arange(u[-1] + freq, u[-1] + horizon + freq / 2, freq)
        return np.concatenate([u, ext])

    def _price_errors(self, p: np.ndarray) -> dict:
        """Price residuals C p - V and par-rate errors (bp) for discount factors p at the payment dates."""
        C = self.cashflows_.cashflow_matrix
        V = np.ones(C.shape[0])
        u = np.asarray(self.cashflow_dates_, dtype=float)
        freq = u[0]
        diff_prices = C @ p - V
        n_dates = np.rint(np.asarray(self.maturities, dtype=float) / freq).astype(int)
        annuity = np.array([freq * p[:k].sum() for k in n_dates])
        # model par rate minus quoted par rate = -(C p - V) / annuity
        par_err_bp = -diff_prices / annuity * 1e4
        return {
            "RMSE": float(np.sqrt(np.mean(diff_prices ** 2))),
            "MAE": float(np.mean(np.abs(diff_prices))),
            "price_residuals": diff_prices,
            "par_rate_errors_bp": par_err_bp,
            "max_abs_par_error_bp": float(np.max(np.abs(par_err_bp))),
        }

    def repricing_diagnostics(self, penalty: float = 1e-6,
                              maturities_plus: Optional[np.ndarray] = None) -> dict:
        """True repricing error ||V - Cp|| (not the y_linear fit residual),
        plus a curvature-penalized version for use as a hyperparameter search objective.

        Also reports how often the no-static-arbitrage projection had to change
        the curve, and, when ``exact_repricing=True``, the same diagnostics for
        the estimator's own curve (the prior) and the size of the correction.

        Parameters
        ----------
        penalty : float
            Weight of the forward-curvature term in ``penalized_RMSE``.
        maturities_plus : array, optional
            Grid used for the ``*_plus`` (interpolation + extrapolation) counts.
            Defaults to the payment dates extended by 20 years.
        """
        check_is_fitted(self)

        payment_dates = np.asarray(self.cashflow_dates_, dtype=float)
        mats_plus = (self._default_maturities_plus() if maturities_plus is None
                     else np.sort(np.asarray(maturities_plus, dtype=float)))

        curve_at_payments = self.predict(payment_dates)
        curve_plus = self.predict(mats_plus)
        p = curve_at_payments.discount_factors

        out = self._price_errors(p)

        fwd = curve_at_payments.forward_rates
        fwd_mats = payment_dates[-len(fwd):]  # length-agnostic: works whether forward_rates is len n or n-1
        curvature = self._second_derivative_penalty(fwd, fwd_mats)

        out["fwd_curvature_penalty"] = curvature
        out["penalized_RMSE"] = out["RMSE"] + penalty * curvature
        out["n_arbitrage_violations"] = curve_at_payments.n_arbitrage_violations
        out["n_arbitrage_violations_plus"] = curve_plus.n_arbitrage_violations
        raw = curve_at_payments.discount_factors_raw
        out["RMSE_raw"] = (out["RMSE"] if raw is None
                           else self._price_errors(np.maximum(raw, 1e-12))["RMSE"])

        if self.repricing_weights_ is not None:
            prior = self._predict_prior(payment_dates)
            prior_plus = self._predict_prior(mats_plus)
            pe = self._price_errors(prior.discount_factors)
            out["RMSE_prior"] = pe["RMSE"]
            out["max_abs_par_error_bp_prior"] = pe["max_abs_par_error_bp"]
            out["par_rate_errors_bp_prior"] = pe["par_rate_errors_bp"]
            out["n_arbitrage_violations_prior"] = prior.n_arbitrage_violations
            out["n_arbitrage_violations_prior_plus"] = prior_plus.n_arbitrage_violations
            # size of the correction h = p / mu - 1, in the Wilson-kernel (RKHS) norm and pointwise
            u = payment_dates
            g = self._repricing_mu_u * self.repricing_weights_
            W0 = smith_wilson_kernel(u, u, alpha=self.repricing_alpha, ufr=None)
            out["correction_norm"] = float(np.sqrt(max(g @ W0 @ g, 0.0)))
            h_plus = curve_plus.discount_factors_raw / prior_plus.discount_factors - 1.0
            out["correction_max_abs"] = float(np.max(np.abs(h_plus)))
        return out