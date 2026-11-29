"""
Fitting FCS curves with SciPy and reporting parameter uncertainties.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class FitResult:
    """Container for the outcome of one fit."""

    model_name: str
    param_names: list
    values: np.ndarray        # best-fit parameters
    errors: np.ndarray        # 1-sigma standard errors, sqrt(diag(cov))
    covariance: np.ndarray    # full covariance matrix of the parameters
    residuals: np.ndarray     # data - model
    chi2_reduced: float       # ~1 for a good fit when sigma is known

    def summary(self) -> str:
        lines = [f"Model: {self.model_name}"]
        for name, v, e in zip(self.param_names, self.values, self.errors):
            lines.append(f"  {name:>6} = {v:.4g} ± {e:.2g}")
        if np.isnan(self.chi2_reduced):
            lines.append("  reduced chi² = n/a (unweighted fit, no sigma given)")
        else:
            lines.append(f"  reduced chi² = {self.chi2_reduced:.3f}")
        return "\n".join(lines)


def fit_fcs(model, tau, G, p0, param_names, sigma=None, bounds=(-np.inf, np.inf)):
    """Fit an FCS model to data with ``scipy.optimize.curve_fit``.

    Parameters
    ----------
    model : callable
        A function f(tau, *params) from ``fcs.models``.
    tau, G : array_like
        Lag times and measured autocorrelation values.
    p0 : list
        Initial guesses. Nonlinear fits are sensitive to these; read rough
        values off the curve (G0 = plateau height, tau_D = lag time where G
        has fallen to about half of G0).
    param_names : list of str
        Labels used in the printed summary.
    sigma : array_like, optional
        Standard deviation of each data point. FCS noise is not uniform
        across lag times, so passing sigma gives a weighted fit and makes the
        reported errors meaningful.
    bounds : tuple, optional
        Lower and upper bounds, e.g. to keep tau_D and kappa positive.
    """
    tau = np.asarray(tau, dtype=float)
    G = np.asarray(G, dtype=float)

    popt, pcov = curve_fit(
        model, tau, G, p0=p0, sigma=sigma, absolute_sigma=sigma is not None,
        bounds=bounds, maxfev=20000,
    )

    residuals = G - model(tau, *popt)
    dof = len(G) - len(popt)
    # Reduced chi² is only meaningful when the true noise level is known
    chi2_red = (float(np.sum((residuals / np.asarray(sigma)) ** 2) / dof)
                if sigma is not None else float("nan"))

    return FitResult(
        model_name=model.__name__,
        param_names=list(param_names),
        values=popt,
        errors=np.sqrt(np.diag(pcov)),
        covariance=pcov,
        residuals=residuals,
        chi2_reduced=chi2_red,
    )
