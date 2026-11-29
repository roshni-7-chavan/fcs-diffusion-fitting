"""
Synthetic FCS data with known "true" parameters.

Fitting simulated data first, before real measurements, checks that the
fitting procedure can recover parameters it was given. If it cannot do that,
its results on real data cannot be trusted either.
"""

import numpy as np

from .models import fcs_3d_anomalous


def lag_times(t_min=1.0, t_max=1e6, n=120):
    """Logarithmically spaced lag times (µs), as produced by a hardware correlator."""
    return np.logspace(np.log10(t_min), np.log10(t_max), n)


def noise_profile(tau, G0, base=0.01):
    """Approximate FCS noise level for each lag time.

    Short lags have few photon pairs per channel; long lags are averaged over
    few independent events. Both ends are therefore noisier than the middle.
    This simple U-shaped profile mimics that behaviour.
    """
    log_tau = np.log10(tau)
    centre = 0.5 * (log_tau.min() + log_tau.max())
    half_span = 0.5 * (log_tau.max() - log_tau.min())
    shape = 1.0 + 2.0 * ((log_tau - centre) / half_span) ** 2
    return base * G0 * shape


def simulate_1d(tau, G0=0.5, tau_D=150.0, kappa=5.0, alpha=0.8, seed=0):
    """Noisy 1D autocorrelation curve from the 3D anomalous model.

    Returns (G_noisy, sigma, G_true).
    """
    rng = np.random.default_rng(seed)
    G_true = fcs_3d_anomalous(tau, G0, tau_D, kappa, alpha)
    sigma = noise_profile(tau, G0)
    return G_true + rng.normal(0.0, sigma), sigma, G_true


def simulate_2d(tau, G0=0.5, tau_D0=150.0, kappa=5.0, alpha=0.8,
                tau_ref=1e4, beta=0.3, noise=0.01, seed=1):
    """Toy 2D correlation surface G(tau1, tau2).

    For illustration only. Each row is a 1D curve in tau1 whose diffusion
    time grows with tau2:

        tau_D(tau2) = tau_D0 * (1 + tau2 / tau_ref) ** beta

    so the decay shifts to longer tau1 as tau2 increases. That mimics the
    qualitative effect seen in real 2D FCS data on heterogeneous samples.
    It is not a physical model of 2D FCS.

    Returns G with shape (len(tau), len(tau)); G[i, j] = G(tau1=tau[j], tau2=tau[i]).
    """
    rng = np.random.default_rng(seed)
    tau1 = tau[np.newaxis, :]
    tau2 = tau[:, np.newaxis]
    tau_D = tau_D0 * (1.0 + tau2 / tau_ref) ** beta
    G = fcs_3d_anomalous(tau1, G0, tau_D, kappa, alpha)
    return G + rng.normal(0.0, noise * G0, size=G.shape)
