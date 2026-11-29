"""
Autocorrelation models for fluorescence correlation spectroscopy (FCS).

Every model takes the lag time ``tau`` (same units as ``tau_D``, here µs)
and returns the autocorrelation G(tau).

Notation
--------
G0     : amplitude at tau -> 0. For ideal FCS, G0 = 1/N, where N is the
         mean number of molecules in the observation volume.
tau_D  : diffusion time, the typical time a molecule takes to cross the
         focal spot. tau_D = w_xy**2 / (4 D) for a diffusion coefficient D.
kappa  : structure parameter = w_z / w_xy, the ratio of the axial to the
         lateral radius of the (Gaussian) observation volume. Typically 3-8.
alpha  : anomalous exponent. alpha = 1 is normal (Brownian) diffusion;
         alpha < 1 is sub-diffusion (crowding, trapping, binding);
         alpha > 1 is super-diffusion (directed motion, flow).
"""

import numpy as np


def fcs_2d(tau, G0, tau_D):
    """Normal diffusion through a 2D (flat) observation area.

    G(tau) = G0 / (1 + tau/tau_D)
    """
    return G0 / (1.0 + tau / tau_D)


def fcs_3d(tau, G0, tau_D, kappa):
    """Normal diffusion through a 3D Gaussian observation volume.

    G(tau) = G0 / (1 + tau/tau_D) / sqrt(1 + tau / (kappa**2 * tau_D))

    The second factor accounts for molecules leaving along the optical axis.
    Because the volume is elongated (kappa > 1), that escape is slower, so the
    factor only matters at long lag times.
    """
    lateral = 1.0 / (1.0 + tau / tau_D)
    axial = 1.0 / np.sqrt(1.0 + tau / (kappa**2 * tau_D))
    return G0 * lateral * axial


def fcs_3d_anomalous(tau, G0, tau_D, kappa, alpha):
    """Anomalous diffusion through a 3D Gaussian observation volume.

    The mean-squared displacement grows as t**alpha rather than t, so tau/tau_D
    is replaced by (tau/tau_D)**alpha in both factors:

    G(tau) = G0 / (1 + (tau/tau_D)**alpha)
                / sqrt(1 + (tau/tau_D)**alpha / kappa**2)

    With alpha = 1 this reduces exactly to ``fcs_3d``.
    """
    x = (tau / tau_D) ** alpha
    return G0 / (1.0 + x) / np.sqrt(1.0 + x / kappa**2)
