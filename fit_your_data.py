"""
Fit your own 1D FCS curve.

Input: a two-column, tab- or space-separated text file with
    lag time (µs)    G(tau)

Usage, from the repository root:
    python scripts/fit_your_data.py data/my_curve.txt

The script fits all three models without per-point weights (most exported
correlation files carry no error column), prints the parameters with standard
errors, and saves figures/my_fit.png.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcs.models import fcs_2d, fcs_3d, fcs_3d_anomalous   # noqa: E402
from fcs.fitting import fit_fcs                             # noqa: E402
from fcs.plotting import plot_fit                           # noqa: E402

if len(sys.argv) != 2:
    sys.exit("usage: python scripts/fit_your_data.py <data_file>")

tau, G = np.loadtxt(sys.argv[1], unpack=True)

# Rough starting values read off the curve itself
G0_guess = float(np.median(G[:5]))
half = np.argmin(np.abs(G - G0_guess / 2))
tau_D_guess = float(tau[half])

pos = np.inf
fits = [
    fit_fcs(fcs_2d, tau, G, p0=[G0_guess, tau_D_guess], param_names=["G0", "tau_D"],
            bounds=([0, 0], [pos, pos])),
    fit_fcs(fcs_3d, tau, G, p0=[G0_guess, tau_D_guess, 5],
            param_names=["G0", "tau_D", "kappa"], bounds=([0, 0, 1], [pos, pos, 50])),
    fit_fcs(fcs_3d_anomalous, tau, G, p0=[G0_guess, tau_D_guess, 5, 1.0],
            param_names=["G0", "tau_D", "kappa", "alpha"],
            bounds=([0, 0, 1, 0.1], [pos, pos, 50, 2.0])),
]
models = [fcs_2d, fcs_3d, fcs_3d_anomalous]
for f in fits:
    print(f.summary(), "\n")

# Without known sigma, use the residual scatter of the best model to scale the plot
sigma = np.full_like(G, np.std(fits[-1].residuals))
curves = [m(tau, *f.values) for m, f in zip(models, fits)]
(ROOT / "figures").mkdir(exist_ok=True)
plot_fit(tau, G, sigma, fits, curves, filename=ROOT / "figures" / "my_fit.png")
print("Saved figures/my_fit.png")
