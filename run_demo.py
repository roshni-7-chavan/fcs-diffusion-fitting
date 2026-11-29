"""
End-to-end demo on synthetic data.

1. Simulate a noisy FCS curve from the 3D anomalous-diffusion model with
   known parameters.
2. Fit three models of increasing complexity (2D normal, 3D normal,
   3D anomalous) and compare them with residuals and reduced chi².
3. Check that the correct model recovers the true parameters within error.
4. Build a toy 2D correlation surface and compare its slices with the 1D curve.

Run from the repository root:
    python scripts/run_demo.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcs.models import fcs_2d, fcs_3d, fcs_3d_anomalous   # noqa: E402
from fcs.fitting import fit_fcs                             # noqa: E402
from fcs.synthetic import lag_times, simulate_1d, simulate_2d  # noqa: E402
from fcs.plotting import plot_fit, plot_surface, plot_slices  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. simulate
TRUE = {"G0": 0.5, "tau_D": 150.0, "kappa": 5.0, "alpha": 0.8}
tau = lag_times(1.0, 1e6, 120)                      # 1 µs to 1 s
G, sigma, G_true = simulate_1d(tau, **TRUE, seed=0)

# ---------------------------------------------------------------- 2. fit
pos = np.inf
fits = [
    fit_fcs(fcs_2d, tau, G, p0=[0.5, 200], param_names=["G0", "tau_D"],
            sigma=sigma, bounds=([0, 0], [pos, pos])),
    fit_fcs(fcs_3d, tau, G, p0=[0.5, 200, 5], param_names=["G0", "tau_D", "kappa"],
            sigma=sigma, bounds=([0, 0, 1], [pos, pos, 50])),
    fit_fcs(fcs_3d_anomalous, tau, G, p0=[0.5, 200, 5, 1.0],
            param_names=["G0", "tau_D", "kappa", "alpha"],
            sigma=sigma, bounds=([0, 0, 1, 0.1], [pos, pos, 50, 2.0])),
]
models = [fcs_2d, fcs_3d, fcs_3d_anomalous]
curves = [m(tau, *f.values) for m, f in zip(models, fits)]

for f in fits:
    print(f.summary(), "\n")

# ---------------------------------------------------------------- 3. validate
best = fits[-1]
print("Parameter recovery (3D anomalous model):")
print(f"  {'param':>6} {'true':>8} {'fitted':>10} {'error':>8} {'|dev|/err':>10}")
for name, v, e in zip(best.param_names, best.values, best.errors):
    t = TRUE[name]
    print(f"  {name:>6} {t:>8.4g} {v:>10.4g} {e:>8.2g} {abs(v - t) / e:>10.2f}")

plot_fit(tau, G, sigma, fits, curves, filename=FIG / "fit_comparison.png")

# ---------------------------------------------------------------- 4. 2D surface
G2d = simulate_2d(tau, G0=0.5, tau_D0=150.0, kappa=5.0, alpha=0.8)
plot_surface(tau, G2d, filename=FIG / "surface_2d.png")
# 1D reference: the noiseless curve at the same base parameters
plot_slices(tau, G_true, G2d, step=4, filename=FIG / "slices_2d.png")

print(f"\nFigures saved to {FIG}")
