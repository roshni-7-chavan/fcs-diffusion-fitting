# FCS Diffusion Fitting

Python tools for fitting **fluorescence correlation spectroscopy (FCS)** autocorrelation curves with normal and anomalous diffusion models, quantifying parameter uncertainty, and visualizing **2D correlation surfaces** to detect timescales that a single 1D curve hides.

The models are validated on synthetic data with known parameters before being applied to real measurements.

![Model comparison](figures/fit_comparison.png)

---

## Background

In FCS, a laser is focused to a tiny volume (~1 fL) and the fluorescence from molecules diffusing in and out is recorded. The **autocorrelation** of the intensity fluctuations,

$$G(\tau) = \frac{\langle \delta F(t)\,\delta F(t+\tau)\rangle}{\langle F \rangle^2},$$

decays on the timescale it takes a molecule to cross the focal spot. Fitting $G(\tau)$ with a diffusion model gives the number of molecules in the volume and how fast they move.

## Models

| Model | Equation | Free parameters |
|---|---|---|
| `fcs_2d` – normal diffusion, 2D | $G_0\,(1+\tau/\tau_D)^{-1}$ | $G_0,\ \tau_D$ |
| `fcs_3d` – normal diffusion, 3D Gaussian volume | $G_0\,(1+\tau/\tau_D)^{-1}\,(1+\tau/\kappa^2\tau_D)^{-1/2}$ | $G_0,\ \tau_D,\ \kappa$ |
| `fcs_3d_anomalous` – anomalous diffusion, 3D | $G_0\,\big(1+(\tau/\tau_D)^{\alpha}\big)^{-1}\big(1+(\tau/\tau_D)^{\alpha}/\kappa^2\big)^{-1/2}$ | $G_0,\ \tau_D,\ \kappa,\ \alpha$ |

- $G_0 = 1/N$, the inverse mean number of molecules in the observation volume
- $\tau_D = w_{xy}^2/4D$, the lateral diffusion time
- $\kappa = w_z/w_{xy}$, the structure parameter (axial / lateral size of the focus)
- $\alpha$, the anomalous exponent: $\alpha = 1$ normal diffusion, $\alpha < 1$ sub-diffusion (crowding, trapping, binding), $\alpha > 1$ super-diffusion

## Results on synthetic data

A curve was simulated from the anomalous 3D model ($G_0 = 0.5$, $\tau_D = 150$ µs, $\kappa = 5$, $\alpha = 0.8$) with lag-time-dependent noise, then fitted with all three models (`scripts/run_demo.py`).

| Model | Reduced χ² | Residuals |
|---|---|---|
| `fcs_2d` | 2.39 | systematic S-shaped pattern |
| `fcs_3d` | 2.42 | same pattern; κ runs to its upper bound, so the model collapses to 2D |
| `fcs_3d_anomalous` | **0.91** | random scatter within ±2σ |

Parameter recovery with the correct model:

| Parameter | True | Fitted ± 1σ | Deviation / σ |
|---|---|---|---|
| $G_0$ | 0.5 | 0.496 ± 0.004 | 0.97 |
| $\tau_D$ (µs) | 150 | 157 ± 6 | 1.14 |
| $\kappa$ | 5 | 5.1 ± 2.2 | 0.04 |
| $\alpha$ | 0.8 | 0.807 ± 0.026 | 0.28 |

All parameters are recovered within about 1σ.

**What this shows**

1. **Residuals, not only χ², pick the model.** A normal-diffusion fit to sub-diffusive data looks acceptable on a log plot, but its residuals show a clear structured pattern, while the anomalous fit leaves random noise.
2. **A model that cannot describe the data can push a parameter to an unphysical limit.** The 3D normal model drives κ to its bound because a flatter decay is the only way it can mimic sub-diffusion.
3. **κ is weakly constrained** (±2.2, about 40 %). The axial term affects the curve only at long lag times, where it is small. In practice κ is usually fixed from a calibration measurement with a dye of known diffusion coefficient.

## 2D correlation analysis

A 1D curve averages over the whole measurement. A 2D correlation $G(\tau_1, \tau_2)$ instead shows how the decay along $\tau_1$ changes with a second time $\tau_2$, which reveals heterogeneity and slow processes.

| 2D surface | Normalized slices vs 1D curve |
|---|---|
| ![surface](figures/surface_2d.png) | ![slices](figures/slices_2d.png) |

Each slice is normalized to its first point, so only the decay *shape* is compared. In a homogeneous sample all slices would lie on the 1D curve. Here they drift to longer $\tau_1$ as $\tau_2$ grows, meaning the effective diffusion time increases.

> **Note:** the surface in this demo comes from a simple toy model (`synthetic.simulate_2d`), where $\tau_D$ grows with $\tau_2$. It illustrates the analysis and plots; it is not a physical model of 2D FCS.

**Planned next step:** fit the full 2D surface directly, with residual maps and parameter uncertainties, instead of comparing slices by eye.

## Repository structure

```
fcs-diffusion-fitting/
├── src/fcs/
│   ├── models.py       # 2D, 3D and anomalous 3D diffusion models
│   ├── fitting.py      # weighted curve_fit wrapper with errors and reduced χ²
│   ├── synthetic.py    # simulated curves and a toy 2D surface
│   └── plotting.py     # fit + residuals, 2D surface, slice plots
├── scripts/
│   ├── run_demo.py         # full synthetic-data validation
│   └── fit_your_data.py    # fit a two-column data file
├── data/                   # your own curves go here (git-ignored)
├── figures/
└── requirements.txt
```

## Usage

```bash
git clone https://github.com/<your-username>/fcs-diffusion-fitting.git
cd fcs-diffusion-fitting
pip install -r requirements.txt

python scripts/run_demo.py                        # synthetic validation, writes figures/
python scripts/fit_your_data.py data/my_curve.txt # fit your own curve
```

Input files for `fit_your_data.py` have two columns: lag time (µs) and $G(\tau)$.

## Context

Built during a winter research project at IISER Bhopal (December 2025) on the photophysics of perovskite energy materials, where FCS curves and 2D correlation surfaces were analyzed in Python. This repository is a cleaned-up, self-contained version of that analysis. It uses only synthetic data, so no unpublished measurements are included.

## License

MIT
