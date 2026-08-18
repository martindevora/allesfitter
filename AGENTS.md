# AGENTS.md — allesfitter (alexfitter)

> Agent-facing guide for the `allesfitter` (alexfitter) project.

## Before Making Changes

Always understand the user's question or command fully before writing any code. If there is any ambiguity or doubt about what to change, ask clarifying questions. Only make edits when the action is clear and unambiguous. Do not assume intent — confirm it.

## Project Intent

**allesfitter** (German for "everything-fitter") is a public, user-friendly astronomy software package for modeling photometric (light curve) and radial-velocity (RV) data using Bayesian inference. It handles multiple exoplanets, multi-star systems, star spots, stellar flares, Gaussian Processes, limb darkening, dilution, TTVs, eccentric orbits, and more. It runs nested sampling (via `dynesty`) or MCMC (via `emcee`) and produces publication-ready plots and tables.

- **Package:** `alexfitter` (installable name; source directory is `alexfitter/`)
- **Version:** `1.2.20`
- **Authors:** Maximilian N. Günther & Tansu Daylan
- **License:** MIT
- **Citation:** Günther & Daylan 2021, ApJS, 254, 13
- **Documentation:** https://www.allesfitter.com/

**Note:** There is a naming discrepancy in the repository. The installable package is `alexfitter`, but the project name and tutorials still reference `allesfitter`.

## Architecture

```
alexfitter/
├── __init__.py              # Package init; defines allesclass & GUI()
├── basement.py              # Basement class — data/settings container
├── computer.py              # Core model computation (ellc interface, likelihoods)
├── config.py                # Global config initializer
├── general_output.py        # Plotting, labels, initial-guess handling
├── mcmc.py                  # MCMC fitting wrapper (emcee)
├── nested_sampling.py       # Nested sampling wrapper (dynesty)
├── mcmc_output.py           # MCMC post-processing
├── nested_sampling_output.py # NS post-processing
├── deriver.py               # Deriving physical parameters from fits
├── plotting.py              # Convenience plotting (fullplot, brokenplot, tessplot...)
├── observables.py           # Astrophysical calculations
├── statistics.py            # Residual tests (Anderson-Darling, ADF, Durbin-Watson...)
├── time_series.py           # Sigma-clip, slide-clip, cleaning
├── inout.py                 # CSV/JSON I/O helpers
├── lightcurves.py           # Limb-darkening translation utilities
├── spots.py                 # Star spot modeling
├── GUI.ipynb                # Jupyter notebook GUI
├── ellc/                    # Git submodule: fork of pmaxted/ellc (Fortran extension)
├── flares/                  # aflare flare model
├── priors/                  # Prior transformations & noise estimation
├── limb_darkening/          # LDC utilities
├── exoworlds_rdx/           # Light-curve & RV helper tools
├── detection/               # Transit search, injection/recovery
├── postprocessing/          # Bayes factors, violin plots, histograms
├── utils/                   # Misc utilities
├── v0/                      # Legacy / version-0 code
└── v2/                      # Newer v2 API (classes, defaults, translator, generator)
```

### Key Classes

| Class | Role |
|-------|------|
| `Basement` | Central data/settings container. Parses `params.csv`, `settings.csv`, and instrument CSVs. |
| `allesclass` | Primary user-facing API for analyzing completed fits. Loads results and exposes `plot()`, `get_posterior_median_model()`, etc. |
| `allesclass2` | Experimental v2 programmatic API for building models interactively. |
| `computer.py` | The computational engine — evaluates likelihoods via `ellc`, `aflare`, and `celerite`. |

### Execution Flow

1. User provides a working directory (`datadir`) with `params.csv`, `settings.csv`, and per-instrument data CSVs.
2. `config.init(datadir)` creates a global `BASEMENT` instance.
3. User calls `ns_fit(datadir)` or `mcmc_fit(datadir)`.
4. Results saved to `datadir/results/` (pickles, HDF5, CSV tables, PDF plots).
5. User instantiates `allesclass(datadir)` to load posteriors and plot.

## Entrypoints

No `console_scripts` in `setup.py`. The project is a **Python library** or used via the **Jupyter GUI**.

### Library Import (Primary Usage)

```python
import alexfitter  # or: import allesfitter if installed under that name

# Inspect initial guess
alexfitter.show_initial_guess('mydatadir')

# Run nested sampling fit
alexfitter.ns_fit('mydatadir')

# Generate output tables and plots
alexfitter.ns_output('mydatadir')
```

### GUI Entrypoint

```python
alexfitter.GUI()
```

Or via the bash launcher:
```bash
./launch_allesfitter
```

### v2 Programmatic API

```python
from alexfitter.v2.classes import allesclass2

a = allesclass2()
a.init_hot_jupiter()
a.add_inst_phot('TESS')
a.add_observation('TESS', 'flux', time, flux, flux_err)
model = a.generate_model(xx=time, inst='TESS', key='flux')
```

## Environment Setup

### Prerequisites

- Python `>= 3.10` (release.sh uses Python 3.10)
- `make` and a Fortran compiler (`gfortran`) to build the bundled `ellc` extension
- `conda` recommended

### Conda Environment Setup

```bash
cd /path/to/allesfitter
conda create -n allesfitter python=3.10 -y
conda activate allesfitter

# Ensure build tools are available
# (gfortran, make, gcc)

# Install in editable mode
pip install -e .
```

### Key Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations |
| `scipy` | Optimization, interpolation, statistics |
| `matplotlib`, `seaborn` | Plotting |
| `astropy` | Units, constants, time |
| `pandas` | Data handling |
| `emcee` | MCMC sampler |
| `dynesty` | Nested sampling |
| `celerite` | Gaussian Processes |
| `corner` | Corner plots |
| `wotan` | Time-series flattening |
| `brokenaxes` | Broken-axis plots |
| `ellc` | Bundled Fortran light-curve/RV model |

## Build & Test

**No formal test suite exists.** There is no `tox.ini`, `pytest` configuration, or `tests/` directory.

- The file `test.py` in the repo root is a **user script** (loads an `allesclass` instance), not a unit test.
- The only tests inside the bundled `ellc` submodule: `alexfitter/ellc/test/test_lc_rv.py`

### Validate Installation

Run one of the built-in tutorials:

```bash
cd tutorials/01_crash_course
python simulate_data.py   # creates synthetic data in allesfit/
python run.py             # runs a fit
```

Or manually in Python:
```python
import alexfitter
alexfitter.show_initial_guess('tutorials/01_crash_course/allesfit')
```

## Execution Recipes

### Use Case A: Run a Fit on Your Own Data

**Step 1: Prepare a working directory** with these files:
- `params.csv` — initial parameters, bounds, whether to fit, labels
- `settings.csv` — companions, instruments, fit settings, baseline/error choices
- `TESS.csv` (or any instrument CSV) — columns: `time, flux, flux_err` (or `time, rv, rv_err`)

**Step 2: Run the fit**

```python
import alexfitter

datadir = 'path/to/my/allesfit'

# Optional: inspect initial guess
alexfitter.show_initial_guess(datadir)

# Run nested sampling
alexfitter.ns_fit(datadir)

# Generate output tables and plots
alexfitter.ns_output(datadir)
```

**Step 3: Analyze results**

```python
alles = alexfitter.allesclass(datadir)

# Plot the fit
fig, ax = alles.plot(inst='TESS', companion='b', style='full')

# Get median model and baseline
model = alles.get_posterior_median_model('TESS', 'flux')
baseline = alles.get_posterior_median_baseline('TESS', 'flux')
```

### Use Case B: Launch the GUI

```bash
# From the repo root
./launch_allesfitter
```

Or in Python:
```python
import alexfitter
alexfitter.GUI()
```

### Use Case C: Run a Tutorial

```bash
cd /path/to/allesfitter/tutorials/01_crash_course
python simulate_data.py
python run.py
```

### Use Case D: Use the v2 API

```python
from alexfitter.v2.classes import allesclass2

a = allesclass2()
a.init_hot_jupiter()
a.add_inst_phot('TESS')
a.add_observation('TESS', 'flux', time, flux, flux_err)
model = a.generate_model(xx=time, inst='TESS', key='flux')
```
