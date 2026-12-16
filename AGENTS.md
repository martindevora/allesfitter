# AGENTS.md — allesfitter (alexfitter)

> Agent-facing guide for the `allesfitter` (alexfitter) project.

## Read the `docs/` folder first

The `docs/` folder says how the project is meant to be worked on. Before anything beyond a trivial edit, read what applies, and
update it in the same change when you change what it describes:

| When you... | Read |
|---|---|
| write, change, run or fix tests; decide where a check belongs; touch the CI or `release.sh` | `docs/TESTING.md`: what exists and what does not, the types of test, the stages, what a test may do, the known problems the suite records |
| explain alexfitter to a person who uses it | `docs/AGENTS_USER.md`, the guide that users copy as their `AGENTS.md` |

`docs/source/` and `docs/build/` are the Sphinx documentation of the package, and **`docs/build/` is tracked in git** (54 generated files):
do not edit it by hand.

## Before Making Changes

Always understand the user's question or command fully before writing any code. If there is any ambiguity or doubt about what to change, ask clarifying questions. Only make edits when the action is clear and unambiguous. Do not assume intent — confirm it.

## Project Intent

**allesfitter** (German for "everything-fitter") is a public, user-friendly astronomy software package for modeling photometric (light curve) and radial-velocity (RV) data using Bayesian inference. It handles multiple exoplanets, multi-star systems, star spots, stellar flares, Gaussian Processes, limb darkening, dilution, TTVs, eccentric orbits, and more. It runs nested sampling (via `dynesty`) or MCMC (via `emcee`) and produces publication-ready plots and tables.

- **Package:** `alexfitter` (installable name; source directory is `alexfitter/`)
- **Version:** the one in `setup.py` (`version = ...`): this file does not repeat it, because it went stale (it said 1.2.20 when the package was 1.2.21)
- **Used by SHERLOCK:** `sherlockpipe.fit` (`sherlockpipe/bayesian_fit/fitter.py`, `alexfitter_compat.py`, `fit_results.py`) imports `alexfitter` and reads its outputs. A change to `ns_fit`, `ns_output`, `get_ns_posterior_samples` or the files of `results/` can break it: say so in the pull request and update its documents (see the last section)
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
├── fast_model.py            # only_planets: the analytic transit model (batman) that replaces ellc for a planet around a sphere
├── config.py                # Global config initializer
├── general_output.py        # Plotting, labels, initial-guess handling
├── mcmc.py                  # MCMC fitting wrapper (emcee)
├── gp_matern32.py           # celerite's Matern-3/2 as a Kalman filter: the curve of the noise estimation, and its likelihood on the GPU
├── gpu_model.py             # gpu: the same model and the random walks of dynesty in batches on an NVIDIA GPU (cupy)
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

**Does not run in 1.2.21**: `generate_model` raises `KeyError: 'host_lambda'` (`computer.py:501`). `tests/test_docs.py` records it as an
`xfail`; the names below exist, the recipe does not work.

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
- A Fortran compiler (`gfortran`) to build `ellc>=1.9.0,<1.10` from PyPI (sdist only, installed as a dependency)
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
| `ellc` | Fortran light-curve/RV model, from PyPI (`ellc>=1.9.0,<1.10`) |
| `batman-package` | Optional (`pip install alexfitter[fast]`): the analytic transit model of the setting `only_planets` |
| `cupy` | Optional (`cupy-cuda12x[ctk]` or `cupy-cuda13x[ctk]`, according to the driver): the setting `gpu` |

## Build & Test

The suite is small and every test was run; **`docs/TESTING.md` says what it covers and what it does not**. In short:

```bash
# the fast stage, what the CI runs (needs gcc and gfortran: ellc is built from source)
python -m pip install tox && tox -e py311-gha
# every test, what the release runs
tox -e py311-local
# a file while you work: use the `pytest` script, not `python -m pytest`, so that the installed package is the one tested
pytest tests/test_lightcurves.py
# the built package in a clean environment
bash tools/verify_package.sh python
```

- `tox` installs what `setup.py` does not declare (`tools/undeclared-dependencies.txt`): the wheel imports `seaborn`, `tqdm`,
  `statsmodels`, `dynesty` (and `mcmc_fit` needs `h5py`) and declares only `ellc`. **`pip install alexfitter` alone does not give a package
  that imports.** SHERLOCK works because it declares them itself.
- `release.sh --tests` runs `py311-gha`, `py311-local` and `tools/verify_package.sh`; `tools/verify_release.sh VERSION` checks the
  published version in a clean container. `release.sh` builds its freeze (`requirements.txt`, which is a freeze and not a list of what the
  package needs) in **Python 3.10**; the tests and the CI use 3.11.
- The file `test.py` in the repo root, if it exists, is a **user script** (loads an `allesclass` instance), not a test.
- `mcmc.py` and `nested_sampling.py` create a `Pool` with no initializer (`multiprocessing.set_start_method('fork', force=True)` is
  called **at import**). Limiting the BLAS threads of the workers was measured here and did not matter (0 to 7 % of CPU time, within the
  noise); see "Pools and BLAS threads" in `docs/TESTING.md` before adding it.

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

The tutorial scripts (13 of them) `import allesfitter`, the name of the project, and the installable package is `alexfitter`: change the
import to run them. `mcmc_output` currently fails with matplotlib >= 3.8 (`tick.label`).

```bash
cd /path/to/allesfitter/tutorials/01_crash_course
python simulate_data.py
python run.py
```

### Use Case D: Use the v2 API

(Broken in 1.2.21, see "v2 Programmatic API" above.)

```python
from alexfitter.v2.classes import allesclass2

a = allesclass2()
a.init_hot_jupiter()
a.add_inst_phot('TESS')
a.add_observation('TESS', 'flux', time, flux, flux_err)
model = a.generate_model(xx=time, inst='TESS', key='flux')
```

## Documentation goes in the same pull request

**Every pull request updates the documentation that its change touches, everywhere it is written, in that same pull request.** Not
afterwards and not in a follow-up: a change merged with stale documents is a regression of the documents. It holds for every kind of
change, performance changes included: if a number, a default, a file, a mode or a limitation changed, the pages that mention it change.

| Surface | What lives there |
|---|---|
| `README.md` | what alexfitter is, installation |
| `docs/source/*.rst` (Sphinx; `docs/build/` is generated and tracked) | the documentation site |
| `docs/TESTING.md` | what the suite covers and does not, the stages, the known problems it records |
| `docs/AGENTS_USER.md` | the guide for people and agents that use the package |
| `AGENTS.md` (this file) | architecture, environment, tests, known issues |
| `CHANGELOG.md` | every change a user can see, under *Unreleased* |
| docstrings, `tutorials/` | the API and the examples |

Before you open the pull request: list what your change alters that a reader could rely on; search every surface for it (`grep -rn`);
run `pytest tests/test_docs.py` (it fails for a document that names something that does not exist); and put a `Docs` section in the
description with what you updated, or `Docs: not needed, because ...`. **The pull request that bumps the pin of `alexfitter` in SHERLOCK
updates its documents too**, and a change here that SHERLOCK shows or depends on says so in the description. Numbers in documents say
where they come from (target, machine, repetitions) and are ratios, not promises in seconds.

