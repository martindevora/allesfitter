# Changelog

## Unreleased

This file did not exist: the history of the package is in the git log and in the tags (`1.2.21` is the last). It starts here, with
what this change set does.

### Added

- **`only_planets,True`** (setting, default `False`): the transit of a planet around a spherical star is computed with `batman`
  (`alexfitter/fast_model.py`) instead of `ellc`. `ellc` costs microseconds per point whatever the system, and in a nested-sampling
  fit of SHERLOCK's kind it was 85-94 % of the time. It reproduces `ellc` for the transit with no, linear or quadratic limb darkening,
  the occultation of the planet (`sbratio`), eccentric orbits and the exposure integration (same trapezoid rule), and refuses at the
  start, with every reason, a fit that needs what it does not do (phase curves, flares, TTVs, other shapes and limb-darkening laws,
  spots, heating). `batman-package` is optional: `pip install alexfitter[fast]`. 37 tests in `tests/test_fast_model.py`.
- A test suite (`tests/`: 101 tests in ~10 s for the pull request, 102 with the nested-sampling fit of ~170 s for the release, plus 2 expected failures that record known problems) with its strategy in `docs/TESTING.md`: unit, integration, e2e (an MCMC fit of the first
  tutorial at the smallest scale), smoke and one regression test; `pytest.ini`, `tests/conftest.py` and `tox.ini` with the stages
  `py311-gha` and `py311-local`.
- `.github/workflows/tests.yml`: the pull request and the merge run the `gha` stage and a `package` job that builds the wheel,
  installs it in a clean environment and runs the model of the crash course with it. Before, the only workflow published to PyPI.
- `tools/verify_package.sh`, `tools/verify_release.sh VERSION` (published version, clean container) and `tools/check_installed.py`.
- `release.sh --tests` runs the stages and verifies the package (it used to refuse: "no configured tox test command").
- `docs/TESTING.md`, `docs/AGENTS_USER.md` (guide for people and agents that use the package), a pull request template with a `Docs` section.

- **`gpu,True`** (setting, default `False`): `ns_fit` on an NVIDIA GPU (`alexfitter/gpu_model.py`), for the fits of `only_planets,True` with
  every baseline and stellar variability except `hybrid_GP` and `hybrid_spline` with a smoothing value. A SHERLOCK fit (TIC 224298134: 3447 points, 11 parameters,
  Gaussian process, secondary eclipse), RTX 5060 Ti against 7 cores of a busy machine: 24 s against 166-182 s with walks of ~32 steps,
  59 s against 416 s with 100. Parameters within 0.13 of their error in the fits compared with one solution; on a posterior with several
  narrow ones (the same curve with `hybrid_spline`), the evidence of three runs was 14941.4 to 14941.9, and 14941.4 and 14941.6 on the CPU.
- **The noise estimation runs on the GPU with `gpu,True`** (`estimate_noise`, `estimate_noise_out_of_transit`; `alexfitter/gp_matern32.py`).
  The likelihood of celerite goes from one point to the next, which a GPU does slowly; here the light curve is cut in blocks that are
  filtered at the same time and joined exactly. The sampler, its settings and its chains are the ones of the CPU.
- **`ns_walks`** (setting): steps of every random walk of the nested sampling. Empty keeps dynesty's default on the CPU; 100 on the GPU.

### Fixed

- `release.sh --tests` failed before running a test: tox-conda created its environments with the default channels of Anaconda, which
  refuse `conda create` until their terms of service are accepted. `tox.ini` now asks for `conda-forge` only (as watson does) and
  `release.sh` installs tox-conda. The script had never been run with `--tests` since it was changed to run the stages.

- The curve of the noise estimation (`*_mcmc_gp.csv`, `*_mcmc_ydetr.csv`) had `nan` at some points (134 of 73,083 in a TESS curve), because
  `celerite.GP.predict` gives them. It has none now.

### Performance

- **The curve of the noise estimation and its error** take 0.2 s instead of 4.4 minutes (73,083 points), on the CPU and for every fit: a
  Kalman smoother instead of one system per point. Same numbers as celerite (1e-6 of the error or better). With `gpu,True` the whole
  estimation on that curve (53,000 points out of transit) goes from 12-13 minutes with 7 cores of a busy machine to 66 s with an RTX 5060 Ti.

- **The host density of the stellar-density prior is computed without astropy units** (`observables.calc_rho_host`). It runs in every
  likelihood call of a fit with `params_star.csv` (SHERLOCK's fits), and with units it cost ~4 ms per call, more than the transit model of
  an `only_planets` fit. The number is the same (relative 1e-12, tests/test_density.py). `calc_rho`, used with an RV amplitude in a joint
  transit and RV fit, still uses units.
- The guards of the likelihood use numpy reductions (`np.isfinite(model).all()`) instead of Python's `any()` over the array: the same -inf
  for a NaN or an infinity (tests/test_lnlike_guards.py), without a Python loop over the points.
- Measured on the directory of a real SHERLOCK fit (TOI 237.01: 2534 points, Gaussian-process baseline, host-density prior, secondary
  eclipse), per likelihood call, one core: 1.2.22 with `ellc` 18.6 ms; 1.2.22 with `only_planets,True` 4.2 ms; this version with
  `only_planets,True` 0.19 ms, with the same log-likelihood to the last digit. With `ellc` it is 14.3 ms (the density alone). What is left per call is
  mostly the Gaussian process (celerite) and the transit model.

### Known problems, found by the suite and not fixed

- `setup.py` declares only `ellc`: `import alexfitter` after `pip install alexfitter` fails (`seaborn`, `tqdm`, `statsmodels`, `dynesty`;
  `mcmc_fit` also needs `h5py`). Recorded as an `xfail`; the list is in `tools/undeclared-dependencies.txt`.
- `hybrid_spline` is never a spline: its smoothing factor is the sum of the weights (~ the number of points), which suits residuals in units
  of their error, and the residuals are in relative flux. FITPACK accepts its first try, one cubic polynomial for the whole curve, whatever
  the variability (checked up to 10 %). The GPU reproduces it as it is.
- `hybrid_GP` is in neither list of baselines of `calculate_lnlike_total`: the log-likelihood of the photometry is 0 for every parameter.
- `gp_decor` scales the errors twice before it draws its curve (`yyerr` is already the fitted one when `call_gp` scales it again). It only
  matters if the fitted error is far from the standard deviation of the data, and not for the values of `summary_phot.csv`.
- `ns_bound,multi` can end in a segmentation fault inside `scipy.cluster.vq.kmeans2` (called by dynesty), on the CPU and on the GPU. Seen
  with a real curve whose correlated noise was fitted with a polynomial; `ns_bound,single` avoids it.
- `mcmc_output` fails with matplotlib >= 3.8 (`tick.label`); the v2 API fails (`KeyError: 'host_lambda'`); the tutorials import
  `allesfitter` and the package is `alexfitter`; `MANIFEST.in` names a logo that does not exist; importing the package forces the
  `fork` start method. See "Known problems" in `docs/TESTING.md`.

### Changed

- `AGENTS.md` said the version was 1.2.20 (it is 1.2.21), that there are no tests, and described the v2 API as working.
