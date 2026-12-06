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
- A test suite (`tests/`: 88 tests in ~10 s for the pull request, 89 with the nested-sampling fit of ~170 s for the release, plus 2 expected failures that record known problems) with its strategy in `docs/TESTING.md`: unit, integration, e2e (an MCMC fit of the first
  tutorial at the smallest scale), smoke and one regression test; `pytest.ini`, `tests/conftest.py` and `tox.ini` with the stages
  `py311-gha` and `py311-local`.
- `.github/workflows/tests.yml`: the pull request and the merge run the `gha` stage and a `package` job that builds the wheel,
  installs it in a clean environment and runs the model of the crash course with it. Before, the only workflow published to PyPI.
- `tools/verify_package.sh`, `tools/verify_release.sh VERSION` (published version, clean container) and `tools/check_installed.py`.
- `release.sh --tests` runs the stages and verifies the package (it used to refuse: "no configured tox test command").
- `docs/TESTING.md`, `docs/AGENTS_USER.md` (guide for people and agents that use the package), a pull request template with a `Docs` section.

### Fixed

- `release.sh --tests` failed before running a test: tox-conda created its environments with the default channels of Anaconda, which
  refuse `conda create` until their terms of service are accepted. `tox.ini` now asks for `conda-forge` only (as watson does) and
  `release.sh` installs tox-conda. The script had never been run with `--tests` since it was changed to run the stages.

### Known problems, found by the suite and not fixed

- `setup.py` declares only `ellc`: `import alexfitter` after `pip install alexfitter` fails (`seaborn`, `tqdm`, `statsmodels`, `dynesty`;
  `mcmc_fit` also needs `h5py`). Recorded as an `xfail`; the list is in `tools/undeclared-dependencies.txt`.
- `mcmc_output` fails with matplotlib >= 3.8 (`tick.label`); the v2 API fails (`KeyError: 'host_lambda'`); the tutorials import
  `allesfitter` and the package is `alexfitter`; `MANIFEST.in` names a logo that does not exist; importing the package forces the
  `fork` start method. See "Known problems" in `docs/TESTING.md`.

### Changed

- `AGENTS.md` said the version was 1.2.20 (it is 1.2.21), that there are no tests, and described the v2 API as working.
