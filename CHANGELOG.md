# Changelog

## Unreleased

This file did not exist: the history of the package is in the git log and in the tags (`1.2.21` is the last). It starts here, with
what this change set does.

### Added

- A test suite (`tests/`: 51 tests in ~10 s for the pull request, 52 with the nested-sampling fit of ~170 s for the release, plus 2 expected failures that record known problems) with its strategy in `docs/TESTING.md`: unit, integration, e2e (an MCMC fit of the first
  tutorial at the smallest scale), smoke and one regression test; `pytest.ini`, `tests/conftest.py` and `tox.ini` with the stages
  `py311-gha` and `py311-local`.
- `.github/workflows/tests.yml`: the pull request and the merge run the `gha` stage and a `package` job that builds the wheel,
  installs it in a clean environment and runs the model of the crash course with it. Before, the only workflow published to PyPI.
- `tools/verify_package.sh`, `tools/verify_release.sh VERSION` (published version, clean container) and `tools/check_installed.py`.
- `release.sh --tests` runs the stages and verifies the package (it used to refuse: "no configured tox test command").
- `docs/TESTING.md`, `docs/AGENTS_USER.md` (guide for people and agents that use the package), a pull request template with a `Docs` section.

### Known problems, found by the suite and not fixed

- `setup.py` declares only `ellc`: `import alexfitter` after `pip install alexfitter` fails (`seaborn`, `tqdm`, `statsmodels`, `dynesty`;
  `mcmc_fit` also needs `h5py`). Recorded as an `xfail`; the list is in `tools/undeclared-dependencies.txt`.
- `mcmc_output` fails with matplotlib >= 3.8 (`tick.label`); the v2 API fails (`KeyError: 'host_lambda'`); the tutorials import
  `allesfitter` and the package is `alexfitter`; `MANIFEST.in` names a logo that does not exist; importing the package forces the
  `fork` start method. See "Known problems" in `docs/TESTING.md`.

### Changed

- `AGENTS.md` said the version was 1.2.20 (it is 1.2.21), that there are no tests, and described the v2 API as working.
