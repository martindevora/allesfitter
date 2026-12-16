# Testing alexfitter

How the tests are organised, when each kind runs in the life of a change and of a release, what a test may and may not do, and
what does **not** exist yet. The commands are in the "Build & Test" section of `AGENTS.md`; this page is the reasoning. It follows
the strategy of SHERLOCK (`docs/TESTING.md` there), reduced to what is true of this package.

## What exists, and what does not

Until this page was written the package had **no tests at all**: no `tox.ini`, no pytest configuration, and a continuous integration
that only published. The suite that exists now is small on purpose and every test was run:

| File | Type | What it checks |
|---|---|---|
| `test_lightcurves.py`, `test_time_series.py`, `test_inout.py` | unit | the pure functions: limb darkening spaces (round trip, and that every point of the Kipping space is physical), orbit geometry, cleaning, clipping, binning, masks, csv and json |
| `test_config_and_model.py` | integration | the crash course directory is parsed (9 free parameters, 97 points); the model computed with `ellc` is deterministic, flat out of the transit, centred on the ephemeris, and its depth scales as `rr**2`; `update_params` does not touch what was read |
| `test_config_and_model.py::..._validated_one` | regression | the depth of the first tutorial: 1.3024 % (rr 0.1, `q1 = q2 = 0.5`) with `ellc` 1.9.1, tolerance 5e-5 |
| `test_fast_model.py` | integration | `only_planets,True` (batman instead of ellc): the transit, the limb-darkening laws it accepts, the occultation of the planet with `sbratio`, eccentric orbits and the exposure integration are compared with `ellc` (finest grid) on grids of radius, impact parameter, `sbratio`, `f_c`/`f_s` and `n_int`, with a tolerance of 1e-3 of the transit depth; the cache of models; and that every fit the analytic model cannot reproduce is refused with its reason. Needs `batman-package` (the tests are skipped without it; `tox.ini` installs it). Mutation-checked: breaking the convention of the argument of periastron, the exposure rule or the planet's light makes 3 to 8 of them fail |
| `test_gpu_model.py` | integration | `gpu,True`: the log-likelihood of the GPU against the CPU's on vectors of the prior for every baseline, limb-darkening law and prior that it accepts, two planets, the occultation, dilution and long exposures; the settings that are refused; and the batched random walks on a Gaussian of known evidence. two instruments with uneven errors, with each family of baseline and with a Gaussian process of stellar variability common to both; a `hybrid_spline` that needs knots, which goes to the CPU. The tests that run the kernels need an NVIDIA GPU and `cupy` and are **skipped in the CI**: run the file on a machine with a GPU before a release that touches the model, the priors or the baselines |
| `test_gp_matern32.py` | integration | the noise estimation: the curve and its variance of the Kalman smoother against the dense algebra of the kernel (a gap, a masked transit, uneven errors); on the GPU, the likelihood in blocks against celerite's and, with the same random numbers, the same chain and the same noise as on the CPU. The GPU tests are **skipped in the CI**, like those of `test_gpu_model.py`: run both files before a release |
| `test_density.py` | unit, perf | `calc_rho_host` gives the number of the computation with astropy units (random periods, radii and densities, relative 1e-12) and costs less than a fiftieth of it (a ratio measured in the same process, not seconds) |
| `test_lnlike_guards.py` | integration | the likelihood is -inf for a model with a NaN or an infinity and for a NaN in the data (the guards are numpy reductions; the same tests pass on the Python `any()` they replaced) |
| `test_statistics.py` | integration | white noise passes the four residual tests and a random walk fails them |
| `test_outputs.py` | integration | `show_initial_guess` writes its figures |
| `test_fit_e2e.py` | e2e | `mcmc_fit` on the crash course at the smallest scale (24 walkers, 600 steps, ~6 s) recovers the simulated planet: radius ratio within 3 sigma, period within 4 sigma, epoch within 4 sigma |
| `test_fit_ns_slow.py` | e2e, **slow** | `ns_fit` + `ns_output` + `allesclass` on the crash course (60 live points, ~160 s): the planet is recovered within 4 sigma and the outputs are written. Runs in `py311-local` (the release), not in the pull request |
| `test_package.py` | smoke | the installed package imports, has its public names, its version is the one of `setup.py`, it carries `GUI.ipynb` and the logo, and what it needs to import is installed |
| `test_docs.py` | smoke | every `alexfitter.<name>` and `from alexfitter... import` of the documents exists |

What does **not** exist:

- **A regression test of the evidence of a nested-sampling fit** (see "Open items"): `test_fit_ns_slow.py` checks recovery and outputs only.
- **A test of the plotting and output functions beyond `show_initial_guess`**: `mcmc_output` does not run today (below).
- **Tests of the Gaussian-process, RV, TTV, flare, spot and detection modules.** They are not exercised by the tutorial that the
  suite uses.
- **Coverage.** Nobody measured it.

## The two axes

Every test has a **type**, which says what it checks and decides *when* it runs, and it may have **conditions**, which say what it
needs and decide *where* it can run.

| Type (marker) | What it checks | Offline | Example |
|---|---|---|---|
| `unit` (the default) | One function with its inputs made by the test | yes | the limb darkening round trip |
| `integration` | Several modules together on the stored crash course, through their Python interfaces | yes | `config.init` + `calculate_model` |
| `e2e` | A fit from the entrypoint to the end | yes | `mcmc_fit` on the crash course |
| `smoke` | That what the package and the documents promise exists | yes | the package imports, the documented names exist |
| `regression` | A result validated once that must not change without a decision | yes | the depth of the initial guess |
| `perf` | Time and scaling | yes | none yet |

| Condition (marker) | Meaning |
|---|---|
| `network` | Needs a remote service. **Nothing in the package talks to one**, so the marker is declared and unused, and there is no module that classifies service errors |
| `slow` | More than about a minute. Keeps a test out of the fast gates, never out of the release |

A test with no type marker is a `unit` (`tests/conftest.py` adds it).

## The life of a change

| Stage | Runs | Where | Blocks |
|---|---|---|---|
| **While developing** | the tests of what you touch, `pytest tests/test_lightcurves.py` | your machine | nothing |
| **Pull request and merge** | `py311-gha` (offline, not slow, sockets closed: 101 tests in ~10 s, under a minute with the environment) and the `package` job (`tools/verify_package.sh`) | GitHub Actions | the merge |
| **Release** (`release.sh --tests`) | `py311-gha` and `py311-local` (every test, including the nested-sampling fit of ~160 s), then `tools/verify_package.sh` on the built package | the machine of the release | the release |
| **After the release** | `tools/verify_release.sh VERSION`: the published version installed from PyPI in a clean container | any machine with Docker | the announcement |

There is no nightly stage: nothing depends on the world, so nothing can change under the package without a commit.

## What the tests may and may not do

- Work on a **copy** of `tests/data/crash_course` in a temporary directory (the `crash_course` fixture). `config.init` writes a
  `results/` directory inside the directory it is given, and every test starts in its own empty directory.
- Be deterministic: seeded random numbers (`np.random.seed` for `emcee`), no wall-clock thresholds.
- **Never assert a number of seconds.** It is a statement about the machine that runs the test.
- Test the installed package: `tox` installs the built package and runs the `pytest` script, which does not put the repository on the
  path, so a test cannot pass by importing the checkout (`python -m pytest` does put it: do not use it to judge the package).
- Ask of the sampler only what a user would: that it recovers what was simulated, with a statistical criterion, not a number.

## Known problems that the suite records

They were found while writing it and are **not fixed here** (the pull request changes no production code):

1. **`setup.py` declares only `ellc`.** `pip install alexfitter` and `import alexfitter` fails with `ModuleNotFoundError: seaborn`; then
   `tqdm`, `statsmodels`, `dynesty`; `mcmc_fit` also needs `h5py`. SHERLOCK works because it declares them itself. `tools/undeclared-dependencies.txt`
   lists them, `tox.ini` and `tools/verify_package.sh` install them, and `test_the_wheel_declares_what_the_package_imports` is an
   `xfail(strict=True)`: when `install_requires` is completed it passes, the strict xfail fails, and someone removes the workaround.
2. **`mcmc_output` fails with matplotlib >= 3.8**: `AttributeError: 'XTick' object has no attribute 'label'` (`mcmc_output.py:201`, `tick.label`
   was removed; the `requirements.txt` of the project pins matplotlib 3.10.9).
3. **The v2 API of `AGENTS.md` fails**: `allesclass2.generate_model` raises `KeyError: 'host_lambda'` (`computer.py:501`).
4. **The tutorials import `allesfitter`**, the name of the project, and the package is `alexfitter`: 13 scripts do not run as they are.
5. `MANIFEST.in` includes `alexfitter/LOGO_circ.png`, which does not exist (the logo is `_static/_logos/logo_circ.png`, which is packaged).
6. `mcmc.py` and `nested_sampling.py` call `multiprocessing.set_start_method('fork', force=True)` **at import**: importing the package
   changes the start method of the whole process.

## Pools and BLAS threads

`mcmc.py` and `nested_sampling.py` create a `Pool` with no initializer. The likelihood is `ellc` (Fortran) and elementwise numpy, with no
linear algebra, so the BLAS threads should not matter. Measured on the crash course (24 walkers, 600 steps, 2 processes on one physical
core, 3 repetitions each): BLAS threads free 7.28 / 7.13 / 7.65 s, limited to one 6.80 / 6.86 / 7.76 s; CPU time 10.0 / 10.0 / 10.7 s
against 9.3 / 9.4 / 10.7 s: 0 to 7 %, within the noise. The SHERLOCK rule (one BLAS thread per worker, and a test that fails for a `Pool`
without the initializer) is **not** applied here for lack of evidence. Revisit it if a model with Gaussian processes shows linear algebra
in a profile.

## Where things live

- `tests/`: the suite, with `conftest.py` (the rules above) and `tests/data/crash_course/` (the first tutorial: 60 KB).
- `pytest.ini` the markers, `tox.ini` the stages, `.github/workflows/tests.yml` the CI.
- `tools/verify_package.sh`: builds the wheel, installs it in a clean environment and checks it (CI job `package`, and a step of
  `release.sh --tests`). `tools/verify_release.sh VERSION`: the same for the published version, from PyPI, in a clean container.
  `tools/check_installed.py` is what both run in the installed environment.

## Open items

- A regression test of `ns_fit` with a tolerance on `logZ` and the posterior medians. `test_fit_ns_slow.py` runs `ns_fit`, `ns_output` and
  `allesclass` at the smallest scale (60 live points, tolerance 2: **162 s** with 2 processes, once) and checks that the simulated planet is
  recovered and the outputs are written, but not the evidence: a number to pin needs repetitions to know its scatter.
- Complete `install_requires` and delete `tools/undeclared-dependencies.txt` (problem 1).
- A test per module that the tutorial does not exercise (GPs, RVs, TTVs, flares), each with a small stored dataset.
- Replace `tick.label.set_fontsize` so that `mcmc_output` runs (problem 2), and add it to `test_outputs.py`.
