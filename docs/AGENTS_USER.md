# Using alexfitter (a guide for people and agents; copy it as the `AGENTS.md` of your project)

alexfitter (`pip install alexfitter`, `import alexfitter`) fits photometry and radial velocities of transiting planets and binaries
with Bayesian inference: nested sampling (`dynesty`) or MCMC (`emcee`), with `ellc` computing the models. Everything below was run, on
the first tutorial (`tests/data/crash_course`: one planet, one instrument, 767 points), with Python 3.11 and alexfitter 1.2.21.

## Install, and what the package does not tell you

You need a C and a Fortran compiler (`gcc`, `gfortran`): `ellc` is built from source. The wheel declares only `ellc`, so **a plain
`pip install alexfitter` does not give a package that imports** (`ModuleNotFoundError: seaborn`). Install what it imports too:

```bash
pip install alexfitter seaborn tqdm statsmodels dynesty h5py    # h5py: mcmc_fit stores its chain with it
python -c "import alexfitter"                                  # no output: it imports
```

(SHERLOCK declares these itself, which is why `pip install sherlockpipe` is enough there.)

## The directory of a fit

A fit is a directory with three kinds of file, and every function takes the path to it:

| File | What |
|---|---|
| `params.csv` | one row per parameter: `name, value, fit (1/0), bounds (uniform lo hi), label, unit, truth` |
| `settings.csv` | the companions (`companions_phot,b`), the instruments (`inst_phot,Leonardo`), and the settings of the fit |
| `<instrument>.csv` | the data, one file per instrument: `time, flux, flux_err` (or `time, rv, rv_err`) |

Copy `tests/data/crash_course/` to start. **Results are written in `<directory>/results/`**: use a copy, not the only one you have.
The settings that decide the cost: `multiprocess,True`, `multiprocess_cores,2` (a number, or `all`), and for MCMC `mcmc_nwalkers`,
`mcmc_total_steps`, `mcmc_burn_steps`, `mcmc_thin_by`; for nested sampling `ns_nlive` and `ns_tol`.

## What to run, in this order

```python
import alexfitter

datadir = 'allesfit'                                  # the directory of the fit

alexfitter.show_initial_guess(datadir)                # 0.5 s: draws the model of the initial values; look at it before fitting

alexfitter.mcmc_fit(datadir)                          # emcee. 24 walkers x 600 steps on 97 points, 2 processes: 5 s
posterior = alexfitter.get_mcmc_posterior_samples(datadir, as_type='dic')     # {name: array of samples}

alexfitter.ns_fit(datadir)                            # dynesty. 60 live points, tolerance 2, 2 processes: 162 s
alexfitter.ns_output(datadir)                         # 10 s: ns_table.csv, ns_corner.pdf, ns_fit_b.pdf, ns_derived_table.csv, ...
posterior = alexfitter.get_ns_posterior_samples(datadir)                      # a dict as well

alles = alexfitter.allesclass(datadir)                # the results of a finished fit, for your own plots
alles.plot(inst='Leonardo', companion='b', style='full')   # 'full' draws the fit of the instrument and companion
model = alles.get_posterior_median_model('Leonardo', 'flux')
baseline = alles.get_posterior_median_baseline('Leonardo', 'flux')
```

The numbers are from this small scale and one machine; a real fit uses hundreds of live points and takes much longer. What the two
samplers recovered here (simulated truth in parentheses): radius ratio `b_rr` 0.1032 +- 0.0051 (MCMC) and 0.1053 +- 0.0042 (nested
sampling) (0.1); period 3.4011 +- 0.0017 and 3.4012 +- 0.0011 (3.4). `ns_fit` also writes `save_ns.pickle.gz` and `ns_output`
the tables and figures: the evidence is `logZ` of the nested sampling, which MCMC does not give.

## Rules for an agent

1. **Ask before a fit.** A nested-sampling fit takes minutes to days and uses every core with `multiprocess_cores,all`; confirm the
   number of live points and cores with the user. Start with `show_initial_guess`.
2. **Never fit in the only copy of the directory.** `config.init` writes `results/` into it.
3. **State the scale.** Say the number of live points or walkers and steps behind a posterior; a fit at the smallest scale is a test
   of the set-up, not a result.
4. Importing the package sets the multiprocessing start method to `fork` for the whole process (`mcmc.py`, `nested_sampling.py`).

## Known problems (1.2.21)

- **`alexfitter.mcmc_output(datadir)` fails** with matplotlib >= 3.8: `AttributeError: 'XTick' object has no attribute 'label'`
  (`mcmc_output.py:201`). Use `get_mcmc_posterior_samples` and your own plots, or the nested sampling outputs.
- **The v2 API** (`from alexfitter.v2.classes import allesclass2`) builds the objects but `generate_model` raises `KeyError: 'host_lambda'`.
- **The tutorials `import allesfitter`**, the name of the project; the package is `alexfitter`. Change the import to run them.
- The installed package carries `GUI.ipynb` (`alexfitter.GUI()` opens it with Jupyter): not exercised here.
