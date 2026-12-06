"""
A fit from the entrypoint to the end, on the first tutorial and at the smallest scale that still fits: 24 walkers, 600 steps, 97
points, two processes. It takes ~6 s. What is checked is that the sampler recovers what was simulated (the truth is the last
column of tests/data/crash_course/params.csv), with the statistical criterion that a user would use, not a number.
"""
import os
import re

import numpy as np
import pytest

import alexfitter

pytestmark = pytest.mark.e2e

TRUTH = {"b_rr": 0.1, "b_period": 3.4, "b_epoch": 1.1}


def shrink(directory):
    settings = os.path.join(directory, "settings.csv")
    text = open(settings).read()
    for key, value in (("multiprocess_cores", "2"), ("mcmc_nwalkers", "24"), ("mcmc_total_steps", "600"),
                       ("mcmc_burn_steps", "200"), ("mcmc_thin_by", "2")):
        text = re.sub(rf"{key},\w+", f"{key},{value}", text)
    open(settings, "w").write(text)


def test_the_mcmc_recovers_the_simulated_planet(crash_course):
    shrink(crash_course)
    np.random.seed(1)
    alexfitter.mcmc_fit(crash_course)
    assert os.path.getsize(os.path.join(crash_course, "results", "mcmc_save.h5")) > 0
    posterior = alexfitter.get_mcmc_posterior_samples(crash_course, as_type="dic")
    rr, period, epoch = (np.asarray(posterior[key]) for key in ("b_rr", "b_period", "b_epoch"))
    assert len(rr) == len(period) == len(epoch) > 1000
    assert abs(np.median(rr) - TRUTH["b_rr"]) < 3 * np.std(rr)
    assert abs(np.median(period) - TRUTH["b_period"]) < 4 * np.std(period)
    shift = (np.median(epoch) - TRUTH["b_epoch"] + TRUTH["b_period"] / 2) % TRUTH["b_period"] - TRUTH["b_period"] / 2  # the epoch is moved to the middle of the data
    assert abs(shift) < 4 * np.std(epoch)
