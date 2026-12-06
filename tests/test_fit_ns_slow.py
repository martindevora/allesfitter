"""
What users run: `ns_fit` (dynamic nested sampling with dynesty), `ns_output` and `allesclass`, on the first tutorial at the smallest
scale that finishes (60 live points, tolerance 2, two processes). It takes ~160 s, so it is `slow`: it runs in `py311-local` (the
release), not in the pull request. It checks that the fit recovers what was simulated and that the outputs are there.
"""
import os
import re

import numpy as np
import pytest

import alexfitter

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

TRUTH = {"b_rr": 0.1, "b_period": 3.4}


def shrink(directory):
    path = os.path.join(directory, "settings.csv")
    text = open(path).read()
    for key, value in (("multiprocess_cores", "2"), ("ns_nlive", "60"), ("ns_tol", "2")):
        text = re.sub(rf"{key},[\w.]+", f"{key},{value}", text)
    open(path, "w").write(text)


def test_the_nested_sampling_recovers_the_simulated_planet_and_writes_its_outputs(crash_course):
    shrink(crash_course)
    np.random.seed(1)
    alexfitter.ns_fit(crash_course)
    alexfitter.ns_output(crash_course)
    written = set(os.listdir(os.path.join(crash_course, "results")))
    assert {"ns_table.csv", "ns_corner.pdf", "ns_fit_b.pdf", "save_ns.pickle.gz"} <= written
    posterior = alexfitter.get_ns_posterior_samples(crash_course)
    for key, truth in TRUTH.items():
        values = np.asarray(posterior[key])
        assert abs(np.median(values) - truth) < 4 * np.std(values), key
    alles = alexfitter.allesclass(crash_course)
    model = alles.get_posterior_median_model("Leonardo", "flux")
    assert model.ndim == 1 and len(model) > 0
    assert model.min() < 1.0  # the transit is in the median model
