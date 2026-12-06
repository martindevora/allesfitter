"""
The rules of the suite (docs/TESTING.md).

* A test with no type marker is a ``unit``.
* The tests that fit work on a copy of the crash-course directory in a temporary directory: ``config.init`` writes a
  ``results/`` directory inside the directory that it is given, and a test never writes into the repository.
* ``network``: nothing in the package talks to a service, so there is nothing to skip or retry. The marker exists so that the
  stages are the same as in the other projects of the chain.
"""
import os
import shutil
import warnings

import pytest

TYPES = ("unit", "integration", "e2e", "smoke", "regression", "perf")
DATA = os.path.join(os.path.dirname(__file__), "data")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not any(item.get_closest_marker(kind) for kind in TYPES):
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _a_test_does_not_depend_on_the_directory_it_is_run_from(tmp_path, monkeypatch):
    """Every test starts in its own empty directory, so that nothing is written, read or found by accident in the checkout."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def crash_course(tmp_path):
    """A copy of the data of the first tutorial (one transiting planet, one photometric instrument, 767 points)."""
    target = tmp_path / "allesfit"
    shutil.copytree(os.path.join(DATA, "crash_course"), target)
    return str(target)


@pytest.fixture
def basement(crash_course):
    """``config.BASEMENT`` of the crash course: the parsed parameters, settings and data of a fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from alexfitter import config
        config.init(crash_course, quiet=True)
    return config.BASEMENT
