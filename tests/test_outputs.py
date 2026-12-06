"""The initial guess of a fit is drawn from the directory alone: it writes its figures in results/."""
import os

import pytest

import alexfitter

pytestmark = pytest.mark.integration


def test_the_initial_guess_is_drawn_in_the_results_directory(crash_course):
    alexfitter.show_initial_guess(crash_course)
    written = os.listdir(os.path.join(crash_course, "results"))
    assert any(name.startswith("initial_guess") and name.endswith(".pdf") for name in written), written
