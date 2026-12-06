"""statistics.py: the tests on the residuals of a fit. They print their verdict, which is what a user reads."""
import numpy as np
import pytest

from alexfitter import statistics

pytestmark = pytest.mark.integration  # they log through config.BASEMENT


def verdicts(capsys):
    summary = capsys.readouterr().out.split("Summary")[-1]
    return {line.rsplit(" ", 1)[0].strip(): line.rsplit(" ", 1)[1] == "True"
            for line in summary.splitlines() if line.endswith(("True", "False")) and "Test" not in line}


def test_white_noise_passes_the_four_tests(basement, capsys):
    statistics.residual_stats(np.random.default_rng(0).standard_normal(500))
    assert verdicts(capsys) == {"Anderson-Darling": True, "Augmented Dickey-Fuller": True,
                                "Durbin-Watson": True, "Ljung-Box": True}


def test_a_random_walk_fails_them(basement, capsys):
    statistics.residual_stats(np.cumsum(np.random.default_rng(0).standard_normal(500)) * 0.2)
    result = verdicts(capsys)
    assert result["Durbin-Watson"] is False and result["Ljung-Box"] is False
    assert not all(result.values())
