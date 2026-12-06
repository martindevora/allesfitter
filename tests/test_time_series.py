"""time_series.py: what is done to a light curve before it is fitted."""
import numpy as np
import pytest

from alexfitter import time_series as ts


def test_clean_drops_the_points_with_nan_or_inf_in_any_array_and_keeps_them_aligned():
    t = np.array([3.0, 1.0, 2.0, np.nan, 4.0, 5.0])
    y = np.array([30.0, 10.0, 20.0, 99.0, np.inf, 50.0])
    e = np.arange(6.0)
    t2, y2, e2 = ts.clean(t, y, e)
    assert list(t2) == [3.0, 1.0, 2.0, 5.0]
    assert list(y2) == [30.0, 10.0, 20.0, 50.0]
    assert list(e2) == [0.0, 1.0, 2.0, 5.0]


def test_sort_orders_everything_by_time():
    t, y, e = ts.sort(np.array([3.0, 1.0, 2.0]), np.array([30.0, 10.0, 20.0]), np.array([0.3, 0.1, 0.2]))
    assert list(t) == [1.0, 2.0, 3.0] and list(y) == [10.0, 20.0, 30.0] and list(e) == [0.1, 0.2, 0.3]


def test_sigma_clip_replaces_the_outlier_with_nan_and_keeps_the_length():
    rng = np.random.default_rng(0)
    time = np.arange(300) * 0.01
    flux = 1 + 1e-3 * rng.standard_normal(300)
    flux[100] = 2.0
    clipped = ts.sigma_clip(time, flux, low=4, high=4)
    assert len(clipped) == 300
    assert list(np.flatnonzero(np.isnan(clipped))) == [100]
    assert np.array_equal(np.delete(clipped, 100), np.delete(flux, 100))


def test_mask_regions_fills_the_bad_regions_with_nan_and_leaves_the_rest():
    masked = ts.mask_regions(np.arange(10.0), np.arange(10.0), bad_regions=[(2, 3), (7, 7)])
    assert list(np.flatnonzero(np.isnan(masked))) == [2, 3, 7]
    assert ts.mask_regions(np.arange(5.0), np.arange(5.0), bad_regions=None).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_binning_keeps_the_mean_and_reduces_the_number_of_points():
    rng = np.random.default_rng(0)
    time = np.arange(300) * 0.01
    flux = 1 + 1e-3 * rng.standard_normal(300)
    t, y, e = ts.binning(time, flux, np.full(300, 1e-3), dt=0.1)
    assert len(t) == len(y) == len(e) == 30
    assert np.mean(y) == pytest.approx(np.mean(flux), abs=2e-4)
    assert np.all(np.isfinite(e)) and np.all(e > 0)  # the error of a bin comes from the scatter inside it


def test_without_a_bin_width_only_the_cleaning_is_done():
    t, y, e = ts.binning(np.array([1.0, 2.0, np.nan]), np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 0.1]), dt=None)
    assert list(t) == [1.0, 2.0]
