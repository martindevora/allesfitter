"""inout.py: the csv and json helpers that every output of a fit goes through."""
import numpy as np

from alexfitter import inout


def test_arrays_written_to_csv_are_read_back_as_columns(tmp_path):
    time, flux, error = np.linspace(0, 1, 7), np.linspace(1, 0.99, 7), np.full(7, 1e-3)
    inout.write_csv(str(tmp_path / "lc.csv"), time, flux, error)
    t2, f2, e2 = inout.read_csv(str(tmp_path / "lc.csv"))
    assert np.allclose(t2, time, rtol=0, atol=1e-15) and np.allclose(f2, flux, rtol=0, atol=1e-15) and np.allclose(e2, error, rtol=0, atol=1e-15)


def test_a_header_is_skipped(tmp_path):
    (tmp_path / "x.csv").write_text("# time,flux\n1,10\n2,20\n")
    t, f = inout.read_csv(str(tmp_path / "x.csv"))
    assert list(t) == [1.0, 2.0] and list(f) == [10.0, 20.0]


def test_a_dictionary_written_to_json_is_read_back(tmp_path):
    content = {"b_rr": 0.1, "names": ["a", "b"], "nested": {"n": 3}}
    inout.write_json(str(tmp_path / "d.json"), content)
    assert inout.read_json(str(tmp_path / "d.json")) == content
