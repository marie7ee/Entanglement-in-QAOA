"""Quick checks for train.py. Run with `pytest` or `python test_train.py`."""

import csv

import numpy as np

from train import COLUMNS, linear_ramp, train, write_run


def test_linear_ramp():
    x = linear_ramp(4, dt=1.0)
    gammas, betas = x[:4], x[4:]
    assert np.allclose(gammas, [0.125, 0.375, 0.625, 0.875])
    assert np.allclose(betas, gammas[::-1])


def test_train_rows_and_file(tmp_path):
    for kind in ("mean", "cvar"):
        rows, info = train(8, 0, kind, alpha=0.25, p=2, maxiter=40)
        assert [r["layer"] for r in rows] == [0, 1, 2]
        assert rows[0]["entropy_bits"] == 0.0
        assert all(r["max_cut"] == 10 for r in rows)
        assert len({r["expected_cut"] for r in rows}) == 1  # final-state value repeats on every row
        assert info["alpha"] == (0.25 if kind == "cvar" else 1.0)
        # Training should not make the objective worse than the ramp start.
        if kind == "mean":
            assert rows[0]["expected_cut"] >= info["start_expected_cut"] - 1e-9
        write_run(rows, info, tmp_path)
        with (tmp_path / f"n8_s0_{kind}.csv").open() as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == COLUMNS
            assert len(list(reader)) == 3


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    test_linear_ramp()
    print("passed  test_linear_ramp")
    with tempfile.TemporaryDirectory() as d:
        test_train_rows_and_file(Path(d))
    print("passed  test_train_rows_and_file")
