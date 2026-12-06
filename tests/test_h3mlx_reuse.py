"""PLI 7.6.6 : la réutilisation du débruiteur de h3.c dans h3mlx (gen/h3mlx/reuse.py)."""

import pytest

from pli.gen.h3mlx.reuse import prolonger, rapport, selection


def test_schedule_is_h3cs():
    assert sum(selection(20, 1)) == 20 and sum(selection(20, 2)) == 11 and sum(selection(20, 3)) == 8
    s = selection(12, 2)
    assert [i for i, x in enumerate(s) if x] == [0, 2, 4, 6, 8, 10, 11]


def test_ratio_and_extrapolation():
    assert rapport(0.5, 0.6, None) == 0.0
    assert rapport(0.5, 0.6, 0.7) == pytest.approx(1.0)
    assert rapport(0.0, 0.9, 0.91) == 2.0                    # borné
    assert prolonger(3.0, 1.0, 0.5) == 4.0 and prolonger(3.0, None, 0.5) == 3.0


def test_out_of_range_is_refused():
    with pytest.raises(ValueError):
        selection(10, 0)
