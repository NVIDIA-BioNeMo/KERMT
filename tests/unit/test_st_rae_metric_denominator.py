# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The st_rae METRIC's denominator is the soft-threshold error of the predict-the-mean baseline.

See the docstring in kermt/util/metrics.py. These pin the three properties that distinguish it
from the plain RAE
denominator it replaced, and -- below -- that the PLAIN rae keeps the plain denominator.
"""
import numpy as np
import pytest

from kermt.util.metrics import get_metric_func, rae, st_rae


def test_constant_predictor_at_the_mean_scores_exactly_one():
    """The defining property: the baseline the metric normalises by scores 1.0."""
    y = np.array([3.0, 4.0, 5.0, 6.0])
    lo = np.array([2.8, 3.9, 4.8, 5.7])
    hi = np.array([3.2, 4.1, 5.2, 6.3])
    assert st_rae(y, np.full_like(y, y.mean()), lo, hi) == pytest.approx(1.0)


def test_a_prediction_inside_every_interval_scores_zero():
    y = np.array([3.0, 5.0])
    lo = np.array([2.5, 4.5])
    hi = np.array([3.5, 5.5])
    assert st_rae(y, y, lo, hi) == pytest.approx(0.0)


def test_changing_the_denominator_convention_cannot_reorder_two_arms():
    """The denominator is a function of targets and intervals alone, so swapping conventions
    multiplies every arm by one constant. This is why the correction rescales the historical
    record without reordering any comparison made within it."""
    rng = np.random.default_rng(0)
    y = rng.normal(4.0, 1.2, 60)
    lo, hi = y - 0.25, y + 0.25
    arms = [y + rng.normal(0, s, 60) for s in (0.3, 0.6, 0.9, 1.4)]
    new_scores = [st_rae(y, a, lo, hi) for a in arms]
    # the superseded convention: same numerator, plain RAE denominator
    def old_conv(a):
        num = np.maximum(0.0, np.maximum(lo - a, a - hi)).sum()
        return num / np.abs(y - y.mean()).sum()
    old_scores = [old_conv(a) for a in arms]
    assert np.argsort(new_scores).tolist() == np.argsort(old_scores).tolist()
    ratios = np.array(new_scores) / np.array(old_scores)
    assert ratios.std() == pytest.approx(0.0, abs=1e-12)   # one shared constant


def test_missing_interval_falls_back_to_absolute_error_on_both_sides():
    """A cell with no interval is scored as plain RAE -- numerator AND denominator."""
    y = np.array([1.0, 3.0])
    lo = np.array([np.nan, 2.9])
    hi = np.array([np.nan, 3.1])
    # numerator: |1-2| + 0 = 1 ; denominator: |1-2| + hinge(2.0 vs [2.9,3.1]) = 1 + 0.9
    assert st_rae(y, np.array([2.0, 3.0]), lo, hi) == pytest.approx(1.0 / 1.9)


# --------------------------------------------------------------- the plain rae is NOT st_rae

def test_rae_of_a_constant_predictor_at_the_mean_is_exactly_one():
    """rae's own defining property, and the one that fails if st_rae's denominator leaks in.

    rae takes no intervals, so its baseline is charged the full |y - mean(y)| on every cell.
    Substituting the soft-threshold denominator here would make a constant predictor score
    ABOVE 1.0 -- or, as happened, reference names that do not exist in this scope.
    """
    y = np.array([3.0, 4.0, 5.0, 6.0])
    assert rae(y, np.full_like(y, y.mean())) == pytest.approx(1.0)


def test_rae_runs_on_plain_targets_and_preds_through_the_metric_dispatch():
    """Regression guard. `--metric rae` is a live choice (parsing.py) that reaches this
    function through get_metric_func and is called every validation epoch. A copy-paste of
    st_rae's interval-based denominator into rae left it raising NameError on any call, and
    no test called it, so a full suite stayed green over a metric that could not run.
    """
    f = get_metric_func('rae')
    assert f is rae
    got = f([1.0, 2.0, 3.0], [1.1, 2.1, 2.9])
    # numerator 0.1+0.1+0.1 = 0.3 ; denominator |1-2|+|2-2|+|3-2| = 2.0
    assert got == pytest.approx(0.3 / 2.0)


def test_rae_and_st_rae_agree_when_every_interval_is_a_point():
    """A zero-width interval charges the baseline the full distance, so the two coincide.
    This is the hinge that connects them -- and the reason the denominators look alike.
    """
    y = np.array([3.0, 4.0, 5.0, 6.0])
    p = np.array([3.3, 3.8, 5.4, 6.1])
    assert st_rae(y, p, y, y) == pytest.approx(rae(y, p))
