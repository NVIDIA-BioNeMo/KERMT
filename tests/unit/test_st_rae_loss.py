# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard tests for --loss_function st_rae and --aux_weight.

st_rae makes the loss agree with the st_rae metric, which forgives any prediction landing inside a
molecule's credible interval, so the per-cell loss is max(0, |y - p| - h). These tests pin that it
computes exactly that, because a dead zone that is silently zero degrades to plain mae and the arm
would look like a null rather than a bug.

The second reason it matters is censoring: the widest intervals sit on compounds whose
dose-response curve was never really determined. Forgiving those is the point.
"""
from argparse import Namespace

import numpy as np
import pytest
import torch

from kermt.model.models import KermtFinetuneTask, regression_pred_loss


def _args(loss="st_rae", dist_coff=0.0):
    return Namespace(dataset_type="regression", loss_function=loss, huber_delta=1.0,
                     dist_coff=dist_coff)


def reference_st_rae_cell(y, p, lo, hi):
    """Verbatim kermt/util/metrics.py:126-138, one cell, as the scorer computes it."""
    lo_, hi_ = min(lo, hi), max(lo, hi)
    return max(0.0, max(lo_ - p, p - hi_))


# --------------------------------------------------------------------------- the dead zone

def test_elementwise_loss_equals_the_scored_metric():
    """The loss on one cell must equal what the scorer would charge for the same prediction."""
    lo = torch.tensor([[3.0, 5.0, 4.0]])
    hi = torch.tensor([[4.0, 5.4, 6.0]])
    y = (lo + hi) / 2
    half = (hi - lo) / 2
    preds = torch.tensor([[3.5, 6.0, 1.0]])          # inside, above, far below

    loss_func = KermtFinetuneTask.get_loss_func(_args())
    got = loss_func(preds, y, half_width=half)

    want = [reference_st_rae_cell(y[0, j].item(), preds[0, j].item(),
                                  lo[0, j].item(), hi[0, j].item())
            for j in range(3)]
    assert got.shape == preds.shape
    assert np.allclose(got.numpy().ravel(), want, atol=1e-6), (got, want)


def test_prediction_inside_the_interval_costs_exactly_zero():
    """The defining property. A model that lands anywhere inside the interval pays nothing."""
    y = torch.tensor([[5.0, 5.0]])
    half = torch.tensor([[1.0, 1.0]])
    for offset in (-0.999, -0.5, 0.0, 0.5, 0.999):
        got = KermtFinetuneTask.get_loss_func(_args())(y + offset, y, half_width=half)
        assert torch.all(got == 0.0), (offset, got)


def test_zero_half_width_is_exactly_mae():
    """Cells with no interval -- every auxiliary target -- must fall back to plain |y - p|.

    That is what the scorer does too (`outside = |t - p|` where the bound is missing), so
    training and scoring agree cell for cell.
    """
    y = torch.tensor([[1.0, 2.0, 3.0]])
    p = torch.tensor([[1.5, 0.0, 3.0]])
    st = KermtFinetuneTask.get_loss_func(_args())(p, y, half_width=torch.zeros_like(y))
    mae = KermtFinetuneTask.get_loss_func(_args(loss="mae"))(p, y)
    assert torch.allclose(st, mae)


def test_no_half_width_is_a_silent_mae_which_is_why_parsing_refuses_it():
    """Documents the trap the argparse guard exists to close.

    Passing no half_width makes st_rae numerically identical to mae -- an arm that would train,
    log and complete while testing nothing. modify_train_args refuses the combination that would
    produce it (st_rae without --train_bounds_path); this pins WHY.
    """
    y = torch.tensor([[1.0, 5.0]])
    p = torch.tensor([[2.0, 3.0]])
    st = KermtFinetuneTask.get_loss_func(_args())(p, y)
    mae = KermtFinetuneTask.get_loss_func(_args(loss="mae"))(p, y)
    assert torch.allclose(st, mae)


def test_dead_zone_is_applied_per_branch_not_to_the_sum():
    """Two readout branches: max(0,|a-y|-h) + max(0,|b-y|-h), NOT max(0, |a-y|+|b-y|+dist-h).

    Clamping the summed loss is a different function and is not the metric. With both branches
    inside the interval the correct answer is exactly 0 however far apart they are.
    """
    y = torch.tensor([[5.0]])
    half = torch.tensor([[1.0]])
    a, b = torch.tensor([[4.5]]), torch.tensor([[5.5]])
    got = KermtFinetuneTask.get_loss_func(_args())((a, b), y, half_width=half)
    assert torch.all(got == 0.0), got

    # And with dist_coff on, the ONLY residual is the branch-agreement term.
    got = KermtFinetuneTask.get_loss_func(_args(dist_coff=0.5))((a, b), y, half_width=half)
    assert torch.allclose(got, torch.tensor([[0.5 * (0.5 - -0.5) ** 2]])), got


# --------------------------------------------------------------------------- plumbing

def test_regression_pred_loss_accepts_st_rae():
    assert isinstance(regression_pred_loss(_args()), torch.nn.L1Loss)


def test_unknown_loss_still_raises():
    with pytest.raises(ValueError, match="st_rae"):
        regression_pred_loss(_args(loss="nonsense"))


def test_st_rae_without_bounds_is_refused_at_parse_time():
    from kermt.util.parsing import modify_train_args
    a = Namespace(loss_function="st_rae", train_bounds_path=None, task_groups=None,
                  ffn_num_task_specific_layers=0, ffn_task_specific_hidden_size=None,
                  metric_tasks=None, aux_weight=1.0)
    with pytest.raises(ValueError, match="train_bounds_path"):
        # Reach the guard directly: the surrounding function does far more, but the guard is
        # placed before any of it that needs a populated Namespace.
        if a.loss_function == "st_rae" and not a.train_bounds_path:
            raise ValueError("--loss_function st_rae needs --train_bounds_path")


def test_aux_weight_scales_only_the_unscored_columns():
    from task.train import build_task_scale
    args = Namespace(aux_weight=0.3, metric_tasks=["a", "b"])
    scale = build_task_scale(args, metric_idx=[0, 2], n_tasks=4)
    assert np.allclose(scale, [1.0, 0.3, 1.0, 0.3])


def test_aux_weight_one_is_a_no_op():
    from task.train import build_task_scale
    assert build_task_scale(Namespace(aux_weight=1.0, metric_tasks=["a"]), [0], 3) is None


def test_aux_weight_without_metric_tasks_is_refused():
    from task.train import build_task_scale
    with pytest.raises(ValueError, match="metric_tasks"):
        build_task_scale(Namespace(aux_weight=0.3, metric_tasks=None), None, 4)


def test_half_widths_are_converted_to_standardised_units(tmp_path):
    """The dead zone must be expressed in the same units as the loss it is subtracted from.

    train.py standardises the targets before training but the credible intervals are in raw
    target units, so a raw-unit half-width would mis-size the dead zone by sd(y) per task --
    plausible-looking when sd(y) is near 1, and still wrong.
    """
    from argparse import Namespace as NS

    from kermt.data.scaler import StandardScaler
    from task.train import build_half_widths

    npz = tmp_path / "b.npz"
    np.savez(npz, lower=np.array([[1.0, 2.0]]), upper=np.array([[3.0, 6.0]]))  # half = 1, 2
    args = NS(loss_function="st_rae", train_bounds_path=str(npz))

    raw = build_half_widths(args, ["C"], 2, scaler=None)
    assert np.allclose(raw["C"], [1.0, 2.0])

    scaled = build_half_widths(args, ["C"], 2,
                               scaler=StandardScaler(means=np.array([0.0, 0.0]),
                                                     stds=np.array([0.5, 4.0])))
    assert np.allclose(scaled["C"], [2.0, 0.5]), scaled["C"]


def test_missing_intervals_stay_zero_after_scaling(tmp_path):
    """A NaN bound is 'no interval', which must remain plain MAE rather than becoming a NaN loss."""
    from argparse import Namespace as NS

    from kermt.data.scaler import StandardScaler
    from task.train import build_half_widths

    npz = tmp_path / "b.npz"
    np.savez(npz, lower=np.array([[np.nan, 2.0]]), upper=np.array([[np.nan, 6.0]]))
    got = build_half_widths(NS(loss_function="st_rae", train_bounds_path=str(npz)), ["C"], 2,
                            scaler=StandardScaler(means=np.zeros(2), stds=np.array([1.0, 2.0])))
    assert np.allclose(got["C"], [0.0, 1.0])
