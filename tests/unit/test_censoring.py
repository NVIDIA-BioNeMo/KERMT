# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""--censored_loss: the one-sided gate on left-censored labels.

Every assertion here runs task.train.censor_gate itself. test_train_call_signatures.py
pins that train() still calls it, so deleting the production gate fails both files.
"""
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")


from task.train import censor_gate                              # noqa: E402


def _gate(cen, preds, targets):
    """The REAL gate, as train.py applies it, cast for comparison against a float list."""
    return censor_gate(preds, targets, cen).to(torch.float32)


def test_censored_loss_forgives_under_predictions_only():
    cen = torch.tensor([[True, True, False, False]])
    targets = torch.tensor([[4.0, 4.0, 4.0, 4.0]])
    preds = torch.tensor([[3.0, 5.0, 3.0, 5.0]])          # under, over, under, over
    g = _gate(cen, preds, targets)
    # censored+under is free; censored+over is charged; uncensored is untouched either way
    assert g.tolist() == [[0.0, 1.0, 1.0, 1.0]]


def test_censored_loss_charges_a_prediction_exactly_at_the_floor_as_free():
    cen = torch.tensor([[True]])
    g = _gate(cen, torch.tensor([[4.0]]), torch.tensor([[4.0]]))
    assert g.tolist() == [[0.0]]        # "at most 4.0" is satisfied at 4.0


def test_gate_handles_the_two_branch_tuple_the_model_returns_in_train_mode():
    """train mode returns a TUPLE of readout branches; the first cut compared it to a Tensor and
    every censored-loss cell died with TypeError before epoch 0."""
    cen = torch.tensor([[True, True]])
    targets = torch.tensor([[4.0, 4.0]])
    preds = (torch.tensor([[3.0, 5.0]]), torch.tensor([[3.0, 5.0]]))
    g = _gate(cen, preds, targets)                          # tuple goes in untouched
    assert g.tolist() == [[0.0, 1.0]]                       # gated on the mean, as eval returns


def test_gate_mean_can_disagree_with_either_branch():
    """The branches can straddle the floor; the gate must follow their mean, not either one."""
    cen = torch.tensor([[True]])
    preds = (torch.tensor([[2.0]]), torch.tensor([[7.0]]))   # mean 4.5, i.e. OVER the floor
    g = _gate(cen, preds, torch.tensor([[4.0]]))
    assert g.tolist() == [[1.0]]                             # charged, despite one branch being under


def test_the_mask_is_keyed_by_identity_so_an_internal_split_cannot_misalign_it(tmp_path):
    """build_censored maps SMILES -> mask row, so whichever rows land in train_data pick up
    their own entries. Positional trimming would be wrong: split_data's random branch shuffles
    the dataset in place, so a post-split subset is not a prefix of the file.
    """
    import numpy as np

    from task.train import build_censored

    smiles = [f"C{'C' * i}O" for i in range(6)]
    cen = np.zeros((6, 2), dtype=bool)
    cen[2, 0] = cen[5, 1] = True                      # two distinctive rows
    path = tmp_path / "train_bounds.npz"
    np.savez(path, censored=cen,
             tasks=np.array(["a", "b"], dtype=object))   # object array: must stay unread

    m = build_censored(Namespace(censored_loss=True, train_bounds_path=str(path)), smiles, 2)

    assert set(m) == set(smiles)
    assert m[smiles[2]].tolist() == [True, False]
    assert m[smiles[5]].tolist() == [False, True]
    assert m[smiles[0]].tolist() == [False, False]
    # a shuffled subset, as a split would produce, still reads the right rows
    for s_ in [smiles[5], smiles[0], smiles[2]]:
        assert m[s_].tolist() == cen[smiles.index(s_)].tolist()
