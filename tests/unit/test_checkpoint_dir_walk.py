# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Guard tests for what --checkpoint_dir actually collects.

update_checkpoint_args walks a directory and treats EVERY .pt it finds as an ensemble member,
setting args.ensemble_size to the count. On the predict path there is no assert on that count and
no warning, so the size of the ensemble is decided entirely by what happens to be on disk.

Two consequences worth pinning:

  1. last_checkpoint.pt is a restart checkpoint, not a candidate model, and excluding it is a
     recent fix. Before it, predicting from a finetune save directory silently averaged the best
     model with the restart checkpoint.

  2. The exclusion is by exact name, so it does not help with the model.pt to best_model.pt
     rename. A directory that has been through the rename holds both names and --checkpoint_dir
     averages them. Since task/predict.py takes the label scaler from checkpoint_paths[0] and
     os.walk does not sort, WHICH checkpoint supplies the scaler is filesystem-order dependent
     and can differ between two machines reading the same directory.

The tests assert the behaviour as it is, not as it should be. The mitigation is --checkpoint_path.
"""
import os
from argparse import Namespace

import pytest

from kermt.util.parsing import update_checkpoint_args


def _dir_with(tmp_path, *names):
    for n in names:
        (tmp_path / n).write_bytes(b'')
    return Namespace(parser_name='predict', checkpoint_dir=str(tmp_path), checkpoint_path=None)


def _names(args):
    return sorted(os.path.basename(p) for p in args.checkpoint_paths)


def test_single_checkpoint_gives_ensemble_size_one(tmp_path):
    """The safe case, and the one every frozen prediction so far has relied on."""
    args = _dir_with(tmp_path, 'best_model.pt', 'last_checkpoint.pt')
    update_checkpoint_args(args)
    assert _names(args) == ['best_model.pt']
    assert args.ensemble_size == 1


def test_last_checkpoint_is_never_treated_as_a_model(tmp_path):
    """A restart checkpoint must not be ensembled into a prediction."""
    args = _dir_with(tmp_path, 'model.pt', 'last_checkpoint.pt')
    update_checkpoint_args(args)
    assert 'last_checkpoint.pt' not in _names(args)
    assert args.ensemble_size == 1


def test_a_renamed_directory_silently_ensembles_both_names(tmp_path):
    """The migration hazard, pinned so it cannot regress unnoticed.

    A directory holding both the pre-rename and post-rename names produces a two-model ensemble
    with no error and no warning on the predict path.
    """
    args = _dir_with(tmp_path, 'best_model.pt', 'model.pt', 'last_checkpoint.pt')
    update_checkpoint_args(args)
    assert _names(args) == ['best_model.pt', 'model.pt']
    assert args.ensemble_size == 2


def test_checkpoint_path_and_checkpoint_dir_are_mutually_exclusive(tmp_path):
    args = _dir_with(tmp_path, 'best_model.pt')
    args.checkpoint_path = str(tmp_path / 'best_model.pt')
    with pytest.raises(ValueError, match='Only one of'):
        update_checkpoint_args(args)


def test_an_empty_directory_raises_rather_than_predicting_from_nothing(tmp_path):
    args = _dir_with(tmp_path, 'last_checkpoint.pt')
    with pytest.raises(ValueError, match='Failed to find any model checkpoints'):
        update_checkpoint_args(args)
