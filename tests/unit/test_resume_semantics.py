# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Guard tests for best-checkpoint selection across a resume.

A requeued or restarted finetune reloads last_checkpoint.pt and continues. Two things must hold
for the saved "best" model to mean what its name says, and until recently neither was tested at
all:

  1. best_score / min_val_loss / best_epoch must be restored from the restart checkpoint. Without
     that a resumed run begins tracking at inf, so the FIRST post-resume epoch always looks like
     an improvement and overwrites the best model with the best of the post-restart TAIL.

  2. The unconditional "save the model in case of 0 epochs" write at the top of run_training must
     not fire on a resume. Restoring the threshold is only half a fix: the initial write happens
     before any epoch runs, with the weights just loaded out of last_checkpoint.pt, so on its own
     it replaces the best model with the tail before training even starts.

Both failures are silent. Training runs to completion, exits 0, and writes a plausible checkpoint;
only the selection rule has quietly changed, and only for whichever runs happened to be requeued.

The tests drive the real run_training with train/evaluate/predict stubbed, so what is exercised is
the selection-and-save logic and the real save_checkpoint / save_model_for_restart / load_checkpoint
round trip, not the numerics. Each stubbed epoch stamps its own index into every weight, so an
assertion can name the exact epoch a checkpoint came from instead of comparing scores.

test_legacy_model_pt_is_not_protected_by_the_guard pins the migration hazard rather than a desired
behaviour: it asserts what actually happens when a directory written before the model.pt to
best_model.pt rename is resumed under post-rename code. See its docstring.
"""
import os
from argparse import ArgumentParser

import numpy as np
import pytest
import torch

import task.train as train_mod
from kermt.util.parsing import add_finetune_args, modify_train_args
from task.train import run_training

NUM_TASKS = 1


def _args(tmp_path, data_dir, epochs, checkpoint_path=None):
    """A minimal but REAL finetune arg set, built by the production parser.

    Deliberately not the hand-maintained Namespace in tests/conftest.py: that one is missing
    hidden_size, depth, backbone and more, and it has to be patched by hand every time a flag is
    added upstream. Going through add_finetune_args means these tests inherit new defaults for
    free and cannot drift out of step with the CLI.
    """
    p = ArgumentParser()
    add_finetune_args(p)
    argv = [
        '--data_path', str(data_dir / 'train.csv'),
        '--features_path', str(data_dir / 'train.npz'),
        '--separate_val_path', str(data_dir / 'val.csv'),
        '--separate_val_features_path', str(data_dir / 'val.npz'),
        '--separate_test_path', str(data_dir / 'test.csv'),
        '--separate_test_features_path', str(data_dir / 'test.npz'),
        '--save_dir', str(tmp_path),
        '--dataset_type', 'regression', '--metric', 'mae',
        '--epochs', str(epochs), '--batch_size', '8', '--seed', '0',
        '--max_data_size', '32', '--no_features_scaling',
        # a ~30k-parameter encoder: the numbers are irrelevant, only the save decisions matter
        '--hidden_size', '16', '--depth', '2', '--num_attn_head', '2', '--num_mt_block', '1',
        '--ffn_hidden_size', '8', '--ffn_num_layers', '2',
        # These tests are written against the 'best_model.pt' name, so they ask for it
        # explicitly. The DEFAULT is 'model.pt' (see test_default_best_model_filename
        # below and the flag's help); driving it here keeps this file testing the
        # resume/selection semantics rather than whatever the default happens to be.
        '--best_model_filename', 'best_model.pt',
    ]
    if checkpoint_path is not None:
        argv += ['--checkpoint_path', str(checkpoint_path)]
    args = p.parse_args(argv)
    args.parser_name = 'finetune'
    modify_train_args(args)
    args.cuda = False
    args.gpu = None
    return args


def _model_dir(tmp_path):
    """run_training writes into <save_dir>/model_<idx>."""
    return tmp_path / 'model_0'


def _stamp(path):
    """Which epoch produced this checkpoint, read back out of the weights."""
    state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    return float(next(iter(state.values())).flatten()[0].item())


@pytest.fixture
def stubs(monkeypatch):
    """Replace the expensive callables and play back a fixed score sequence.

    With train and evaluate stubbed no DataLoader is ever iterated, so featurisation never runs
    and each run_training call is a second or two on CPU.
    """
    def _install(scores):
        it = iter(scores)

        def _train(epoch, model, *a, **kw):
            with torch.no_grad():
                for prm in model.parameters():
                    prm.fill_(float(epoch))
            return kw.get('n_iter', 0) + 1, 0.0

        def _evaluate(*a, **kw):
            s = next(it)
            n = kw.get('num_tasks', NUM_TASKS)
            # (scores, loss, extras). extras is empty because these tests request no
            # --extra_metrics; run_training still iterates it, so it must be a dict.
            return [s] * n, [s] * n, {}

        def _predict(*a, **kw):
            data = kw.get('data')
            n = len(data) if data is not None else 1
            return np.zeros((n, NUM_TASKS)), None

        def _evaluate_predictions(*a, **kw):
            return [0.0] * kw.get('num_tasks', NUM_TASKS)

        monkeypatch.setattr(train_mod, 'train', _train)
        monkeypatch.setattr(train_mod, 'evaluate', _evaluate)
        monkeypatch.setattr(train_mod, 'predict', _predict)
        monkeypatch.setattr(train_mod, 'evaluate_predictions', _evaluate_predictions)

    return _install


def _phase_one(tmp_path, data_dir, stubs, scores=(0.10, 0.50, 0.60)):
    """Train 3 epochs where epoch 0 is the clear winner. Returns the model dir."""
    stubs(scores)
    run_training(_args(tmp_path, data_dir, epochs=len(scores)))
    return _model_dir(tmp_path)


def test_best_checkpoint_survives_a_resume(tmp_path, finetune_data_dir, stubs):
    """A resume whose every epoch is worse must leave the original best in place."""
    md = _phase_one(tmp_path, finetune_data_dir, stubs)
    assert _stamp(md / 'best_model.pt') == 0.0

    # Resume to 6 epochs. 0.40/0.45/0.55 are all worse than the restored 0.10.
    stubs((0.40, 0.45, 0.55))
    run_training(_args(tmp_path, finetune_data_dir, 6, md / 'last_checkpoint.pt'))

    assert _stamp(md / 'best_model.pt') == 0.0, 'the post-resume tail overwrote the best model'
    ck = torch.load(md / 'last_checkpoint.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == 6
    assert ck['best_score'] == pytest.approx(0.10)
    assert not (md / 'model.pt').exists(), 'the best_model.pt rename did not take'


def test_a_genuinely_better_post_resume_epoch_does_win(tmp_path, finetune_data_dir, stubs):
    """Negative control. Without it the test above also passes when saving is broken outright."""
    md = _phase_one(tmp_path, finetune_data_dir, stubs)

    # 0.05 beats the restored 0.10, and it is the first post-resume epoch, i.e. epoch 3.
    stubs((0.05, 0.50, 0.60))
    run_training(_args(tmp_path, finetune_data_dir, 6, md / 'last_checkpoint.pt'))

    assert _stamp(md / 'best_model.pt') == 3.0
    ck = torch.load(md / 'last_checkpoint.pt', map_location='cpu', weights_only=False)
    assert ck['best_score'] == pytest.approx(0.05)


def test_zero_epoch_guard_fires_on_resume(tmp_path, finetune_data_dir, stubs):
    """Resuming an already-finished run must not touch best_model.pt at all.

    epochs == start_epoch makes range(start_epoch, epochs) empty, so no epoch runs. The only
    write that could occur is the initial "in case of 0 epochs" save, and it must be suppressed.
    """
    md = _phase_one(tmp_path, finetune_data_dir, stubs)
    before_stamp = _stamp(md / 'best_model.pt')
    before_mtime = os.stat(md / 'best_model.pt').st_mtime_ns

    stubs(())  # no epoch runs, so no score is consumed
    run_training(_args(tmp_path, finetune_data_dir, 3, md / 'last_checkpoint.pt'))

    assert _stamp(md / 'best_model.pt') == before_stamp == 0.0
    assert os.stat(md / 'best_model.pt').st_mtime_ns == before_mtime, 'best_model.pt was rewritten'


def test_zero_epoch_guard_does_not_fire_when_the_file_is_absent(tmp_path, finetune_data_dir, stubs):
    """The guard is keyed on existence, so a missing best model is still (re)created."""
    md = _phase_one(tmp_path, finetune_data_dir, stubs)
    os.remove(md / 'best_model.pt')

    stubs(())
    run_training(_args(tmp_path, finetune_data_dir, 3, md / 'last_checkpoint.pt'))

    assert (md / 'best_model.pt').exists()
    # 2.0, not 3.0: last_checkpoint.pt stores epoch+1 as the RESUME COUNTER, but the weights in it
    # are the ones train(epoch=2) wrote. The counter and the tensors deliberately differ by one.
    assert _stamp(md / 'best_model.pt') == 2.0  # the tail, which is all that is available


def test_legacy_model_pt_is_not_protected_by_the_guard(tmp_path, finetune_data_dir, stubs):
    """Pins the migration hazard: a PRE-RENAME directory resumed under POST-RENAME code.

    Runs from before the model.pt to best_model.pt rename have no best_model.pt, so the guard's
    existence check is False and the initial save fires, writing best_model.pt from the weights
    just loaded out of last_checkpoint.pt. The true best still sits alongside under the old name
    and is never consulted again.

    The directory then holds BOTH names, and update_checkpoint_args ensembles every .pt except
    last_checkpoint.pt, so --checkpoint_dir over it silently averages the best and the tail.

    The tail here is stamped 2, the last epoch actually trained, because last_checkpoint.pt holds
    epoch 2's weights under a resume counter of 3.

    This asserts what the code does, not what it should do; the mitigation is to refuse to resume
    a pre-rename cell rather than to guess which file is authoritative.
    """
    md = _phase_one(tmp_path, finetune_data_dir, stubs)
    os.rename(md / 'best_model.pt', md / 'model.pt')  # emulate a pre-rename run directory

    stubs(())
    run_training(_args(tmp_path, finetune_data_dir, 3, md / 'last_checkpoint.pt'))

    assert _stamp(md / 'model.pt') == 0.0, 'the true best, still on disk, under the old name'
    assert _stamp(md / 'best_model.pt') == 2.0, 'the TAIL, under the name that reads as best'


def test_resume_without_best_so_far_state_is_refused(tmp_path, finetune_data_dir, stubs):
    """A restart checkpoint that predates best-so-far tracking must not resume.

    Resuming it would start the thresholds at inf, so the error has to name the flag that
    reuses the weights instead, and it has to fire before the initial save touches the best
    model. The second half checks that the flag the message names does get past it.
    """
    md = _phase_one(tmp_path, finetune_data_dir, stubs)
    ckpt = md / 'last_checkpoint.pt'
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    for key in ('best_score', 'min_val_loss', 'best_epoch'):
        del state[key]
    torch.save(state, ckpt)
    before_mtime = os.stat(md / 'best_model.pt').st_mtime_ns

    stubs(())
    with pytest.raises(ValueError, match='predates best-so-far tracking.*--ignore_checkpoint_optimizer'):
        run_training(_args(tmp_path, finetune_data_dir, 6, ckpt))
    assert os.stat(md / 'best_model.pt').st_mtime_ns == before_mtime, 'best_model.pt was rewritten'

    stubs((0.30, 0.20))
    args = _args(tmp_path / 'weights_only', finetune_data_dir, 2, ckpt)
    args.ignore_checkpoint_optimizer = True
    run_training(args)
    resumed = torch.load(_model_dir(tmp_path / 'weights_only') / 'last_checkpoint.pt',
                         map_location='cpu', weights_only=False)
    assert resumed['epoch'] == 2, 'the weights-only run did not start at epoch 0'


def test_default_best_model_filename_is_model_pt():
    """Pin the DEFAULT, which scripts that find the checkpoint by name depend on.

    A driver that does `find "$d" -name model.pt` and, finding nothing, skips the fold
    does not fail when the default is renamed -- it silently produces no predictions for
    any fold. That failure mode is why this is pinned by a test rather than left to the
    parser.
    """
    p = ArgumentParser()
    add_finetune_args(p)
    assert p.parse_args([
        '--data_path', 'x.csv', '--dataset_type', 'regression',
    ]).best_model_filename == 'model.pt'
