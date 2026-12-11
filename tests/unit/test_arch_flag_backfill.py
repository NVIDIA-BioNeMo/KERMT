# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the checkpoint plumbing of the opt-in encoder-correction flags.

These flags change no parameter shape. That makes them the dangerous kind: a checkpoint
trained under one setting loads 100% of its weights under another with zero warnings, and
then computes different maths. Nothing crashes, nothing is logged, and the numbers are
just quietly wrong. Everything here guards one of those silent paths.
"""
from argparse import Namespace

import pytest

from kermt.util.utils import (
    apply_legacy_arch_defaults,
    get_legacy_arch_defaults,
    get_model_args,
)


def legacy_checkpoint_args():
    """A checkpoint saved before any of the encoder-correction flags existed."""
    return Namespace(hidden_size=800, depth=6, num_attn_head=4, activation='PReLU')


def test_every_correction_flag_is_forced_from_the_checkpoint():
    """
    If a flag is missing from get_model_args(), load_checkpoint will not copy it from the
    checkpoint, and the CLI value silently wins over what the weights were trained with.
    """
    whitelist = get_model_args()

    for key in get_legacy_arch_defaults():
        assert key in whitelist, f'{key} must be in get_model_args() or it is ignored on load'


def test_legacy_checkpoint_backfills_to_inherited_behaviour():
    """
    get_model_args() only copies keys the checkpoint *has*. A checkpoint predating a flag
    has nothing to copy, so without an explicit back-fill it would inherit whatever the
    current CLI default happens to be.
    """
    current = Namespace(attn_scope='graph_node', mtblock_residual=True,
                        dyn_depth_share='per_block', dyn_depth_exact_hops=True,
                        zero_pad_row=True, graph_attn_qkv_split='full_width')

    apply_legacy_arch_defaults(current, legacy_checkpoint_args())

    for key, legacy_value in get_legacy_arch_defaults().items():
        assert getattr(current, key) == legacy_value


def test_backfill_does_not_touch_a_checkpoint_that_has_the_flag():
    """A checkpoint that recorded a flag keeps its own value; the back-fill is not a reset."""
    checkpoint = legacy_checkpoint_args()
    checkpoint.attn_scope = 'graph_node'
    current = Namespace(attn_scope='graph_node')

    apply_legacy_arch_defaults(current, checkpoint)

    assert current.attn_scope == 'graph_node'


def test_checkpoint_value_overrides_the_cli():
    """The load path must reproduce the architecture the weights were trained with."""
    checkpoint = legacy_checkpoint_args()
    checkpoint.attn_scope = 'graph_node'
    current = Namespace(attn_scope='legacy_head')

    apply_legacy_arch_defaults(current, checkpoint)
    for key, value in vars(checkpoint).items():
        if key in get_model_args():
            setattr(current, key, value)

    assert current.attn_scope == 'graph_node'


def test_predict_parser_does_not_define_the_flags():
    """
    task/predict.py copies checkpoint args only `if not hasattr(args, key)`. Any flag the
    predict parser defines therefore shadows the checkpoint with its own default.
    """
    from argparse import ArgumentParser

    from kermt.util.parsing import add_predict_args

    parser = ArgumentParser()
    add_predict_args(parser)
    predict_dests = {action.dest for action in parser._actions}

    for key in get_legacy_arch_defaults():
        assert key not in predict_dests, \
            f'--{key} in the predict parser would shadow the checkpoint value'


# Flags whose CLI default deliberately no longer matches the inherited behaviour.
# The legacy value must still live in get_legacy_arch_defaults(), because that is what
# a checkpoint predating the flag is back-filled with -- flipping a CLI default must not
# retroactively change what an old checkpoint computes.
_DELIBERATELY_NON_LEGACY_DEFAULTS = {
    # 2026-09-18: max_num_bonds is the widest degree in the BATCH, so with this off a
    # molecule's embedding depends on which molecules it was batched with. Reported
    # independently against public KERMT as issue #31.
    'zero_pad_row': True,
}


@pytest.mark.parametrize('parser_name', ['add_pretrain_args', 'add_finetune_args'])
def test_pretrain_and_finetune_parsers_expose_the_flags_at_legacy_defaults(parser_name):
    """Both training entry points must offer the flags at the intended defaults.

    Every flag defaults to the inherited behaviour EXCEPT those listed in
    _DELIBERATELY_NON_LEGACY_DEFAULTS, which are pinned to their new value here so the
    flip is a decision recorded in a test rather than a silent drift.
    """
    from argparse import ArgumentParser

    import kermt.util.parsing as parsing

    parser = ArgumentParser()
    getattr(parsing, parser_name)(parser)
    defaults = {action.dest: action.default for action in parser._actions}

    for key, legacy_value in get_legacy_arch_defaults().items():
        assert key in defaults, f'--{key} missing from {parser_name}'
        expected = _DELIBERATELY_NON_LEGACY_DEFAULTS.get(key, legacy_value)
        assert defaults[key] == expected, \
            f'--{key} must default to {expected!r}'


@pytest.mark.parametrize('key,new_default', sorted(_DELIBERATELY_NON_LEGACY_DEFAULTS.items()))
def test_flipped_defaults_keep_their_legacy_value_for_back_fill(key, new_default):
    """A flipped CLI default must NOT change what a pre-flag checkpoint computes.

    get_legacy_arch_defaults() is what apply_legacy_arch_defaults() writes onto a
    checkpoint that predates the flag, and the key is in get_model_args(), so a
    checkpoint that records the flag is forced to its own value. Both paths must keep
    pointing at the inherited behaviour even though new runs now default the other way.
    """
    legacy = get_legacy_arch_defaults()
    assert key in legacy, f'{key} must stay in get_legacy_arch_defaults()'
    assert legacy[key] != new_default, \
        f'{key} legacy back-fill value drifted to the new default; old checkpoints would change'


@pytest.mark.parametrize('key', sorted(_DELIBERATELY_NON_LEGACY_DEFAULTS))
def test_flipped_defaults_are_still_forced_from_the_checkpoint(key):
    """Otherwise the flip would silently change every finetune of an existing checkpoint."""
    from kermt.util.utils import get_model_args
    assert key in get_model_args(), \
        f'{key} must be in get_model_args() or a finetune would use the CLI default instead'


def test_resume_with_mismatched_architecture_raises():
    """
    pretrain_ddp.py builds the model from the CLI and never reads ckpt["args"], and the
    resume load_state_dict is strict but these flags change no shape -- so a mismatched
    resume would pass silently and train a different model from that step onwards.
    """
    from task.kermttrainer import _check_arch_flags_match

    checkpoint = legacy_checkpoint_args()
    checkpoint.attn_scope = 'graph_node'

    with pytest.raises(ValueError, match='attn_scope'):
        _check_arch_flags_match(checkpoint, Namespace(attn_scope='legacy_head'), 'ckpt.pt')


def test_resume_with_matching_architecture_is_allowed():
    from task.kermttrainer import _check_arch_flags_match

    checkpoint = legacy_checkpoint_args()
    checkpoint.attn_scope = 'graph_node'

    _check_arch_flags_match(checkpoint, Namespace(attn_scope='graph_node'), 'ckpt.pt')


def test_resuming_a_legacy_checkpoint_with_legacy_args_is_allowed():
    """A checkpoint predating the flags was trained with the legacy behaviour."""
    from task.kermttrainer import _check_arch_flags_match

    _check_arch_flags_match(legacy_checkpoint_args(), Namespace(), 'ckpt.pt')


def test_resuming_a_legacy_checkpoint_with_a_new_flag_raises():
    """Turning a correction on mid-run changes the architecture and must not be silent."""
    from task.kermttrainer import _check_arch_flags_match

    with pytest.raises(ValueError, match='attn_scope'):
        _check_arch_flags_match(legacy_checkpoint_args(),
                                Namespace(attn_scope='graph_node'), 'ckpt.pt')


def test_extract_embeddings_seeds_the_flags_for_legacy_checkpoints():
    """Extraction must reproduce the architecture the weights were trained with."""
    import inspect

    import task.extract_embeddings as extract

    source = inspect.getsource(extract)
    assert 'get_legacy_arch_defaults()' in source, \
        'extract_embeddings must seed the encoder-correction flags for old checkpoints'


def test_extract_embeddings_featurizes_a_cuik_trained_checkpoint_with_rdkit(tmp_path):
    """A checkpoint saved with cuik-molmaker featurization on must still extract (it used to raise)."""
    import torch

    import task.extract_embeddings as extract

    checkpoint = tmp_path / 'cuik_trained.pt'
    torch.save({'args': Namespace(hidden_size=32, use_cuikmolmaker_featurization=True),
                'state_dict': {'kermt.unused': torch.zeros(1)}}, checkpoint)

    _, _, args = extract.load_encoder_from_checkpoint(str(checkpoint), device='cpu')

    assert args.use_cuikmolmaker_featurization is False
    extract.smiles_to_graph_batch(['CCO', 'c1ccccc1N'], args)


def test_agent_pretrain_launcher_forwards_the_flags():
    """A continue-pretrain that dropped these flags would silently change architecture."""
    import skills._shared.scripts.run_pretrain_local as launcher

    for key in get_legacy_arch_defaults():
        assert key in launcher.ARCH_FLAGS_FROM_CKPT
        assert key in launcher.ENCODER_FIX_LEGACY_DEFAULTS

    assert launcher.ENCODER_FIX_LEGACY_DEFAULTS == get_legacy_arch_defaults(), \
        'the launcher mirror has drifted from kermt.util.utils.get_legacy_arch_defaults()'


def _zero_pad_row_seen_by_pretrain(arch):
    """What pretrain_ddp.py would receive for zero_pad_row from the agent launcher's argv."""
    from argparse import ArgumentParser
    from pathlib import Path

    import skills._shared.scripts.run_pretrain_local as launcher
    from kermt.util.parsing import add_encoder_fix_args

    manifest = {"outputs": {"train_dir": "t", "val_dir": "v", "atom_vocab": "a",
                            "bond_vocab": "b", "smiles_vocab": "s"}}
    argv = launcher._build_argv(world_size=1, gpus_str="0", out_dir=Path("/tmp/x"),
                                manifest=manifest, model_type="grover_base",
                                pretrain_mode="vocab", arch=arch, applied={})
    flags = [a for a in argv if a in ("--zero_pad_row", "--no-zero_pad_row")]
    parser = ArgumentParser()
    add_encoder_fix_args(parser)
    return parser.parse_args(flags).zero_pad_row


_ARCH = {"hidden_size": 800, "depth": 6, "num_attn_head": 4, "activation": "PReLU",
         "backbone": "gtrans", "embedding_output_type": "both", "self_attention": False}


@pytest.mark.parametrize("trained_with", [False, True])
def test_agent_continue_pretrain_keeps_the_checkpoints_zero_pad_row(trained_with):
    """
    A continue-pretrain must train with the checkpoint's zero_pad_row. The launcher used to
    emit only --zero_pad_row (never --no-zero_pad_row), so a checkpoint trained with it off --
    every one before 2026-09-23, including the released v2.0 -- fell through to the argparse
    default (ON) and silently continued under different maths.
    """
    assert _zero_pad_row_seen_by_pretrain({**_ARCH, "zero_pad_row": trained_with}) is trained_with


def test_agent_continue_pretrain_of_a_ckpt_predating_the_flag_keeps_it_off():
    import skills._shared.scripts.run_pretrain_local as launcher

    arch = launcher._backfill_encoder_fix_defaults(dict(_ARCH))   # no zero_pad_row recorded
    assert _zero_pad_row_seen_by_pretrain(arch) is False


def test_agent_pretrain_from_scratch_gets_zero_pad_row_on():
    """New pretrains use the fix (develop's default since 2026-09-18), stated in the defaults."""
    import json
    from pathlib import Path

    import skills._shared.scripts.run_pretrain_local as launcher

    root = Path(launcher.__file__).resolve().parents[1]
    defaults = json.loads((root / "config" / "defaults_pretrain.json").read_text())["arch"]
    arch = launcher._backfill_encoder_fix_defaults(
        {k: defaults.get(k) for k in launcher.ARCH_FLAGS_FROM_CKPT})
    assert _zero_pad_row_seen_by_pretrain(arch) is True
