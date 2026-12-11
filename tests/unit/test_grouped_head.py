# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Guard tests for the GROUPED FFN head: --task_groups / --ffn_num_task_specific_layers /
--ffn_task_specific_hidden_size.

The machinery shipped in 37dbb70 and was switched on exactly once (hp4's groups_2d6 arm). Nothing
in the suite exercised it, and two defects were live the whole time -- both of the kind that
trains to completion and reports plausible numbers:

  1. The three arguments were absent from get_model_args(), so they did not travel in the
     checkpoint. Every caller whose parser DEFINES them -- `finetune --checkpoint_path <finetune
     ckpt>`, i.e. LP-FT stage 2, and `eval` -- rebuilt a ts=0 head from the argparse defaults.
     load_checkpoint then reported the checkpoint's head tensors missing or mismatched and SKIPPED
     them at debug level, with no hard "did not restore" raise. The result
     was a randomly initialised head that trained and scored without complaint.

  2. The only structural assertion was `num_tasks == sum(tasks_per_group.values())`. Since the
     values of Counter(task_groups) always sum to len(task_groups), that is a LENGTH check --
     useful, and kept -- but the invariant that actually matters went unchecked: the head hstacks
     one block per group and is matched to targets by POSITION, so a group split across
     non-adjacent task columns silently scores the wrong endpoints.

test_task_specific_round_trip_restores_every_head_tensor fails without fix 1;
test_non_contiguous_group_is_refused fails without fix 2.
"""
from argparse import Namespace

import pytest
import torch

from kermt.util.utils import (build_model, build_optimizer, get_head_param_names,
                              load_checkpoint, save_checkpoint)

NUM_TASKS = 8
H = 12
# {scored_i, aux_i} pairing against a paired-order table.
PAIRED = [0, 0, 1, 1, 2, 2, 3, 3]


def _args(task_groups=PAIRED, ts_layers=2, ts_hidden=H, num_tasks=NUM_TASKS,
          fine_tune_coff=1.0):
    """A minimal absolute-arm finetune Namespace that builds a small model on CPU."""
    return Namespace(
        parser_name='finetune', num_tasks=num_tasks,
        dataset_type='regression', hidden_size=16, depth=2, dropout=0.0, activation='ReLU',
        undirected=False, dense=False, bias=False, backbone='gtrans',
        embedding_output_type='both', num_attn_head=2, num_mt_block=1, self_attention=False,
        attn_hidden=4, attn_out=8, features_size=4, features_dim=4, features_only=False,
        ffn_hidden_size=8, ffn_num_layers=2,
        ffn_num_task_specific_layers=ts_layers, ffn_task_specific_hidden_size=ts_hidden,
        task_groups=task_groups, cuda=False, bond_drop_rate=0.0, distinct_init=False,
        weight_decay=0.0, init_lr=1e-4, fine_tune_coff=fine_tune_coff)


@pytest.fixture
def grouped_model():
    torch.manual_seed(0)
    return build_model(_args())


# --------------------------------------------------------------------------- structure

def test_four_groups_of_two_build_four_modules_per_branch(grouped_model):
    """8 tasks paired into 4 groups gives 4 group modules, not 8 and not 1."""
    for branch in ('mol_atom_from_atom_ffn_task_specific',
                   'mol_atom_from_bond_ffn_task_specific'):
        mods = getattr(grouped_model, branch)
        assert mods is not None, f"{branch} was not built"
        assert len(mods) == 4, f"{branch} has {len(mods)} groups, expected 4"
        # Each group's terminal Linear emits its OWN two tasks. That last matrix is the per-task
        # output projection: Linear(H, 2) has one independent row per task, so it is the same
        # function class, parameter count and gradient as two Linear(H, 1) heads.
        assert mods[0][-1].out_features == 2


def test_group_index_records_which_columns_share_a_tier(grouped_model):
    """The pairing must be {task 0,1}, {2,3}, {4,5}, {6,7} -- adjacent columns, not strided."""
    assert grouped_model.group_index == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_group_blocks_land_on_their_own_task_columns(grouped_model):
    """The invariant the contiguity guard exists to protect, exercised through the real code path.

    _run_readout_branch hstacks one block per group in `groups` order and nothing downstream
    re-checks the mapping -- the loss, the metrics and the bounds side-car are all positional. So
    group g's outputs MUST land on exactly the task columns g owns. Here each group module is
    replaced by one that emits a constant identifying itself, and the assembled row is checked
    against group_index.
    """
    import torch.nn as nn

    class Tag(nn.Module):
        """Emits [10*g, 10*g + 1] regardless of input, so a block is identifiable by position."""
        def __init__(self, g, width):
            super().__init__()
            self.out = torch.tensor([[10.0 * g + j for j in range(width)]])

        def forward(self, x):
            return self.out.expand(x.shape[0], -1)

    tagged = nn.ModuleList([Tag(g, len(idx))
                            for g, idx in enumerate(grouped_model.group_index)])
    class PassThrough(nn.Module):                            # stub the pooling
        def forward(self, emb, scope):
            return emb

    grouped_model.readout = PassThrough()
    out = grouped_model._run_readout_branch(
        'atom_from_atom', nn.Identity(), tagged,
        {'atom_from_atom': torch.zeros(3, H)}, None, None, None)

    assert out.shape == (3, NUM_TASKS)
    for g, idx in enumerate(grouped_model.group_index):
        for j, col in enumerate(idx):
            assert out[0, col].item() == 10 * g + j, (
                f"group {g}'s output {j} landed on column {col}, which belongs elsewhere")


def test_ungrouped_still_gives_one_group_per_task():
    """task_groups=None must keep the historical per-task behaviour."""
    torch.manual_seed(0)
    m = build_model(_args(task_groups=None))
    assert len(m.mol_atom_from_atom_ffn_task_specific) == NUM_TASKS
    assert m.group_index == [[i] for i in range(NUM_TASKS)]


# --------------------------------------------------------------------------- the real invariant

def test_non_contiguous_group_is_refused():
    """`0 1 2 3 0 1 2 3` against a blocked-order table is the natural thing to type and is wrong.

    The head emits one block per group in first-seen order and is matched to targets by position,
    so this grouping would pair the first two scored tasks with each other and score the wrong
    endpoints. It must fail at construction, not after training.
    """
    with pytest.raises(ValueError, match="contiguous"):
        build_model(_args(task_groups=[0, 1, 2, 3, 0, 1, 2, 3]))


def test_wrong_length_task_groups_is_refused():
    with pytest.raises(ValueError, match="one entry per task column"):
        build_model(_args(task_groups=[0, 0, 1, 1]))


# --------------------------------------------------------------------------- optimiser split

def test_group_tiers_are_head_parameters_not_encoder(grouped_model):
    """Every task-specific tensor must be in the HEAD group.

    get_head_param_names splits by name ('kermt' not in name), so this holds with no code change --
    the test pins it. If these ever fell into the encoder group, --fine_tune_coff would scale them
    and the linear probe (coff 0.0) would freeze the tiers it exists to train.
    """
    head = set(get_head_param_names(grouped_model))
    ts = [n for n, _ in grouped_model.named_parameters() if 'ffn_task_specific' in n]
    assert ts, "no task-specific parameters were built"
    assert set(ts) <= head


def test_probe_leaves_every_group_tier_trainable():
    """--fine_tune_coff 0.0 freezes the encoder only; the whole head, tiers included, still trains."""
    torch.manual_seed(0)
    model = build_model(_args(fine_tune_coff=0.0))
    build_optimizer(model, _args(fine_tune_coff=0.0))
    ts = [(n, p) for n, p in model.named_parameters() if 'ffn_task_specific' in n]
    assert ts
    assert all(p.requires_grad for _, p in ts)


# --------------------------------------------------------------------------- checkpoint round trip

def test_task_specific_round_trip_restores_every_head_tensor(tmp_path):
    """LP-FT stage 2, in miniature: reload a grouped checkpoint WITHOUT restating the flags.

    This is the regression guard for the get_model_args() omission. Before the fix the reload
    silently built a ts=0 head, skipped all 32 task-specific tensors with a debug line, and
    returned a partly random model.
    """
    torch.manual_seed(0)
    args = _args()
    model = build_model(args)
    ckpt = tmp_path / 'best_model.pt'
    save_checkpoint(str(ckpt), model, scaler=None, features_scaler=None, args=args)

    # The defaults a fresh `finetune --checkpoint_path ...` would supply: no head flags at all.
    naive = _args(task_groups=None, ts_layers=0, ts_hidden=None)
    reloaded, _ = load_checkpoint(str(ckpt), current_args=naive)

    assert naive.task_groups == PAIRED, "task_groups did not travel in the checkpoint"
    assert naive.ffn_num_task_specific_layers == 2
    assert naive.ffn_task_specific_hidden_size == H
    assert len(reloaded.mol_atom_from_atom_ffn_task_specific) == 4

    before = dict(model.named_parameters())
    for name, p in reloaded.named_parameters():
        if 'ffn_task_specific' in name:
            assert torch.equal(p, before[name]), f"{name} was not restored"


def test_mismatched_head_geometry_raises_rather_than_randomising(tmp_path):
    """A finetune checkpoint that cannot fully populate the head must be refused, not patched up.

    Belt-and-braces to the get_model_args fix: it catches the same class of failure whatever the
    cause (a --keep_cli_args that changed the readout, a hand-written resume command). The
    pretrained-backbone case -- checkpoint carries no head at all -- must stay unaffected, which
    is what test_task_specific_round_trip's sibling below pins.
    """
    torch.manual_seed(0)
    args = _args()
    model = build_model(args)
    ckpt = tmp_path / 'best_model.pt'
    save_checkpoint(str(ckpt), model, scaler=None, features_scaler=None, args=args)

    # Reproduce the pre-fix world exactly: grouped weights on disk, but the checkpoint's own args
    # do not record the geometry, so nothing overrides the caller's ts=0 defaults.
    blob = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    for k, v in (('task_groups', None), ('ffn_num_task_specific_layers', 0),
                 ('ffn_task_specific_hidden_size', None)):
        setattr(blob['args'], k, v)
    torch.save(blob, str(ckpt))

    with pytest.raises(ValueError, match="head tensor"):
        load_checkpoint(str(ckpt), current_args=_args(task_groups=None, ts_layers=0,
                                                      ts_hidden=None))


def test_partial_head_restore_can_be_opted_into(tmp_path):
    """The escape hatch, for deliberate cross-config transfer where the head SHOULD be re-init."""
    torch.manual_seed(0)
    args = _args()
    model = build_model(args)
    ckpt = tmp_path / 'best_model.pt'
    save_checkpoint(str(ckpt), model, scaler=None, features_scaler=None, args=args)
    blob = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    for k, v in (('task_groups', None), ('ffn_num_task_specific_layers', 0),
                 ('ffn_task_specific_hidden_size', None)):
        setattr(blob['args'], k, v)
    torch.save(blob, str(ckpt))

    naive = _args(task_groups=None, ts_layers=0, ts_hidden=None)
    naive.allow_partial_head_restore = True
    reloaded, _ = load_checkpoint(str(ckpt), current_args=naive)
    assert reloaded.mol_atom_from_atom_ffn_task_specific is None


def test_pretrained_backbone_with_no_head_is_still_loadable(tmp_path):
    """The guard must not fire on the normal case -- a backbone has no finetune head, so every head
    tensor being 'unrestored' is expected. This is the first stage of EVERY absolute cell.

    The backbone here reproduces the shape of the real one rather than an idealised
    encoder-only dict. `~/adme/models/pretraining_hf/last_checkpoint.pt` is a CMIM hybrid
    checkpoint: KermtHybridTask holds a KERMTLatentDistribution that builds its own Readout, so
    the file carries `latent_dist.readout.cached_zero_vector` -- and load_checkpoint strips the
    `latent_dist.` prefix, turning it into `readout.cached_zero_vector`.

    A first version of the guard armed on a 'readout.' prefix and therefore classified that
    backbone as a finetune checkpoint, refusing to load it. That aborted every absolute run in
    the repo, not just the grouped-head arms. An earlier version of THIS test synthesised the
    backbone from `kermt.`-prefixed keys only and passed straight through the bug.
    """
    torch.manual_seed(0)
    args = _args()
    model = build_model(args)
    ckpt = tmp_path / 'backbone.pt'
    state = {k: v for k, v in model.state_dict().items() if k.startswith('kermt.')}
    state['latent_dist.readout.cached_zero_vector'] = torch.zeros(args.hidden_size)
    torch.save({'args': args, 'state_dict': state,
                'data_scaler': None, 'features_scaler': None}, str(ckpt))
    reloaded, _ = load_checkpoint(str(ckpt), current_args=_args())
    assert reloaded is not None
    # And the head really is fresh, i.e. the load did not quietly restore something.
    assert len(reloaded.mol_atom_from_atom_ffn_task_specific) == 4


def test_real_pretrain_backbone_loads(tmp_path):
    """The same case against the ACTUAL production backbone, when it is on this machine.

    The synthetic test above encodes what we believe the backbone looks like; this one checks the
    belief. Skipped rather than failed when the file is absent, so the suite still runs anywhere.
    """
    import os
    real = os.path.expanduser('~/adme/models/pretraining_hf/last_checkpoint.pt')
    if not os.path.exists(real):
        pytest.skip('production backbone not present on this machine')
    blob = torch.load(real, map_location='cpu', weights_only=False)
    keys = [k.replace('latent_dist.', '') for k in blob['state_dict']]
    assert not any(k.startswith(('mol_atom_from_atom_ffn', 'mol_atom_from_bond_ffn')) for k in keys), \
        'the real backbone carries finetune-head keys; the guard would arm on it'
