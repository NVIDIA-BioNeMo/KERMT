# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Guard tests for the encoder/head optimiser split and the Noam warmup.

  1. build_optimizer builds two param groups for KermtFinetuneTask -- the pretrained encoder at
     init_lr * fine_tune_coff and the finetuning head at init_lr. NoamLR applies lr_coff to param
     group fine_tune_param_idx (0), so group 0 must be the encoder and the two groups must be
     disjoint, or a coefficient below 1.0 would scale the heads too.

  2. NoamLR ramps from init_lr to max_lr, so init_lr == max_lr makes linear_increment exactly
     zero and the warmup is a flat segment.

The tests below pin the split, the coefficient's effect, and the ramp, and pin the flat
behaviour too so that the distinction stays visible rather than being rediscovered.
"""
from argparse import Namespace

import pytest
import torch

from kermt.model.models import KermtFinetuneTask
from kermt.util.scheduler import NoamLR
from kermt.util.utils import build_model, build_optimizer, get_head_param_names

NUM_TASKS = 3


def _tiny_args(fine_tune_coff=1.0):
    """A minimal finetune Namespace that builds a small model on CPU."""
    return Namespace(
        parser_name='finetune', num_tasks=NUM_TASKS,
        dataset_type='regression', hidden_size=16, depth=2, dropout=0.0, activation='ReLU',
        undirected=False, dense=False, bias=False, backbone='gtrans',
        embedding_output_type='both', num_attn_head=2, num_mt_block=1, self_attention=False,
        attn_hidden=4, attn_out=8, features_size=4, features_dim=4, features_only=False,
        ffn_hidden_size=8, ffn_num_layers=2, ffn_num_task_specific_layers=0,
        ffn_task_specific_hidden_size=None, task_groups=None, cuda=False, bond_drop_rate=0.0,
        distinct_init=False, weight_decay=0.0, init_lr=1e-4, fine_tune_coff=fine_tune_coff)


@pytest.fixture
def task_model():
    torch.manual_seed(0)
    return build_model(_tiny_args())


def test_head_names_exclude_the_backbone(task_model):
    """Every kermt.* tensor is encoder; the FFN trunks are not."""
    assert isinstance(task_model, KermtFinetuneTask)
    head = set(get_head_param_names(task_model))
    allp = {n for n, _ in task_model.named_parameters()}
    assert head, "head group must not be empty"
    assert not any("kermt" in n for n in head)
    for prefix in ("mol_atom_from_atom_ffn", "mol_atom_from_bond_ffn"):
        assert any(n.startswith(prefix) for n in head), f"{prefix} missing from head group"
    base = allp - head
    assert base and all("kermt" in n for n in base)
    assert base | head == allp


def test_build_optimizer_makes_two_disjoint_groups(task_model):
    opt = build_optimizer(task_model, _tiny_args(fine_tune_coff=0.3))
    assert len(opt.param_groups) == 2
    enc, head = opt.param_groups[0]['params'], opt.param_groups[1]['params']
    ids_enc, ids_head = {id(p) for p in enc}, {id(p) for p in head}
    assert not (ids_enc & ids_head), "a parameter appears in both groups"
    assert ids_enc | ids_head == {id(p) for p in task_model.parameters()}
    # Group 0 must be the ENCODER: NoamLR scales fine_tune_param_idx=0 by fine_tune_coff.
    assert sum(p.numel() for p in enc) > sum(p.numel() for p in head)


def test_empty_head_group_raises():
    """An unrecognised wrapper must fail loudly rather than scale the whole model."""
    torch.manual_seed(0)
    model = build_model(_tiny_args())
    import kermt.util.utils as U
    orig = U.get_head_param_names
    U.get_head_param_names = lambda m: []
    try:
        with pytest.raises(ValueError, match="EMPTY"):
            build_optimizer(model, _tiny_args())
    finally:
        U.get_head_param_names = orig


def _sched(coff, init_lr=1e-5, max_lr=1e-4, warmup=10, total=100, steps=20):
    """A NoamLR over two dummy param groups, mirroring build_optimizer's ordering."""
    a = torch.nn.Parameter(torch.zeros(1))
    b = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([{'params': [a]}, {'params': [b]}], lr=init_lr)
    return NoamLR(optimizer=opt, warmup_epochs=warmup, total_epochs=total, steps_per_epoch=steps,
                  init_lr=init_lr, max_lr=max_lr, final_lr=2e-5, fine_tune_coff=coff), opt


@pytest.mark.parametrize("coff", [1.0, 0.3, 0.1])
def test_coefficient_scales_only_the_encoder_group(coff):
    """group0 (encoder) is coff x group1 (head) at every step, warmup and decay alike."""
    sched, opt = _sched(coff)
    for _ in range(500):
        sched.step()
        enc, head = opt.param_groups[0]['lr'], opt.param_groups[1]['lr']
        assert enc == pytest.approx(coff * head, rel=1e-12)


def test_warmup_ramps_when_init_lr_is_below_max_lr():
    sched, opt = _sched(1.0, init_lr=1e-5, max_lr=1e-4, warmup=10, steps=20)
    sched.step(1)
    assert opt.param_groups[1]['lr'] < 2e-5, "should start near init_lr"
    sched.step(10 * 20)                                    # end of warmup
    assert opt.param_groups[1]['lr'] == pytest.approx(1e-4, rel=1e-9)
    sched.step(10 * 20 + 1)                                # decay has begun
    assert opt.param_groups[1]['lr'] < 1e-4


def test_warmup_is_flat_when_init_lr_equals_max_lr():
    """The historical init_lr == max_lr configuration. Pinned so the distinction stays visible."""
    sched, opt = _sched(1.0, init_lr=1e-4, max_lr=1e-4, warmup=2, steps=20)
    lrs = []
    for s in range(1, 2 * 20 + 1):
        sched.step(s)
        lrs.append(opt.param_groups[1]['lr'])
    assert all(lr == pytest.approx(1e-4, rel=1e-12) for lr in lrs)


def test_split_is_a_no_op_at_coff_one_end_to_end():
    """The two-group split must not move a single weight at fine_tune_coff = 1.0."""
    def run(two_group):
        torch.manual_seed(0)
        m = build_model(_tiny_args(fine_tune_coff=1.0))
        a = _tiny_args(fine_tune_coff=1.0)
        # fused=True on both sides: build_optimizer always builds fused now, and fused vs.
        # non-fused Adam are never bit-identical (different kernel execution path), which is
        # orthogonal to what this test checks (does the two-group split move anything).
        opt = (build_optimizer(m, a) if two_group else
               torch.optim.Adam(m.parameters(), lr=a.init_lr, weight_decay=a.weight_decay, fused=True))
        sch = NoamLR(optimizer=opt, warmup_epochs=2.0, total_epochs=100, steps_per_epoch=20,
                     init_lr=1e-4, max_lr=1e-4, final_lr=2e-5, fine_tune_coff=1.0)
        g = torch.Generator().manual_seed(7)
        for _ in range(25):
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g)
            opt.step()
            sch.step()
            opt.zero_grad()
        return {n: p.detach().clone() for n, p in m.named_parameters()}

    old, new = run(False), run(True)
    assert old.keys() == new.keys()
    for k in old:
        assert torch.equal(old[k], new[k]), f"{k} moved when the split should be inert"


def test_coff_one_matches_a_single_group_schedule():
    """The ablatability contract: at fine_tune_coff = 1.0 the two-group split changes nothing.

    Adam updates each parameter from its own gradient and state, so partitioning the same
    parameters into two groups that follow an identical schedule is a no-op.
    """
    two, opt2 = _sched(1.0, init_lr=1e-4, max_lr=1e-4, warmup=2, steps=20)
    p = torch.nn.Parameter(torch.zeros(1))
    opt1 = torch.optim.Adam([{'params': [p]}], lr=1e-4)
    one = NoamLR(optimizer=opt1, warmup_epochs=2, total_epochs=100, steps_per_epoch=20,
                 init_lr=1e-4, max_lr=1e-4, final_lr=2e-5, fine_tune_coff=1.0)
    for s in range(1, 300):
        two.step(s)
        one.step(s)
        assert opt2.param_groups[0]['lr'] == pytest.approx(opt1.param_groups[0]['lr'], rel=1e-12)
        assert opt2.param_groups[1]['lr'] == pytest.approx(opt1.param_groups[0]['lr'], rel=1e-12)
