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
Interactions between the encoder-correction flags, through the whole GTransEncoder.

The per-flag tests live in test_layers_attention.py and mostly exercise a single MTBlock.
These run the real encoder instead, because several things only exist at that level: the
atom and bond views are built with *different* attached-feature widths, the pointwise
feed-forward does one more neighbour aggregation after the attention, and the padding row
is read by both. A flag can be individually correct and still break another one here.
"""
import itertools

import pytest
import torch

from kermt.model.layers import GTransEncoder
from tests.unit.test_layers_attention import make_args, make_batch

HIDDEN = 32
# Deliberately includes a single-heavy-atom molecule, which contributes zero bonds.
SMILES = ['CCO', 'c1ccccc1N', 'C', 'CC(=O)OC']

ALL_COMBOS = list(itertools.product(
    ['legacy_head', 'graph_node'],
    ['per_mpn', 'per_head', 'per_block'],
    [False, True],   # zero_pad_row
    [False, True],   # attach_fea
    [False, True],   # encode_dyn_depth
))


def build_encoder(attn_scope='legacy_head', dyn_depth_share='per_mpn', zero_pad_row=False,
                  attach_fea=False, encode_dyn_depth=False, trained_like=False, seed=0,
                  res_connection=False):
    """Build a GTransEncoder in eval mode with the given flag combination.

    attn_scope and res_connection are GTransEncoder constructor arguments, not read from
    args, so they must be passed explicitly (as KERMTEmbedding does). Setting them only on
    args silently builds legacy_head blocks without a residual.
    """
    args = make_args(hidden_size=HIDDEN, attn_scope=attn_scope,
                     dyn_depth_share=dyn_depth_share, zero_pad_row=zero_pad_row,
                     attach_fea=attach_fea, encode_dyn_depth=encode_dyn_depth)
    probe = make_batch(SMILES, args)
    torch.manual_seed(seed)
    encoder = GTransEncoder(args, hidden_size=HIDDEN, edge_fdim=probe[1].shape[1],
                            node_fdim=probe[0].shape[1], num_attn_head=4, num_mt_block=1,
                            embedding_output_type='both', cuda=False,
                            attn_scope=attn_scope, res_connection=res_connection)
    if trained_like:
        # A freshly initialised LayerNorm has bias 0, which makes the padding row zero by
        # accident and hides the leak completely. Real checkpoints have non-zero biases.
        for module in encoder.modules():
            if isinstance(module, torch.nn.LayerNorm):
                torch.nn.init.constant_(module.bias, 0.3)
            if hasattr(module, 'depth_gain'):
                torch.nn.init.constant_(module.depth_gain, 0.4)
    # .cuda is a bool attribute on GTransEncoder, shadowing nn.Module.cuda().
    return encoder.to('cpu').eval(), args


def encode(encoder, smiles, args):
    """Return the four readouts as a flat tuple."""
    with torch.no_grad():
        (atom_from_atom, bond_from_atom), (atom_from_bond, bond_from_bond) = \
            encoder(make_batch(smiles, args))
    return atom_from_atom, atom_from_bond, bond_from_atom, bond_from_bond


@pytest.mark.parametrize('combo', ALL_COMBOS, ids=lambda c: '-'.join(str(x) for x in c))
def test_every_flag_combination_produces_finite_output_of_the_right_shape(combo):
    """No combination may NaN, crash, or silently change an output shape."""
    encoder, args = build_encoder(*combo)
    batch = make_batch(SMILES, args)
    n_atoms, n_bonds = batch[0].shape[0], batch[1].shape[0]

    atom_from_atom, atom_from_bond, bond_from_atom, bond_from_bond = \
        encode(encoder, SMILES, args)

    for name, out, rows in [('atom_from_atom', atom_from_atom, n_atoms),
                            ('atom_from_bond', atom_from_bond, n_atoms),
                            ('bond_from_atom', bond_from_atom, n_bonds),
                            ('bond_from_bond', bond_from_bond, n_bonds)]:
        assert out.shape == (rows, HIDDEN), name
        assert torch.isfinite(out).all(), name


@pytest.mark.parametrize('zero_pad_row', [False, True])
def test_zero_pad_row_decides_whether_a_molecule_depends_on_its_batch_mates(zero_pad_row):
    """
    The padding leak makes a molecule's embedding depend on what it is batched with.

    Row 0 is the reserved padding row that neighbour lists are padded with, and every
    projection ends in a LayerNorm whose bias makes it non-zero. Each atom therefore
    absorbs (widest atom in batch - own degree) copies of that bias -- and "widest atom in
    the batch" is a property of the batch, not of the molecule.

    On the released checkpoint this is worth ~9% of the atom-embedding signal, so it is not
    a rounding-level concern. --zero_pad_row removes it exactly.
    """
    encoder, args = build_encoder(zero_pad_row=zero_pad_row, trained_like=True)

    alone = encode(encoder, ['CCO'], args)[0]
    batched = encode(encoder, ['CCO', 'c1ccccc1N', 'CC(=O)OC'], args)[0][:alone.shape[0]]
    drift = (alone - batched).abs().max().item()

    if zero_pad_row:
        assert drift == 0.0, 'padding still leaks somewhere'
    else:
        assert drift > 1e-3, \
            'expected the inherited batch-dependence; has the padding row become zero?'


def test_attach_fea_gives_each_view_the_other_views_feature_width():
    """
    The atom view attaches bond features and the bond view attaches atom features, at their
    raw widths -- MTBlock only projects its own view. Getting this pairing backwards is a
    shape error at the first W_h, and it can only be caught at encoder level because that
    is where edge_fdim and node_fdim are chosen.
    """
    encoder, args = build_encoder(attach_fea=True)
    batch = make_batch(SMILES, args)
    atom_fdim, bond_fdim = batch[0].shape[1], batch[1].shape[1]

    assert encoder.node_blocks[0].heads[0].mpn_q.W_h.in_features == HIDDEN + bond_fdim
    assert encoder.edge_blocks[0].heads[0].mpn_q.W_h.in_features == HIDDEN + atom_fdim


@pytest.mark.parametrize('dyn_depth_share', ['per_mpn', 'per_block'])
@pytest.mark.parametrize('zero_pad_row,attach_fea,encode_dyn_depth',
                         list(itertools.product([False, True], repeat=3)))
def test_graph_node_never_leaks_across_molecules(dyn_depth_share, zero_pad_row, attach_fea,
                                                 encode_dyn_depth):
    """
    Scale every other molecule's features by a million; the first molecule must not move.

    The packed batch has no molecule axis, so a masking or indexing slip in the padded
    gather would leak across molecules. Run under each combination of the other flags,
    because any of them could disturb the segment boundaries.
    """
    encoder, args = build_encoder(attn_scope='graph_node', dyn_depth_share=dyn_depth_share,
                                  zero_pad_row=zero_pad_row, attach_fea=attach_fea,
                                  encode_dyn_depth=encode_dyn_depth, trained_like=True)
    pair = ['CCO', 'c1ccccc1N']
    n_rows = make_batch(['CCO'], args)[0].shape[0]
    baseline = encode(encoder, pair, args)[0][:n_rows]

    batch = list(make_batch(pair, args))
    batch[0] = batch[0].clone()
    batch[0][n_rows:] *= 1e6
    with torch.no_grad():
        (perturbed, _), _ = encoder(tuple(batch))

    assert torch.equal(perturbed[:n_rows], baseline), \
        'the first molecule moved when unrelated molecules did'


@pytest.mark.parametrize('attn_scope', ['legacy_head', 'graph_node'])
@pytest.mark.parametrize('res_connection', [False, True])
def test_build_encoder_really_builds_the_requested_blocks(attn_scope, res_connection):
    """Guards the helper itself: every test here relies on it honouring both flags."""
    encoder, _ = build_encoder(attn_scope=attn_scope, res_connection=res_connection)
    blocks = list(encoder.edge_blocks) + list(encoder.node_blocks)
    assert {b.attn_scope for b in blocks} == {attn_scope}
    assert {b.res_connection for b in blocks} == {res_connection}


@pytest.mark.parametrize('attn_scope', ['legacy_head', 'graph_node'])
def test_res_connection_off_is_identical_to_not_passing_it(attn_scope):
    """Default off must reproduce every existing checkpoint's maths exactly."""
    explicit, args = build_encoder(attn_scope=attn_scope, res_connection=False, trained_like=True)
    probe = make_batch(SMILES, args)
    torch.manual_seed(0)
    implicit = GTransEncoder(args, hidden_size=HIDDEN, edge_fdim=probe[1].shape[1],
                             node_fdim=probe[0].shape[1], num_attn_head=4, num_mt_block=1,
                             embedding_output_type='both', cuda=False, attn_scope=attn_scope)
    implicit.load_state_dict(explicit.state_dict())
    implicit = implicit.to('cpu').eval()
    for a, b in zip(encode(explicit, SMILES, args), encode(implicit, SMILES, args)):
        assert torch.equal(a, b)


@pytest.mark.parametrize('attn_scope', ['legacy_head', 'graph_node'])
def test_res_connection_changes_the_output_without_changing_parameters(attn_scope):
    """On adds the block input back; it adds no parameters, so the same weights load."""
    off, args = build_encoder(attn_scope=attn_scope, res_connection=False, trained_like=True)
    on, _ = build_encoder(attn_scope=attn_scope, res_connection=True, trained_like=True)
    assert off.state_dict().keys() == on.state_dict().keys()
    on.load_state_dict(off.state_dict())
    outs_off, outs_on = encode(off, SMILES, args), encode(on, SMILES, args)
    assert any(not torch.allclose(a, b) for a, b in zip(outs_off, outs_on))
    for out in outs_on:
        assert torch.isfinite(out).all()


def _mean_within_molecule_cosine(encoder, args, smiles):
    """Mean pairwise cosine between the atoms of each molecule, at the last node block."""
    captured = {}
    hook = encoder.node_blocks[-1].register_forward_hook(
        lambda module, inputs, output: captured.__setitem__('atoms', output[0][0]))
    values = []
    for smi in smiles:
        encode(encoder, [smi], args)
        atoms = torch.nn.functional.normalize(captured['atoms'][1:], dim=1)  # row 0 = padding
        n = atoms.shape[0]
        values.append(((atoms @ atoms.T).sum() - n) / (n * (n - 1)))
    hook.remove()
    return torch.stack(values).mean().item()


def test_res_connection_keeps_graph_node_atoms_distinct():
    """
    The reason the flag exists. Without a residual, graph_node replaces each atom with a
    weighted average over its molecule, so the atoms of one molecule come out nearly
    identical; the residual keeps each atom's own representation. (Measured at hidden 800:
    mean within-molecule cosine 0.997 without, 0.763 with, vs 0.710 for legacy_head.)
    """
    molecules = ['CC(=O)Oc1ccccc1C(=O)O', 'CC(C)Cc1ccc(C(C)C(=O)O)cc1', 'O=C(O)CCc1ccccc1']
    without, args = build_encoder(attn_scope='graph_node', res_connection=False)
    with_res, _ = build_encoder(attn_scope='graph_node', res_connection=True)
    with_res.load_state_dict(without.state_dict())
    assert (_mean_within_molecule_cosine(with_res, args, molecules)
            < _mean_within_molecule_cosine(without, args, molecules) - 0.05)

