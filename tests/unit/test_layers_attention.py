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
Tests for the MTBlock graph-transformer attention.

Background: the attention KERMT inherited from tencent-ailab/grover does not compute what
the GROVER paper describes. MultiHeadedAttention is handed a
``(n_rows, num_attn_head, hidden)`` tensor, and since it takes ``query.size(0)`` as its
batch size, the *rows* (atoms or bonds) become the batch axis and the *heads* become the
sequence axis. The softmax therefore normalises over the num_attn_head MPN outputs of a
single node, and no node ever attends to any other node -- where the paper specifies a
dense |V|x|V| softmax over the atoms of each molecule.

``--attn_scope`` makes that switchable. These tests pin down both geometries, and pin the
legacy one bit-for-bit so the released checkpoints keep reproducing their current output.
"""
import math
from argparse import Namespace

import pytest
import torch
from torch.nn import functional as F

from kermt.data.molgraph import mol2graph
from kermt.model.layers import (
    DEPTH_ENCODING_BASE,
    Attention,
    Head,
    MTBlock,
    sinusoidal_depth_encoding,
)
from kermt.util.nn_utils import (
    build_segment_index,
    from_padded_segments,
    param_count_total,
    to_padded_segments,
)

HIDDEN_SIZE = 32
NUM_ATTN_HEAD = 4
DEPTH = 3
ATTN_SCOPES = ['legacy_head', 'graph_node']


def make_args(**overrides):
    """Build the minimal Namespace MTBlock, Head and mol2graph need."""
    args = Namespace(
        activation='ReLU',
        bias=False,
        depth=DEPTH,
        dropout=0.0,
        undirected=False,
        dense=False,
        hidden_size=HIDDEN_SIZE,
        num_attn_head=NUM_ATTN_HEAD,
        # mol2graph / MolGraph
        bond_drop_rate=0,
        no_cache=True,
        use_cuikmolmaker_featurization=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def make_batch(smiles, args=None):
    """Featurise a list of SMILES into the packed graph-batch tuple."""
    return mol2graph(list(smiles), {}, args or make_args()).get_components()


def make_block(args, atom_messages=True, seed=0):
    """Build a deterministic MTBlock in eval mode.

    eval() matters twice over: it disables dropout, and dyMPN's dynamic depth only fires
    while training, so the message-passing depth is pinned to args.depth.
    """
    probe = make_batch(['CCO'], args)
    torch.manual_seed(seed)
    block = MTBlock(
        args=args,
        num_attn_head=args.num_attn_head,
        input_dim=probe[0].shape[1] if atom_messages else probe[1].shape[1],
        hidden_size=args.hidden_size,
        activation=args.activation,
        dropout=args.dropout,
        bias=args.bias,
        atom_messages=atom_messages,
        cuda=False,
        attn_scope=getattr(args, 'attn_scope', 'legacy_head'),
        attached_fdim=probe[1].shape[1] if atom_messages else probe[0].shape[1],
    )
    return block.eval()


def run_block(block, batch):
    """Run one MTBlock and return the view it updates (f_atoms or f_bonds)."""
    with torch.no_grad():
        out_batch, _ = block(batch)
    return out_batch[0] if block.atom_messages else out_batch[1]


@pytest.fixture
def score_shapes(monkeypatch):
    """Record the shape of every attention score matrix computed."""
    shapes = []
    original = Attention.forward

    def recording_forward(self, query, key, value, mask=None, dropout=None):
        shapes.append(tuple(torch.matmul(query, key.transpose(-2, -1)).shape))
        return original(self, query, key, value, mask=mask, dropout=dropout)

    monkeypatch.setattr(Attention, 'forward', recording_forward)
    return shapes


# --------------------------------------------------------------------------------------
# build_segment_index
# --------------------------------------------------------------------------------------

def test_segment_index_covers_every_packed_row_exactly_once():
    """gather[mask] must be arange(n_rows) -- the property that lets rev skip a scatter."""
    f_atoms, _, _, _, _, a_scope, _, _ = make_batch(['CCO', 'c1ccccc1', 'CC(=O)O'])
    seg = build_segment_index(a_scope)

    covered = seg.gather[seg.mask.squeeze(1).squeeze(1).bool()]
    assert torch.equal(covered, torch.arange(f_atoms.shape[0]))
    assert seg.rev.shape[0] == f_atoms.shape[0]


def test_segment_index_round_trips():
    """Gathering to padded form and scattering back must be the identity."""
    f_atoms, _, _, _, _, a_scope, _, _ = make_batch(['CCO', 'c1ccccc1N', 'C'])
    seg = build_segment_index(a_scope)

    assert torch.equal(from_padded_segments(to_padded_segments(f_atoms, seg), seg), f_atoms)


def test_segment_index_handles_zero_bond_molecules():
    """Single-heavy-atom molecules have zero bonds; max_size must still be >= 1."""
    _, f_bonds, _, _, _, _, b_scope, _ = make_batch(['C', '[Na+]', 'O'])
    seg = build_segment_index(b_scope)

    assert seg.max_size >= 1
    # Only the prepended padding singleton is real: every molecule contributed no bonds.
    assert int(seg.mask.sum()) == 1
    assert torch.equal(from_padded_segments(to_padded_segments(f_bonds, seg), seg), f_bonds)


# --------------------------------------------------------------------------------------
# F1: what the softmax normalises over
# --------------------------------------------------------------------------------------

def test_legacy_head_scope_softmaxes_over_heads_not_nodes(score_shapes):
    """The inherited geometry: batch axis is rows, sequence axis is heads."""
    batch = make_batch(['CCO', 'c1ccccc1'])
    n_atoms = batch[0].shape[0]
    block = make_block(make_args(attn_scope='legacy_head'))

    run_block(block, batch)

    # (n_rows, inner_heads, num_attn_head, num_attn_head): one num_attn_head x
    # num_attn_head mixing matrix per atom, per inner head. Not a node-by-node matrix.
    assert score_shapes == [(n_atoms, NUM_ATTN_HEAD, NUM_ATTN_HEAD, NUM_ATTN_HEAD)]


def test_graph_node_scope_softmaxes_over_molecule_nodes(score_shapes):
    """The paper's geometry: batch axis is heads x molecules, sequence axis is nodes."""
    batch = make_batch(['CCO', 'c1ccccc1'])
    a_scope = batch[5]
    block = make_block(make_args(attn_scope='graph_node'))

    run_block(block, batch)

    # +1 segment for the packed padding row, which is attended as a singleton.
    n_segments = a_scope.shape[0] + 1
    max_atoms = int(a_scope[:, 1].max())
    assert score_shapes == [(NUM_ATTN_HEAD * n_segments, NUM_ATTN_HEAD, max_atoms, max_atoms)]


def test_legacy_path_matches_the_inherited_math_bit_for_bit():
    """
    Pin the default path against the inherited computation, spelled out here.

    This is the backward-compatibility guard: nvidia/NV-KERMT-70M-v2 and the local
    pretrain checkpoints must keep reproducing their current output exactly.
    """
    args = make_args()
    batch = make_batch(['CCO', 'c1ccccc1N'])
    block = make_block(args)
    attn = block.attn

    with torch.no_grad():
        f_atoms = block.dropout_layer(block.layernorm(block.act_func(block.W_i(batch[0]))))
        heads = [head(f_atoms, batch[1], batch[2], batch[7], batch[3], batch[4])
                 for head in block.heads]

        # Inherited: stack the per-head outputs on a new axis 1, then hand the result to a
        # stock (batch, seq, d_model) attention module -- which reads axis 0 (the atoms) as
        # the batch and axis 1 (the heads) as the sequence.
        queries, keys, values = [torch.cat([h[i].unsqueeze(1) for h in heads], dim=1)
                                 for i in range(3)]
        n_rows = queries.size(0)
        d_k = HIDDEN_SIZE // NUM_ATTN_HEAD
        q, k, v = [linear(x).view(n_rows, -1, NUM_ATTN_HEAD, d_k).transpose(1, 2)
                   for linear, x in zip(attn.linear_layers, (queries, keys, values))]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        x = torch.matmul(F.softmax(scores, dim=-1), v)
        x = x.transpose(1, 2).contiguous().view(n_rows, -1, HIDDEN_SIZE)
        expected = block.sublayer(None, block.W_o(attn.output_linear(x).view(n_rows, -1)))

    assert torch.equal(run_block(block, batch), expected)


def test_only_graph_node_scope_propagates_across_the_molecule():
    """
    Perturb a far-away atom and see whether a given atom notices.

    In a 20-carbon chain the two ends are 19 bonds apart, well beyond the message-passing
    receptive field, so under the inherited geometry the first atom cannot possibly see the
    last one. Under the paper's dense per-molecule attention it must.
    """
    chain = 'C' * 20
    outputs = {}
    for scope in ATTN_SCOPES:
        block = make_block(make_args(attn_scope=scope))
        batch = make_batch([chain])
        perturbed = list(batch)
        perturbed[0] = batch[0].clone()
        perturbed[0][-1] += 1.0  # last atom of the chain

        outputs[scope] = (run_block(block, batch)[1], run_block(block, tuple(perturbed))[1])

    baseline, perturbed_out = outputs['legacy_head']
    assert torch.equal(baseline, perturbed_out), \
        "legacy_head must be blind to atoms beyond the message-passing depth"

    baseline, perturbed_out = outputs['graph_node']
    assert not torch.allclose(baseline, perturbed_out), \
        'graph_node must let every atom of a molecule attend to every other'


@pytest.mark.parametrize('atom_messages', [True, False])
def test_graph_node_scope_is_molecule_isolated(atom_messages):
    """
    A molecule's output must not depend on which other molecules share its batch.

    The packed batch has no molecule axis, so a masking or indexing slip in the padded
    gather would leak across molecules -- silently, and only for some batch compositions.

    Note this cannot be asserted bitwise. Adding molecules changes both the padded width
    and the number of segments, so the attention matmul reduces over a different K and
    float addition is not associative. Measured drift is ~7e-7 against an O(1) signal,
    i.e. float32 epsilon. Hence the perturbation control below, which tests isolation
    directly rather than inferring it from approximate equality.
    """
    args = make_args(attn_scope='graph_node')
    block = make_block(args, atom_messages=atom_messages)
    companions = ['c1ccccc1N', 'CC(=O)OC']

    alone = run_block(block, make_batch(['CCO'], args))
    n_rows = alone.shape[0]
    batched = run_block(block, make_batch(['CCO'] + companions, args))[:n_rows]

    assert torch.allclose(alone, batched, atol=1e-5, rtol=0)

    # The decisive check: scale the OTHER molecules' input features by a million. If any
    # information crossed a molecule boundary this would explode. It must instead leave
    # CCO's rows untouched.
    view = 0 if atom_messages else 1
    perturbed = list(make_batch(['CCO'] + companions, args))
    perturbed[view] = perturbed[view].clone()
    perturbed[view][n_rows:] *= 1e6

    assert torch.equal(run_block(block, tuple(perturbed))[:n_rows], batched), \
        'CCO changed when unrelated molecules did: the padded attention leaks across molecules'


# --------------------------------------------------------------------------------------
# Degenerate inputs
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('scope', ATTN_SCOPES)
@pytest.mark.parametrize('atom_messages', [True, False])
def test_zero_bond_molecules_do_not_produce_nan(scope, atom_messages):
    """
    Single-heavy-atom molecules have no bonds, so their bond-view segment is entirely
    masked. Softmaxing an all-masked row is the classic way to poison a whole batch with
    NaN; Attention masks with -1e9 rather than -inf specifically so it stays finite.
    """
    args = make_args(attn_scope=scope)
    block = make_block(args, atom_messages=atom_messages)

    output = run_block(block, make_batch(['C', '[Na+]', 'O', 'CCO'], args))

    assert torch.isfinite(output).all()


@pytest.mark.parametrize('scope', ATTN_SCOPES)
def test_batch_of_only_single_atom_molecules(scope):
    """Every molecule has zero bonds, so the bond view's max segment size degenerates."""
    args = make_args(attn_scope=scope)
    block = make_block(args, atom_messages=False)

    assert torch.isfinite(run_block(block, make_batch(['C', 'O', 'N'], args))).all()


# --------------------------------------------------------------------------------------
# Invariants the A/B depends on
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize('zero_pad_row', [False, True])
def test_zero_pad_row_covers_both_positions(zero_pad_row):
    """
    The padding row has to be re-zeroed twice, and an earlier version of this flag only
    did the second one.

    Row 0 is reserved padding that a2b / a2a index into, and
    select_neighbor_and_aggregate sums every neighbour slot including the padded ones --
    so the design needs it to be zero. Every projection in the block ends in a LayerNorm
    whose bias is trainable, so LayerNorm(0) = beta != 0 once trained. That happens both
    at the W_i projection (which the per-head MPNs then read) and at the output sublayer
    (which GTransEncoder's pointwise FFN then reads). Zeroing only the second leaves the
    message passing still aggregating beta, which is worse than not fixing it at all --
    an A/B would attribute a partial effect.

    A freshly initialised LayerNorm has bias 0, which would hide this, so the bias is set
    to a non-zero value the way a trained one would be.
    """
    args = make_args(zero_pad_row=zero_pad_row)
    block = make_block(args)
    torch.nn.init.constant_(block.layernorm.bias, 0.3)
    torch.nn.init.constant_(block.sublayer.norm.bias, 0.3)
    batch = make_batch(['CCO', 'c1ccccc1N'], args)

    with torch.no_grad():
        # what the per-head MPNs read for every padded neighbour slot
        seen_by_mpns = block.dropout_layer(block.layernorm(block.act_func(block.W_i(batch[0]))))
        if zero_pad_row:
            seen_by_mpns = block._zeroed_pad_row(seen_by_mpns)
        after_block = run_block(block, batch)

    if zero_pad_row:
        assert seen_by_mpns[0].abs().max() == 0, 'padding leaks into the per-head MPNs'
        assert after_block[0].abs().max() == 0, 'padding leaks into the downstream FFN'
    else:
        # Legacy: non-zero in both places. Pinned so the default cannot drift silently.
        assert seen_by_mpns[0].abs().max() > 0
        assert after_block[0].abs().max() > 0


@pytest.mark.parametrize('atom_messages', [True, False])
def test_attach_fea_feeds_the_other_view_into_message_passing(atom_messages):
    """
    --attach_fea restores the e_uv term of the paper's AGGREGATE({h_v, h_u, e_uv}).

    MTBlock only projects its own view, so the attached tensor arrives at its raw width
    (bond features in the atom view, atom features in the bond view) rather than at
    hidden_size. Head has to be told that width or W_h is built too narrow and the first
    matmul fails. This pins the widths and the resulting parameter growth.
    """
    off = make_block(make_args(), atom_messages=atom_messages)
    on = make_block(make_args(attach_fea=True), atom_messages=atom_messages)
    batch = make_batch(['CCO', 'c1ccccc1N'])
    attached_fdim = batch[1].shape[1] if atom_messages else batch[0].shape[1]

    assert off.heads[0].mpn_q.W_h.in_features == HIDDEN_SIZE
    assert on.heads[0].mpn_q.W_h.in_features == HIDDEN_SIZE + attached_fdim

    # Unlike every other flag here, this one changes the parameter count -- which is why a
    # checkpoint trained without it cannot load with it, loudly and safely.
    assert param_count_total(on) > param_count_total(off)
    assert torch.isfinite(run_block(on, batch)).all()


def test_attach_fea_without_a_declared_width_is_refused():
    """Silently guessing the attached width would be a shape error at the first W_h."""
    args = make_args(attach_fea=True)
    with pytest.raises(ValueError, match='attached_fdim'):
        Head(args, hidden_size=HIDDEN_SIZE, atom_messages=True)


def test_parameter_count_is_identical_across_attention_modes():
    """
    The whole point of the flag design: switching geometry must not change capacity, or a
    head-vs-node comparison measures capacity instead of attention.
    """
    counts = {scope: param_count_total(make_block(make_args(attn_scope=scope)))
              for scope in ATTN_SCOPES}

    assert len(set(counts.values())) == 1, counts


@pytest.mark.parametrize('scope', ATTN_SCOPES)
def test_runs_under_deterministic_algorithms(scope):
    """
    main.py calls torch.use_deterministic_algorithms(True) for every finetune/eval/predict
    run, where index_copy_ / index_put_ / scatter_add_ raise. The padded gather and scatter
    use index_select only, which is already exercised on every message-passing step.
    """
    args = make_args(attn_scope=scope)
    block = make_block(args)
    batch = make_batch(['CCO', 'c1ccccc1N'], args)

    torch.use_deterministic_algorithms(True)
    try:
        first = run_block(block, batch)
        second = run_block(block, batch)
    finally:
        torch.use_deterministic_algorithms(False)

    assert torch.equal(first, second)


@pytest.mark.parametrize('share', ['per_mpn', 'per_head', 'per_block'])
def test_encode_dyn_depth_adds_one_scalar_not_a_table(share):
    """
    --encode_dyn_depth records how many hops produced a representation.

    A sinusoidal code times one learned gain, rather than a learned embedding table: the
    code carries ordinal structure (adjacent depths are similar) and is defined for any
    depth, so the hop count works as a test-time dial outside the trained range. A table
    indexed by a clamped offset would silently give depth 12 the same code as depth 9.
    """
    off = make_block(make_args(dyn_depth_share=share))
    on = make_block(make_args(dyn_depth_share=share, encode_dyn_depth=True))

    assert not hasattr(off.heads[0].mpn_q, 'depth_gain')
    # One scalar per message-passing network, and the frequency buffer is derived from
    # hidden_size so it is deliberately not checkpointed.
    assert on.heads[0].mpn_q.depth_gain.numel() == 1
    assert 'depth_freqs' not in on.heads[0].mpn_q.state_dict()
    assert param_count_total(on) == param_count_total(off) + 3 * NUM_ATTN_HEAD


def reference_depth_freqs(dim):
    """The frequency buffer, recomputed independently of the implementation."""
    half = (dim + 1) // 2
    return torch.exp(-math.log(DEPTH_ENCODING_BASE)
                     * torch.arange(half, dtype=torch.float) / half)


def test_sinusoidal_depth_encoding_matches_the_reference_formula():
    """
    Pin the maths against an independent implementation.

    The ordinality and distinctness tests below would still pass with a wrong frequency
    base or a mangled sin/cos split, so they are not sufficient on their own.
    """
    freqs = reference_depth_freqs(HIDDEN_SIZE)

    for ndepth in (3, 6, 9, 15):
        angles = ndepth * freqs
        expected = torch.cat([torch.sin(angles), torch.cos(angles)])
        assert torch.equal(sinusoidal_depth_encoding(ndepth, freqs), expected)


@pytest.mark.parametrize('dim', [32, 33, 800, 801])
def test_sinusoidal_depth_encoding_yields_exactly_hidden_size_values(dim):
    """Odd widths are the case where the sin/cos halves do not divide evenly."""
    code = sinusoidal_depth_encoding(6, reference_depth_freqs(dim))[:dim]

    assert code.shape == (dim,)
    assert torch.isfinite(code).all()


def test_sinusoidal_depth_encoding_is_ordinal_and_unbounded():
    """
    Adjacent depths must be more similar than distant ones, and any depth must be encodable
    -- the property a clamped lookup table would not have, which is why this is sinusoidal.
    """
    # At the production width, not the small width the rest of this file uses:
    # DEPTH_ENCODING_BASE was chosen against hidden_size=800, and with only 16 frequencies
    # (hidden_size=32) the tail of the curve is too coarse to be monotone.
    production_width = 800
    freqs = reference_depth_freqs(production_width)

    def code(n):
        return sinusoidal_depth_encoding(n, freqs)[:production_width]

    # Similarity must fall away monotonically with distance in hops. This is what
    # constrains DEPTH_ENCODING_BASE: lowering it makes the high-frequency components
    # alias, and adjacent depths stop being the most similar.
    sims = [torch.nn.functional.cosine_similarity(code(6), code(6 + d), dim=0).item()
            for d in range(1, 10)]
    assert all(a >= b - 1e-6 for a, b in zip(sims, sims[1:])), \
        f'similarity is not monotone in hop distance: {sims}'

    assert torch.equal(code(6), code(6)), 'encoding is not deterministic'

    # Beyond anything dyMPN samples, but within reach of a test-time dial: still
    # distinct, still finite. This is what a clamped lookup table could not do.
    assert torch.isfinite(code(20)).all()
    assert not torch.allclose(code(20), code(9))


def test_every_depth_dympn_can_sample_gets_a_distinct_code():
    """A collision would make two different receptive fields indistinguishable."""
    freqs = reference_depth_freqs(HIDDEN_SIZE)
    codes = {n: sinusoidal_depth_encoding(n, freqs)[:HIDDEN_SIZE] for n in range(3, 13)}

    worst = max(torch.nn.functional.cosine_similarity(codes[a], codes[b], dim=0).item()
                for a in codes for b in codes if a < b)
    assert worst < 0.97, f'two sampled depths encode almost identically (cosine {worst:.4f})'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU for autocast')
def test_encode_dyn_depth_survives_bf16_autocast():
    """
    The frequency buffer is float32 while messages are bf16 under --amp, so adding the
    code could silently promote or overflow the representation.
    """
    args = make_args(encode_dyn_depth=True)
    block = make_block(args).to('cuda')
    for mpn in (block.heads[0].mpn_q, block.heads[0].mpn_k, block.heads[0].mpn_v):
        torch.nn.init.constant_(mpn.depth_gain, 0.4)
    batch = tuple(x.cuda() if torch.is_tensor(x) and x.is_floating_point() or
                  (torch.is_tensor(x) and x.dtype == torch.long) else x
                  for x in make_batch(['CCO', 'c1ccccc1N'], args))

    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        out, _ = block(batch)

    assert torch.isfinite(out[0]).all()


def test_encode_dyn_depth_starts_as_a_no_op_but_is_actually_wired_in():
    """Zero-initialised gain, so it contributes nothing until trained -- but must be live."""
    batch = make_batch(['CCO', 'c1ccccc1N'])
    block = make_block(make_args(encode_dyn_depth=True))

    for head in block.heads:
        for mpn in (head.mpn_q, head.mpn_k, head.mpn_v):
            assert float(mpn.depth_gain) == 0.0

    baseline = run_block(block, batch)
    for head in block.heads:
        for mpn in (head.mpn_q, head.mpn_k, head.mpn_v):
            torch.nn.init.constant_(mpn.depth_gain, 0.5)

    assert not torch.allclose(baseline, run_block(block, batch)), \
        'the depth tag is not reaching the representation'


def test_encode_dyn_depth_respects_zero_pad_row():
    """
    The tag is added to every row, including the reserved padding row -- which would
    re-break the invariant --zero_pad_row exists to restore, since row 0 is aggregated
    into every node. With both flags on, row 0 must stay zero.
    """
    args = make_args(encode_dyn_depth=True, zero_pad_row=True)
    block = make_block(args)
    torch.nn.init.constant_(block.layernorm.bias, 0.3)
    torch.nn.init.constant_(block.heads[0].mpn_q.depth_gain, 0.5)

    with torch.no_grad():
        projected = block.dropout_layer(block.layernorm(block.act_func(block.W_i(
            make_batch(['CCO'], args)[0]))))
        tagged = block.heads[0].mpn_q(
            init_messages=block._zeroed_pad_row(projected), init_attached_features=None,
            a2nei=make_batch(['CCO'], args)[7], a2attached=None)

    assert tagged[0].abs().max() == 0, 'the depth tag leaked into the padding row'
