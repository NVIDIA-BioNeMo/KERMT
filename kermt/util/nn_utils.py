# Third-party portions originate from GROVER (Tencent AI Lab) and Chemprop.
# MIT License
#
# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.
# Copyright (c) 2020 Wengong Jin, Kyle Swanson, Kevin Yang, Regina Barzilay, Tommi Jaakkola
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The following notice applies to NVIDIA-authored modifications only.
# Existing third-party attribution and license notices remain applicable.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use the NVIDIA modifications except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, the NVIDIA
# modifications are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
The utility function for model construction.
This implementation is adapted from
https://github.com/chemprop/chemprop/blob/master/chemprop/nn_utils.py
"""
from typing import NamedTuple

import torch
from torch import nn as nn


class SegmentIndex(NamedTuple):
    """Index tensors for viewing a packed graph batch as a padded (n_segments, max_size) batch.

    See :func:`build_segment_index`.
    """
    gather: torch.Tensor  # (n_segments, max_size) long: padded slot -> packed row index
    rev: torch.Tensor     # (n_rows,) long: packed row index -> flattened padded slot
    mask: torch.Tensor    # (n_segments, 1, 1, max_size) bool: True where the slot is a real row
    n_segments: int
    max_size: int


def build_segment_index(scope, device=None) -> SegmentIndex:
    """
    Build the index tensors needed to view a packed graph batch as a padded batch.

    The graph batch produced by :class:`~kermt.data.molgraph.BatchMolGraph` concatenates
    every molecule into one flat ``(n_rows, hidden)`` tensor whose row 0 is padding; the
    molecule boundaries live only in ``a_scope`` / ``b_scope``. Attending over the nodes
    of each molecule therefore needs an explicit gather into ``(n_segments, max_size)``
    and a scatter back.

    Row 0 is handled by prepending a ``(0, 1)`` segment, so the padding row becomes its
    own singleton molecule. That keeps its output a deterministic function of its own
    features, guarantees ``max_size >= 1`` even when every molecule has zero bonds, and
    makes ``gather[mask]`` exactly ``arange(n_rows)`` — which is why ``rev`` comes out in
    packed-row order with no scatter op.

    Only ``index_select`` is needed to apply the result, so the padded view stays usable
    under ``torch.use_deterministic_algorithms(True)`` (unlike ``index_copy_`` /
    ``index_put_`` / ``scatter_add_``).

    :param scope: the ``(n_mols, 2)`` tensor (or list of ``(start, size)`` pairs) of
    per-molecule row ranges. Deliberately consumed on the CPU: ``a_scope`` / ``b_scope``
    are left on the CPU on purpose, and moving them wholesale would add a device sync per
    molecule in ``Readout``.
    :param device: the device to move the resulting index tensors to.
    :return: a :class:`SegmentIndex`.
    """
    scope = torch.as_tensor(scope, dtype=torch.long, device='cpu').reshape(-1, 2)
    # Prepend the packed padding row (index 0) as a singleton segment.
    scope = torch.cat([torch.tensor([[0, 1]], dtype=torch.long), scope], dim=0)
    starts, sizes = scope[:, 0], scope[:, 1]

    n_segments = scope.size(0)
    max_size = max(1, int(sizes.max()))

    positions = torch.arange(max_size, dtype=torch.long)
    valid = positions.unsqueeze(0) < sizes.unsqueeze(1)  # (n_segments, max_size)

    # Padded slot -> packed row. Invalid slots point at row 0, and are masked out anyway.
    gather = (starts.unsqueeze(1) + positions.unsqueeze(0)) * valid

    # Packed row -> flattened padded slot. Boolean indexing is row-major and the scopes
    # are contiguous and ordered, so this lands in packed-row order.
    flat_slots = torch.arange(n_segments, dtype=torch.long).unsqueeze(1) * max_size + positions.unsqueeze(0)
    rev = flat_slots[valid]

    # Kept bool: Attention masks with `mask == 0`, which reads correctly either way, and
    # this tensor gets repeated per attention head.
    mask = valid.unsqueeze(1).unsqueeze(1)  # (n_segments, 1, 1, max_size)

    if device is not None:
        gather = gather.to(device, non_blocking=True)
        rev = rev.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

    return SegmentIndex(gather=gather, rev=rev, mask=mask,
                        n_segments=n_segments, max_size=max_size)


def to_padded_segments(features: torch.Tensor, seg: SegmentIndex) -> torch.Tensor:
    """
    Gather a packed ``(n_rows, hidden)`` tensor into ``(n_segments, max_size, hidden)``.

    :param features: the packed per-node features.
    :param seg: the index built by :func:`build_segment_index`.
    """
    return features.index_select(0, seg.gather.view(-1)).view(seg.n_segments, seg.max_size, -1)


def from_padded_segments(padded: torch.Tensor, seg: SegmentIndex) -> torch.Tensor:
    """
    Scatter a padded ``(n_segments, max_size, hidden)`` tensor back to ``(n_rows, hidden)``.

    Implemented as an ``index_select`` rather than a scatter so it stays deterministic.

    :param padded: the padded per-segment features.
    :param seg: the index built by :func:`build_segment_index`.
    """
    return padded.reshape(seg.n_segments * seg.max_size, -1).index_select(0, seg.rev)


def param_count_trainable(model: nn.Module) -> int:
    """
    Determines number of trainable parameters.
    :param model: An nn.Module.
    :return: The number of trainable parameters.
    """
    return sum(param.numel() for param in model.parameters() if param.requires_grad)

def param_count_total(model: nn.Module) -> int:
    """
    Determines total number of parameters.
    :param model: An nn.Module.
    :return: The number of total parameters.
    """
    return sum(param.numel() for param in model.parameters())


def index_select_nd(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    Selects the message features from source corresponding to the atom or bond indices in index.

    :param source: A tensor of shape (num_bonds, hidden_size) containing message features.
    :param index: A tensor of shape (num_atoms/num_bonds, max_num_bonds) containing the atom or bond
    indices to select from source.
    :return: A tensor of shape (num_atoms/num_bonds, max_num_bonds, hidden_size) containing the message
    features corresponding to the atoms/bonds specified in index.
    """
    index_size = index.size()  # (num_atoms/num_bonds, max_num_bonds)
    suffix_dim = source.size()[1:]  # (hidden_size,)
    final_size = index_size + suffix_dim  # (num_atoms/num_bonds, max_num_bonds, hidden_size)

    target = source.index_select(dim=0, index=index.view(-1))  # (num_atoms/num_bonds * max_num_bonds, hidden_size)
    target = target.view(final_size)  # (num_atoms/num_bonds, max_num_bonds, hidden_size)

    return target


def get_activation_function(activation: str) -> nn.Module:
    """
    Gets an activation function module given the name of the activation.

    :param activation: The name of the activation function.
    :return: The activation function module.
    """
    if activation == 'ReLU':
        return nn.ReLU()
    elif activation == 'LeakyReLU':
        return nn.LeakyReLU(0.1)
    elif activation == 'PReLU':
        return nn.PReLU()
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'SELU':
        return nn.SELU()
    elif activation == 'ELU':
        return nn.ELU()
    elif activation == "Linear":
        return lambda x: x
    else:
        raise ValueError(f'Activation "{activation}" not supported.')


def initialize_weights(model: nn.Module, distinct_init=False, model_idx=0, init_param_names=None):
    """
    Initializes the weights of a model in place.

    :param model: An nn.Module.
    :param distinct_init: Whether to use distinct initialization for different models in the ensemble.
    :param model_idx: The index of the model.
    :param init_param_names: The names of the parameters to initialize. If None, no parameters will be initialized.
    """
    if init_param_names is None:
        init_param_names = []
    init_fns = [nn.init.kaiming_normal_, nn.init.kaiming_uniform_,
               nn.init.xavier_normal_, nn.init.xavier_uniform_]
    for name, param in model.state_dict().items():
        if name not in init_param_names:
            continue
        if param.dim() == 1:
            nn.init.constant_(param, 0)
        else:
            if distinct_init:
                init_fn = init_fns[model_idx % 4]
                if 'kaiming' in init_fn.__name__:
                    init_fn(param, nonlinearity='relu')
                else:
                    init_fn(param)
            else:
                nn.init.xavier_normal_(param)


def select_neighbor_and_aggregate(feature, index):
    """
    The basic operation in message passing.
    Caution: the index_selec_ND would cause the reproducibility issue when performing the training on CUDA.
    See: https://pytorch.org/docs/stable/notes/randomness.html
    :param feature: the candidate feature for aggregate. (n_nodes, hidden)
    :param index: the selected index (neighbor indexes).
    :return:
    """
    neighbor = index_select_nd(feature, index)
    return neighbor.sum(dim=1)
