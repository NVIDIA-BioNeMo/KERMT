# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readout mean pooling: the vectorized segment_reduce path must pool exactly the rows each scope
entry names, whatever the scope's layout, and match the per-molecule mean it replaced."""
import pytest
import torch

from kermt.model.layers import Readout

H = 4


def _per_molecule_mean(emb, scope):
    return torch.stack([emb[s:s + n].mean(0) if n else torch.zeros(emb.size(1))
                        for s, n in scope])


@pytest.mark.parametrize('scope, n_rows', [
    ([(1, 2), (3, 0), (3, 4)], 7),   # BatchMolGraph: padding row 0, molecules up to the last row
    ([(0, 2), (2, 3)], 9),           # contiguous, with rows after the last molecule
    ([(5, 2), (0, 3)], 9),           # out of order
    ([(0, 2), (4, 3), (1, 2)], 9),   # gaps and overlap
])
@pytest.mark.parametrize('as_tensor', [False, True])
def test_mean_pools_exactly_the_rows_each_scope_entry_names(scope, n_rows, as_tensor):
    emb = torch.randn(n_rows, H, generator=torch.Generator().manual_seed(0))
    weights = torch.randn(len(scope), H, generator=torch.Generator().manual_seed(1))
    readout = Readout(rtype='mean', hidden_size=H)

    got_emb = emb.clone().requires_grad_()
    got = readout(got_emb, torch.tensor(scope) if as_tensor else scope)
    (got * weights).sum().backward()

    ref_emb = emb.clone().requires_grad_()
    ref = _per_molecule_mean(ref_emb, scope)
    (ref * weights).sum().backward()

    assert torch.allclose(got, ref)
    assert torch.allclose(got_emb.grad, ref_emb.grad)
