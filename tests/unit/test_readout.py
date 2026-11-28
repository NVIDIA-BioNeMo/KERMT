# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# MIT License

# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import pytest
import torch

from kermt.model.layers import Readout


def _reference_mean_readout(embeddings: torch.Tensor, scope) -> torch.Tensor:
    scope_list = scope.tolist() if isinstance(scope, torch.Tensor) else scope
    zero = embeddings.new_zeros(embeddings.shape[1])
    rows = [
        zero if size == 0 else embeddings.narrow(0, start, size).sum(dim=0) / size
        for start, size in scope_list
    ]
    return torch.stack(rows, dim=0) if rows else embeddings.new_zeros((0, embeddings.shape[1]))


@pytest.mark.parametrize("as_tensor", [True, False])
def test_readout_mean_matches_reference_forward_and_backward(as_tensor: bool):
    torch.manual_seed(0)
    sizes = [12, 27, 8, 35, 19]
    starts = [1]
    for sz in sizes[:-1]:
        starts.append(starts[-1] + sz)
    scope = list(zip(starts, sizes))
    if as_tensor:
        scope = torch.tensor(scope, dtype=torch.long)

    total = sum(sizes) + 1
    x_ref = torch.randn(total, 64, requires_grad=True)
    x_vec = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(len(sizes), 64)

    y_ref = _reference_mean_readout(x_ref, scope)
    (y_ref * grad_out).sum().backward()

    readout = Readout(rtype="mean", hidden_size=64)
    y_vec = readout(x_vec, scope)
    (y_vec * grad_out).sum().backward()

    assert torch.allclose(y_vec, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec.grad, x_ref.grad, atol=1e-6, rtol=1e-5)


def test_readout_mean_handles_zero_size_molecules_and_empty_scopes():
    torch.manual_seed(1)
    readout = Readout(rtype="mean", hidden_size=32)

    # Mixed zero-bond molecules (e.g. CH4, [Na+], H2O) interleaved with multi-bond molecules
    scope = torch.tensor([[1, 0], [1, 6], [7, 0], [7, 4], [11, 0]], dtype=torch.long)
    x_ref = torch.randn(11, 32, requires_grad=True)
    x_vec = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(5, 32)

    y_ref = _reference_mean_readout(x_ref, scope)
    (y_ref * grad_out).sum().backward()

    y_vec = readout(x_vec, scope)
    (y_vec * grad_out).sum().backward()

    assert torch.all(y_vec[0] == 0)
    assert torch.all(y_vec[2] == 0)
    assert torch.all(y_vec[4] == 0)
    assert torch.allclose(y_vec, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec.grad, x_ref.grad, atol=1e-6, rtol=1e-5)

    all_zero_scope = torch.tensor([[1, 0], [1, 0]], dtype=torch.long)
    y_zero = readout(torch.randn(1, 32), all_zero_scope)
    assert y_zero.shape == (2, 32) and torch.all(y_zero == 0)

    assert readout(torch.randn(1, 32), []).shape == (0, 32)
    assert readout(torch.randn(1, 32), torch.zeros((0, 2), dtype=torch.long)).shape == (0, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("scope_on_cuda", [False, True])
def test_readout_mean_cuda_deterministic_matches_reference(scope_on_cuda: bool):
    torch.manual_seed(3)
    device = torch.device("cuda")
    scope_cpu = torch.tensor([[1, 17], [18, 0], [18, 25], [43, 0], [43, 19]], dtype=torch.long)
    scope = scope_cpu.to(device) if scope_on_cuda else scope_cpu

    x_ref = torch.randn(62, 64, device=device, requires_grad=True)
    x_vec_1 = x_ref.detach().clone().requires_grad_(True)
    x_vec_2 = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(len(scope_cpu), 64, device=device)

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        readout = Readout(rtype="mean", hidden_size=64).to(device)

        y_ref = _reference_mean_readout(x_ref, scope)
        (y_ref * grad_out).sum().backward()

        y_vec_1 = readout(x_vec_1, scope)
        (y_vec_1 * grad_out).sum().backward()

        y_vec_2 = readout(x_vec_2, scope)
        (y_vec_2 * grad_out).sum().backward()
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    assert torch.all(y_vec_1[1] == 0) and torch.all(y_vec_1[3] == 0)
    assert torch.allclose(y_vec_1, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec_1.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
    assert torch.equal(y_vec_1, y_vec_2)
    assert torch.equal(x_vec_1.grad, x_vec_2.grad)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_readout_mean_mps_matches_cpu_with_cpu_scope_tensor():
    torch.manual_seed(4)
    scope = torch.tensor([[1, 17], [18, 25], [43, 0], [43, 19]], dtype=torch.long)
    x_cpu = torch.randn(62, 64, requires_grad=True)
    x_mps = x_cpu.detach().to("mps").requires_grad_(True)

    y_cpu = Readout(rtype="mean", hidden_size=64)(x_cpu, scope)
    y_cpu.sum().backward()

    y_mps = Readout(rtype="mean", hidden_size=64).to("mps")(x_mps, scope)
    y_mps.sum().backward()

    assert torch.allclose(y_cpu, y_mps.cpu(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_cpu.grad, x_mps.grad.cpu(), atol=1e-5, rtol=1e-5)


def test_readout_self_attention_unchanged():
    torch.manual_seed(2)
    readout = Readout(rtype="self_attention", hidden_size=16, attn_hidden=8, attn_out=1)
    scope = torch.tensor([[1, 5], [6, 0], [6, 3]], dtype=torch.long)
    x = torch.randn(9, 16, requires_grad=True)
    y = readout(x, scope)
    y.sum().backward()
    assert y.shape == (3, 16)
    assert torch.all(y[1] == 0)
    assert x.grad is not None and torch.all(x.grad[0] == 0)
