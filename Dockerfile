# syntax=docker/dockerfile:1
# Third-party portions originate from GROVER (Tencent AI Lab):
# https://github.com/tencent-ailab/grover/blob/main/Dockerfile
# MIT License
#
# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.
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

# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#
# Multi-architecture build for KERMT. One file serves linux/amd64 and
# linux/arm64 (Grace-Blackwell); BuildKit fills TARGETARCH in, so the same
# `docker build -f Dockerfile .` is correct on either host and no caller needs
# to select a variant.
#
# The base image is already multi-arch, so FROM needs no conditional. Exactly
# one thing differs by architecture: the Miniforge installer filename
# (-Linux-x86_64.sh / -Linux-aarch64.sh), same version either way.
#
# Everything else -- every pin in environment.yml, cuik-molmaker included -- is
# identical across architectures by construction, which is what keeps results
# comparable between the x86 workstation and the GB300 (measured: 2-epoch Biogen
# finetune MAE 0.247384 on GB300 vs 0.247949 on the x86 L4, 0.23% apart).

FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04

# Populated by BuildKit: amd64 | arm64. Declared inside the stage so RUN can see it.
ARG TARGETARCH

COPY environment.yml /tmp/environment.yml

# setup the web proxy for Internet access

# configure the ubuntu's mirror
RUN apt-get update
RUN apt-get install -y wget git build-essential zip unzip vim

# install Miniforge (community conda-forge installer; no Anaconda ToS).
# Pinned to an immutable release and SHA-256 verified: identical source revisions
# produce identical environments, and tampered installer bytes fail the build.
# To bump: change MINIFORGE_VERSION, then set BOTH sums from that release's
# Miniforge3-<ver>-Linux-<arch>.sh.sha256 sidecars.
#
# Two sums rather than KERMT's one, because this Dockerfile is multi-arch: the
# x86_64 and aarch64 installers are different files with different digests, and
# a single shared sum would make the arm64 build fail the check.
ARG MINIFORGE_VERSION=26.3.2-3
ARG MINIFORGE_SHA256_X86_64=848194851a98903134187fbb4ab50efe87b003e0c0f808f97644b7524a62bf2c
ARG MINIFORGE_SHA256_AARCH64=2c113a69297e612b01ca0f320c22a3107a11f2ab9b573d79ac868a175945ce29
RUN case "${TARGETARCH}" in \
      amd64) MINIFORGE_ARCH=x86_64;  MINIFORGE_SHA256="${MINIFORGE_SHA256_X86_64}" ;; \
      arm64) MINIFORGE_ARCH=aarch64; MINIFORGE_SHA256="${MINIFORGE_SHA256_AARCH64}" ;; \
      *) echo "unsupported TARGETARCH='${TARGETARCH}' -- expected amd64 or arm64" >&2; exit 1 ;; \
    esac \
    && wget -q "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-${MINIFORGE_ARCH}.sh" -O miniforge.sh \
    && echo "${MINIFORGE_SHA256}  miniforge.sh" | sha256sum --check --strict - \
    && /bin/bash miniforge.sh -b -p /softwares/miniforge3 \
    && rm -v miniforge.sh
ENV PATH="/softwares/miniforge3/bin:${PATH}"
ENV LD_LIBRARY_PATH="/softwares/miniforge3/lib:${LD_LIBRARY_PATH}"

# install Python packages
RUN pip install --upgrade pip

# Override CUDA detection for conda
ENV CONDA_OVERRIDE_CUDA=12.6
ENV CONDA_OVERRIDE_CUDA_ARCH=7.5

RUN conda update -n base conda

RUN conda install -n base -y nvidia-virtual-packages

RUN conda env create -n kermt -f /tmp/environment.yml

# Fail the build rather than ship an image whose cuik_molmaker cannot featurize;
# otherwise a broken build surfaces only at the first featurization call of a
# run. torch is imported first, as KERMT does, because the two share pybind11
# (see the pybind11-abi note in environment.yml).
RUN TARGETARCH="${TARGETARCH}" /softwares/miniforge3/envs/kermt/bin/python - <<'PY'
import os
from importlib.metadata import version

import numpy as np
import torch  # noqa: F401
import cuik_molmaker
from cuik_molmaker.mol_features import MoleculeFeaturizer  # noqa: F401  -- kermt imports this

onehot = cuik_molmaker.atom_onehot_feature_names_to_array(["atomic-number"])
atom_feats = cuik_molmaker.mol_featurizer("CCO", onehot, np.array([]), np.array([]),
                                          False, False, True, False)[0]
assert atom_feats.shape[0] == 3, f"expected 3 heavy atoms for CCO, got {atom_feats.shape}"
print(f"cuik_molmaker {version('cuik_molmaker')} OK for {os.environ['TARGETARCH']}")
PY

# clean-up
RUN rm -rf /var/lib/apt/lists/*
# `conda clean -afy` replaces the old hand-written `rm -rf .../pkgs/xz-5.6.4-h5eee18b_1/`.
# That build hash was an Anaconda `defaults` artefact and does not exist under
# Miniforge, so the rm would have silently become a no-op; clearing the whole
# package cache drops every unpacked tarball instead of one named directory.
RUN conda clean -afy

# Note: the repo is NOT copied into the image. Agent skills and any equivalent
# host workflow bind-mount the live kermt repo checkout at /workspace (see
# skills/_shared/scripts/kermt_container.sh). Keeping the image as a pure environment
# makes rebuilds cache-friendly (only invalidates when environment.yml changes,
# not on every code edit) and avoids stale-code footguns where a baked-in /code
# and the runtime bind-mount disagree.

# Equivalent to `conda activate kermt`
SHELL ["conda", "run", "--no-capture-output", "-n", "kermt", "/bin/bash", "-c"]

# provide defaults for the executing container
CMD [ "/bin/bash" ]
