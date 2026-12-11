#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End-to-end smoke test for the aarch64 (Grace-Blackwell) image.
#
# Builds from the repo's single multi-arch ./Dockerfile, which since the variants
# were merged produces a correct arm64 image (BuildKit TARGETARCH picks the
# aarch64 Miniforge installer). Point it at an existing image instead with:
#   KERMT_IMAGE=kermt:latest ./scripts/smoke_aarch64.sh --skip-build
#
#   ./scripts/smoke_aarch64.sh [--skip-build] [--gpus N]
#
# Checks, in order: the host, the image's Python/torch/GPU, cuik-molmaker, the repo's
# imports, the unit suite, and finally a 2-epoch pretrain on the 9k fixture.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${KERMT_IMAGE:-kermt:aarch64}"
SKIP_BUILD=0
GPUS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1; shift ;;
    --gpus) GPUS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
fail() { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2; exit 1; }

# The repo image puts torch in the conda env `kermt`, so bare `python` (miniforge
# BASE) has no torch and every step here would die at `import torch`. Activate
# when a conda profile is present, and skip when it is not, so this also works
# against any non-conda image someone points KERMT_IMAGE at.
CONDA_PROFILE=/softwares/miniforge3/etc/profile.d/conda.sh
CONDA_ENV="${KERMT_CONDA_ENV:-kermt}"

in_container() {
  docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" -w /workspace \
    -e PYTHONPATH=/workspace -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    ${WANDB_ENV[@]+"${WANDB_ENV[@]}"} \
    "$IMAGE" bash -c "if [ -f $CONDA_PROFILE ]; then . $CONDA_PROFILE; conda activate $CONDA_ENV; fi; $*"
}

# --- W&B (opt-in) ------------------------------------------------------------
# Unset WANDB_PROJECT -> no logging, no key required. To enable:
#   WANDB_PROJECT=my-project ./scripts/smoke_aarch64.sh --skip-build
# Optional: WANDB_ENTITY, WANDB_RUN_NAME, WANDB_BASE_URL (self-hosted W&B),
#           WANDB_KEY_FILE (default ~/.wandb_key, mode 600, never baked into the image).
WANDB_KEY_FILE="${WANDB_KEY_FILE:-$HOME/.wandb_key}"
WANDB_ENV=()
WANDB_FLAGS=""
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  [[ -r "$WANDB_KEY_FILE" ]] || fail "WANDB_PROJECT is set but no readable key at $WANDB_KEY_FILE"
  WANDB_ENV+=(-e "WANDB_API_KEY=$(cat "$WANDB_KEY_FILE")")
  for v in WANDB_ENTITY WANDB_BASE_URL WANDB_MODE; do
    [[ -n "${!v:-}" ]] && WANDB_ENV+=(-e "$v=${!v}") || true
  done
  WANDB_ENV+=(-e "WANDB_DIR=/workspace/test_run")
  WANDB_FLAGS="--wandb_project ${WANDB_PROJECT}"
  [[ -n "${WANDB_RUN_NAME:-}" ]] && WANDB_FLAGS="$WANDB_FLAGS --wandb_run_name ${WANDB_RUN_NAME}"
fi

# Extra pretrain flags, e.g. the encoder corrections (docs/encoder_corrections.md):
#   KERMT_EXTRA_FLAGS="--attn_scope graph_node --zero_pad_row" KERMT_RUN_TAG=corrected ...
# KERMT_RUN_TAG keeps each arm's save_dir and log separate.
EXTRA_FLAGS="${KERMT_EXTRA_FLAGS:-}"
RUN="smoke_aarch64${KERMT_RUN_TAG:+-$KERMT_RUN_TAG}"

step "host"
[[ "$(uname -m)" == "aarch64" ]] || fail "this script is for aarch64; found $(uname -m)"
command -v docker >/dev/null || fail "docker not found"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader \
  || fail "nvidia-smi failed; is the container toolkit installed?"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  step "build $IMAGE from Dockerfile (multi-arch)"
  DOCKER_BUILDKIT=1 docker build -t "$IMAGE" -f "$REPO/Dockerfile" "$REPO"
else
  step "build skipped"
fi

step "image: python, torch, GPU"
in_container 'python - <<PY
import sys, torch
print(f"  python  {sys.version.split()[0]}")
print(f"  torch   {torch.__version__}  cuda {torch.version.cuda}")
assert torch.cuda.is_available(), "torch cannot see a GPU"
cap = torch.cuda.get_device_capability()
print(f"  device  {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}")
# A Blackwell card with a torch built without sm_100 kernels fails here, not at import.
torch.zeros(8, device="cuda").sum().item()
print("  a CUDA kernel actually ran")
PY'

step "cuik-molmaker"
# Images built from a ./Dockerfile older than this script carry an import-only stub
# that raises from every call; it marks itself with __is_stub__.
in_container 'python - <<PY
from importlib.metadata import version
import cuik_molmaker
if getattr(cuik_molmaker, "__is_stub__", False):
    raise SystemExit("  this image carries the old cuik_molmaker stub; rebuild it (drop --skip-build)")
v = version("cuik_molmaker")
print(f"  cuik_molmaker {v} from {cuik_molmaker.__file__}")
PY'

step "repo imports"
in_container 'python -c "
import kermt.data.molgraph, kermt.model.layers, kermt.model.models, kermt.util.utils
from kermt.data.kermtdataset import KermtCollator
print(\"  ok\")
"'

step "unit suite"
in_container 'python -m pytest tests/unit -q --no-header -p no:cacheprovider'

step "pretrain, 2 epochs on the 9k fixture"
mkdir -p "$REPO/test_run"
rm -rf "$REPO/test_run/$RUN"
in_container "WORLD_SIZE=$GPUS python pretrain_ddp.py \
  --train_data_path tests/data/pretrain/train_9k \
  --val_data_path   tests/data/pretrain/val_1k \
  --save_dir        test_run/$RUN \
  --atom_vocab_path tests/data/pretrain/pretrain_atom_vocab.json \
  --bond_vocab_path tests/data/pretrain/pretrain_bond_vocab.json \
  --batch_size 32 --dropout 0.1 --depth 6 --num_attn_head 4 --hidden_size 800 \
  --epochs 2 --init_lr 1E-5 --max_lr 1.5E-4 --final_lr 1E-5 --warmup_epochs 20 \
  --weight_decay 1E-7 --activation PReLU --backbone gtrans \
  --embedding_output_type both --save_interval 100 $WANDB_FLAGS $EXTRA_FLAGS 2>&1 | tee /workspace/test_run/$RUN.log"

step "results"
CKPT="$REPO/test_run/$RUN/last_checkpoint.pt"
LOG="$REPO/test_run/$RUN.log"
[[ -f "$CKPT" ]] || fail "no checkpoint at $CKPT"
echo "  checkpoint written: $(du -h "$CKPT" | cut -f1)"
grep -qiE "\bnan\b" <(grep -i "loss" "$LOG") && fail "NaN in a loss value" || echo "  no NaN in any loss"
grep -E "Validation loss" "$LOG" | tail -2 | sed 's/^/  /'

printf '\n\033[32mAll checks passed.\033[0m\n'
echo "Not covered: tests/integration. (tests/integration/test_pretrain_finetune.py is"
echo "already red on x86, at the predict stage, for an unrelated pre-existing reason.)"
