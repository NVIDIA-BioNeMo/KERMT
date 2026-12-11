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

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import pytest


import subprocess
import os
import shutil

def pretrain_ddp(data_dir, world_size, pretrain_mode="vocab", smiles_vocab_path=None, epochs=2):
    # Set up environment variable for WORLD_SIZE
    env = os.environ.copy()
    env["WORLD_SIZE"] = str(world_size)

    # Build the command as a list for subprocess
    cmd = [
        "python", "pretrain_ddp.py",
        "--train_data_path", str(data_dir / "pretrain/train_9k"),
        "--val_data_path", str(data_dir / "pretrain/val_1k"),
        "--save_dir", (f"test_run/pretrain/model/train_val_ws{world_size}" if pretrain_mode == "vocab"
                       else f"test_run/pretrain/model/train_val_ws{world_size}_{pretrain_mode}"),
        "--atom_vocab_path", str(data_dir / "pretrain/pretrain_atom_vocab.json"),
        "--bond_vocab_path", str(data_dir / "pretrain/pretrain_bond_vocab.json"),
        "--batch_size", "32",
        "--dropout", "0.1",
        "--depth", "6",
        "--num_attn_head", "4",
        "--hidden_size", "800",
        "--epochs", str(epochs),
        "--init_lr", "1E-5",
        "--max_lr", "1.5E-4",
        "--final_lr", "1E-5",
        "--warmup_epochs", "20",
        "--weight_decay", "1E-7",
        "--activation", "PReLU",
        "--backbone", "gtrans",
        "--embedding_output_type", "both",
        "--tensorboard",
        "--save_interval", "100",
        "--pretrain_mode", pretrain_mode,
    ]
    if pretrain_mode in ("cmim", "hybrid"):
        cmd += ["--smiles_vocab_path", str(smiles_vocab_path)]

    # Run the command and check for successful execution
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # Print stdout and stderr for debugging if needed
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)

    # Assert that the process exited successfully
    assert result.returncode == 0, f"Process failed with exit code {result.returncode}"



def finetune(data_dir):

    cmd = [
        "python", "main.py", "finetune",
        "--data_path", str(data_dir / "finetune/train.csv"),
        "--separate_val_path", str(data_dir / "finetune/val.csv"),
        "--separate_test_path", str(data_dir / "finetune/test.csv"),
        "--save_dir", "test_run/finetune",
        "--checkpoint_path", "test_run/pretrain/model/train_val_ws1/last_checkpoint.pt",
        "--dataset_type", "regression",
        "--split_type", "scaffold_balanced",
        "--ensemble_size", "1",
        "--num_folds", "1",
        "--no_features_scaling",
        "--ffn_hidden_size", "700",
        "--ffn_num_layers", "3",
        "--bond_drop_rate", "0.1",
        "--epochs", "2",
        "--metric", "mae",
        "--self_attention",
        "--dist_coff", "0.15",
        "--max_lr", "1e-4",
        "--final_lr", "2e-5",
        "--dropout", "0.0",
        "--use_cuikmolmaker_featurization",
        "--features_generator", "rdkit_2d_normalized_cuik_molmaker",
        "--rdkit2D_normalization_type", "descriptastorus",
        "--seed", "50"
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    assert result.returncode == 0, f"Finetune command failed with exit code {result.returncode}"


def predict(data_dir):
    # Make output dir
    os.makedirs("test_run/predict", exist_ok=True)
    cmd = [
        "python", "main.py", "predict",
        "--data_path", str(data_dir / "finetune/test.csv"),
        "--checkpoint_dir", "test_run/finetune/",
        "--no_features_scaling",
        "--features_generator", "rdkit_2d_normalized_cuik_molmaker",
        "--output", "test_run/predict/predict.csv"
    ]
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    assert result.returncode == 0, f"Predict command failed with exit code {result.returncode}"
    assert os.path.exists("test_run/predict/predict.csv"), "Predict command failed to create predict.csv"


def test_pretrain_ddp_finetune(data_dir):
    import torch
    os.makedirs("test_run", exist_ok=True)

    world_size = 1
    pretrain_ddp(data_dir, world_size)

    # Check that the checkpoint file exists
    assert os.path.exists("test_run/pretrain/model/train_val_ws1/last_checkpoint.pt"), "Checkpoint file from pretrain not found"

    print(f"Pre-trained with world size {world_size} completed")
    finetune(data_dir)
    print(f"Finetuned with world size {world_size} completed")

    predict(data_dir)
    print("Prediction completed")

    # Only test multi-GPU if enough GPUs are available
    num_gpus = torch.cuda.device_count()
    if num_gpus >= 2:
        world_size = 2
        pretrain_ddp(data_dir, world_size)
        print(f"Pre-trained with world size {world_size} completed")
    else:
        print(f"Skipping multi-GPU test (only {num_gpus} GPU(s) available)")


@pytest.mark.parametrize("pretrain_mode", ["cmim", "hybrid"])
def test_pretrain_ddp_single_gpu_non_vocab_modes(data_dir, pretrain_smiles_vocab_path, pretrain_mode):
    """Regression test for a bug found in code review: at WORLD_SIZE==1,
    pretrain_ddp.py wraps the model in _SingleProcessModel instead of real DDP to skip DDP's
    per-step bookkeeping. Real DDP(device_ids=[gpu]) also moves every forward input onto that
    GPU; _SingleProcessModel didn't, and the cmim/hybrid trainers rely on that move for the
    decoder's token tensors (unlike the vocab trainer, which moves its own inputs -- see
    kermttrainer.py's targets[...].to(self.gpu_id) calls). So single-GPU cmim/hybrid pretrain
    crashed in the first forward pass with a CPU/GPU device mismatch, while plain single-GPU
    vocab-mode pretrain (test_pretrain_ddp_finetune above) was unaffected and never caught it.

    1 epoch, not test_pretrain_ddp_finetune's 2: this only needs to get through one forward/
    backward pass to catch the crash, not measure training quality.
    """
    os.makedirs("test_run", exist_ok=True)
    try:
        pretrain_ddp(data_dir, world_size=1, pretrain_mode=pretrain_mode,
                     smiles_vocab_path=pretrain_smiles_vocab_path, epochs=1)
        assert os.path.exists(f"test_run/pretrain/model/train_val_ws1_{pretrain_mode}/last_checkpoint.pt"), \
            f"Checkpoint file from {pretrain_mode} pretrain not found"
    finally:
        if os.path.exists("test_run"):
            shutil.rmtree("test_run")

    # Cleanup 
    if os.path.exists("test_run"):
        shutil.rmtree("test_run")