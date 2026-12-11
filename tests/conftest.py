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
from pathlib import Path
from argparse import Namespace

@pytest.fixture(scope="session")
def data_dir():
    """
    Provides the absolute path to the test data directory.
    """
    return Path(__file__).parent / "data"

@pytest.fixture(scope="session")
def smis_only_csv_path(data_dir):
    """
    Provides the absolute path to the test smis_only.csv file.
    """
    return data_dir / "smis_only.csv"

@pytest.fixture(scope="session")
def smis_csv_path(data_dir):
    """
    Provides the absolute path to the test smis.csv file.
    """
    return data_dir / "smis.csv" 

@pytest.fixture(scope="session")
def finetune_data_dir(data_dir):
    return data_dir / "finetune"

@pytest.fixture(scope="session")
def pretrain_smiles_vocab_path(data_dir, tmp_path_factory):
    """
    Builds a SMILESVocab from tests/data/pretrain/train.csv (the same corpus
    tests/integration/test_pretrain_finetune.py's train_9k/val_1k are drawn from) and saves
    it to a session-scoped tmp dir. cmim/hybrid --pretrain_mode need --smiles_vocab_path;
    there's no checked-in fixture for it, so this builds one on the fly rather than
    committing a new pickle.
    """
    from kermt.data.torchvocab import SMILESVocab

    vocab = SMILESVocab(str(data_dir / "pretrain" / "train.csv"))
    vocab_path = tmp_path_factory.mktemp("pretrain_smiles_vocab") / "smiles_vocab.pkl"
    vocab.save_vocab(str(vocab_path))
    return vocab_path

@pytest.fixture(scope="session")
def finetune_args(finetune_data_dir):
    """
    Returns the generic arguments for the finetune task.
    """
    args = Namespace(parser_name='finetune', cache=False, gpu=0, batch_size=32, tensorboard=False, data_path=str(finetune_data_dir / "train.csv"), use_compound_names=False, max_data_size=None, features_only=False, features_generator=None, rdkit2D_normalization_type='fast', use_cuikmolmaker_featurization=False, features_path=[str(finetune_data_dir / "train.npz")], save_dir='model/frz_enc/fold_0', save_smiles_splits=False, checkpoint_dir=None,  dataset_type='regression', separate_val_path=str(finetune_data_dir / "val.csv"), separate_val_features_path=[str(finetune_data_dir / "val.npz")], separate_test_path=str(finetune_data_dir / "test.csv"), separate_test_features_path=[str(finetune_data_dir / "test.npz")], split_type='scaffold_balanced', split_sizes=[0.8, 0.1, 0.1], num_folds=1, folds_file=None, val_fold_index=None, test_fold_index=None, crossval_index_dir=None, crossval_index_file=None, seed=1, metric='mae', show_individual_scores=False, epochs=5, warmup_epochs=2.0, init_lr=0.0001, max_lr=0.0001, final_lr=2e-05, early_stop_epoch=1000, ensemble_size=1, dropout=0.0, activation='ReLU', ffn_hidden_size=700, ffn_num_layers=3, ffn_num_task_specific_layers=0, ffn_task_specific_hidden_size=None, weight_decay=0.0, select_by_loss=False, embedding_output_type='atom', self_attention=True, attn_hidden=4, attn_out=128, dist_coff=0.15, bond_drop_rate=0.1, distinct_init=False,  enbl_multi_gpu=False, n_trials=None, cuda=True, features_scaling=False, minimize_score=True, use_input_features=[str(finetune_data_dir / "train.npz")], num_lrs=1, fingerprint=False, wandb_project=None, wandb_run_name=None, task_groups=None)
    return args