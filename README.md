<h1 align="center">KERMT</h1>

This is the official code repository for the paper titled [Multitask finetuning and acceleration of chemical pretrained models for small molecule drug property prediction](https://arxiv.org/abs/2510.12719).

<p align="center">
    <img width="750" src="figures/concept.png"/>
</p>


**K**inetic GROV**ER** **M**ulti-**T**ask (KERMT) is a pretrained graph neural network model for molecular property prediction.

KERMT is an enhanced reimplementation of the [GROVER](https://arxiv.org/abs/2007.02835) model. The KERMT implementation uses PyTorch Distributed Data Parallel (DDP) for distributed pretraining,  automates hyperparameter tuning, and accelerates finetuning and prediction using [cuik-molmaker](https://github.com/NVIDIA-Digital-Bio/cuik-molmaker).

This implementation is based on the [original GROVER implementation](https://github.com/tencent-ailab/grover) and [paper](https://arxiv.org/abs/2007.02835).

## Requirements
We recommend using a Docker container for running the model. For developers, we have provided a Dockerfile that was used to create the container.

## Setup

#### Clone the repository
```bash
git clone https://github.com/NVIDIA-Digital-Bio/KERMT.git
cd KERMT
```

#### Build the container
```bash
docker build --rm -t kermt:latest -f Dockerfile .
```

#### Run the container with GPUs
```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v /path/to/data:/data -v /path/to/reference_pretrained_models:/reference_pretrained_models -it --name kermt  kermt:latest

source /softwares/miniforge3/etc/profile.d/conda.sh && conda activate kermt
cd code
```

### Setup environment
```bash
export PYTHONPATH=$PWD
export CUBLAS_WORKSPACE_CONFIG=:4096:8 # for deterministic results
```

#### [Alternative to Docker container] Install conda environment from file
```bash
# Create conda environment (includes cuik-molmaker)
cd KERMT
conda env create -n kermt -f environment.yml
conda activate kermt
```

> **conda-forge CUDA builds (`pytorch-gpu` 2.15):** cuDNN >= 9.28 requires a GPU with compute capability >= 7.5 (Turing or newer), expressed through the `__cuda_arch` virtual package. Install the plugin that provides it once with `conda install -n base nvidia-virtual-packages`. If the solver reports `__cuda_arch` as missing or too low (no GPU on the build machine, or an older GPU in a multi-GPU machine), set `CONDA_OVERRIDE_CUDA_ARCH=7.5` (or your lowest compute capability that is at least 7.5) before running `conda env create`.

## Pretrained Model Download

### KERMT v2.1

Download the KERMT v2.1 model from:

| Destination | Version or repository |
| --- | --- |
| [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/models/kermt-contrastive) | `2.1` |
| [Hugging Face](https://huggingface.co/nvidia/NV-KERMT-70M-v2-1) | `nvidia/NV-KERMT-70M-v2-1` |

The model bundle contains:

- `kermt_contrastive_v2.1.pt` — pretrained hybrid checkpoint.
- `pretrain_atom_vocab.json` — atom vocabulary.
- `pretrain_bond_vocab.json` — bond vocabulary.
- `pretrain_smiles_vocab.pkl` — SMILES vocabulary.

The bundle is distributed under the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/). Source code is distributed separately under Apache-2.0; see [LICENSE](LICENSE) for the source license and upstream notices. The vocabulary files are an inseparable part of this model — keep them alongside the checkpoint and use the v2.1 vocabularies with the v2.1 weights. Its contrastive pretraining is described in the Contrastive KERMT preprint ([arXiv:2606.11508](https://arxiv.org/abs/2606.11508)).

The v2.1 checkpoint was pretrained from scratch on a CYP-extended corpus with the graph-padding correction enabled. Its architecture is unchanged from v2.0; the atom, bond and SMILES vocabulary sizes increase from 1,399 / 1,872 / 225 to 1,439 / 1,893 / 245, respectively.

Download the full bundle into a local directory:

`pip install huggingface_hub`

`huggingface-cli download nvidia/NV-KERMT-70M-v2-1 --local-dir model/NV-KERMT-70M-v2-1`

### GROVER base weights

KERMT builds on the original GROVER encoder. The base GROVER weights can be downloaded from:
   - [GROVER<sub>base</sub>](https://1drv.ms/u/s!Ak4XFI0qaGjOhdlwa2_h-8WAymU1AQ)
   - [GROVER<sub>large</sub>](https://1drv.ms/u/s!Ak4XFI0qaGjOhdlxC3mGn0LC1NFd6g)


## Pretraining
#### Data Preparation
Prepare data by generating task labels for functional group prediction task. The SMILES string should be present in a CSV file with a column named `smiles`. See `tests/data/smis_only.csv` for an example.
```bash
python scripts/save_features.py --data_path tests/data/smis_only.csv  \
                                --save_path tests/data/smis_only.npz   \
                                --features_generator fgtasklabel \
                                --restart
```

#### Atom/Bond Contextual Property (Vocabulary)
The atom/bond Contextual Property (Vocabulary) is extracted by `scripts/build_vocab.py`.
 ```bash
python scripts/build_vocab.py --data_path tests/data/smis_only.csv  \
                              --vocab_save_folder tests/data/smis_only  \
                              --dataset_name smis_only
 ```
The outputs of this script are vocabulary dicts of atoms and bonds, `smis_only_atom_vocab.json` and `smis_only_bond_vocab.json`, respectively (JSON is the default; pass `--vocab_format pkl` for pickle output). For more options for contextual property extraction, please refer to `scripts/build_vocab.py`.

#### Data Splitting
Split pretraining data and features into smaller files for memory efficiency.
```bash
python scripts/split_data.py --data_path tests/data/smis_only.csv  \
                             --features_path tests/data/smis_only.npz  \
                             --sample_per_file 100  \
                             --output_path tests/data/smis_only
```
It is recommended to set `sample_per_file` to a larger value for big datasets. 

The output dataset folder will look like this:
```
smis_only
  |- feature # the semantic motif labels
  |- graph # the smiles
  |- summary.txt
```

#### Running Pretraining
For pretraining on multiple GPUs, set available number of GPUs as `WORLD_SIZE`. As pretraining datasets are large, it is recommended to use a large batch size and ensure near-full GPU memory utilization for maximum efficiency. This example shows how to pretrain on 2 GPUs on a prepared pretraining dataset in the `tests/data/pretrain` directory.
```bash
WORLD_SIZE=2 python pretrain_ddp.py  \
    --train_data_path tests/data/pretrain/train_9k \
    --val_data_path tests/data/pretrain/val_1k \
    --save_dir model/pretrain \
    --atom_vocab_path tests/data/pretrain/pretrain_atom_vocab.json \
    --bond_vocab_path tests/data/pretrain/pretrain_bond_vocab.json \
    --batch_size 256   --dropout 0.1 --depth 6 --num_attn_head 4 --hidden_size 800 \
    --epochs 100 --init_lr 1E-5 --max_lr 1.5E-4 --final_lr 1E-5 --warmup_epochs 20 \
    --weight_decay 1E-7 --activation PReLU --backbone gtrans --embedding_output_type \
    both  --tensorboard --save_interval 100 --use_cuikmolmaker_featurization
```
For preparing your own pretraining dataset, please run the [Data Preparation](#data-preparation), [vocabulary generation](#atombond-contextual-property-vocabulary), and [data splitting](#data-splitting) sections above.


## Finetuning
The dataset for finetuning should be organized into three `.csv` files for train, validation, and test sets. Each of the `.csv` files should contain a column named as `smiles` and columns for prediction tasks. See `tests/data/finetune/` for examples.


#### (Optional) Molecular feature extraction
Given a labelled molecular dataset, it is possible to precompute additional molecular features required to finetune the model from the existing pretrained model. The feature matrix is stored as `.npz`. This examples shows how to precompute normalized RDKit 2D features for training dataset. This step should be repeated for validation and test datasets.
``` bash
python scripts/save_features.py --data_path tests/data/finetune/train.csv \
                                --save_path tests/data/finetune/train.npz \
                                --features_generator rdkit_2d_normalized \
                                --restart 
```


#### Finetuning with labelled data
```bash
python main.py finetune \
    --data_path tests/data/finetune/train.csv \
    --separate_val_path tests/data/finetune/val.csv \
    --separate_test_path tests/data/finetune/test.csv \
    --save_dir test_run/finetune \
    --checkpoint_path reference_pretrained_models/grover_base.pt \
    --dataset_type regression \
    --split_type scaffold_balanced \
    --ensemble_size 1 \
    --num_folds 1 \
    --no_features_scaling \
    --ffn_hidden_size 700 \
    --ffn_num_layers 3 \
    --bond_drop_rate 0.1 \
    --epochs 2 \
    --metric mae \
    --self_attention \
    --dist_coff 0.15 \
    --max_lr 1e-4 \
    --final_lr 2e-5 \
    --dropout 0.0 \
    --use_cuikmolmaker_featurization \
    --features_generator rdkit_2d_normalized_cuik_molmaker \
    --rdkit2D_normalization_type fast \
```
`--use_cuikmolmaker_featurization` flag is used to enable `cuik-molmaker` for computing atom and bond features. Additionally, normalized RDKit 2D features can also be computed using `cuik-molmaker` by setting `--features_generator rdkit_2d_normalized_cuik_molmaker`. `--rdkit2D_normalization_type` is used to specify the type of normalization that should be applied to RDKit 2D features.


#### Finetuning with task-affinity grouping
Task-affinity grouping is method to group related tasks together and have a feedforward network that is shared between tasks in the same group. This is done by setting `--task_groups` flag to a list of integers that represent the task-affinity groups. The list of integers should be monotonically increasing. 

```bash
python main.py finetune \
    --data_path tests/data/finetune/train.csv \
    --features_path tests/data/finetune/train.npz \
    --separate_val_path tests/data/finetune/val.csv \
    --separate_val_features_path tests/data/finetune/val.npz \
    --separate_test_path tests/data/finetune/test.csv \
    --separate_test_features_path tests/data/finetune/test.npz \
    --save_dir results/task_grouping \
    --checkpoint_path reference_pretrained_models/grover_base.pt \
    --batch_size 32 \
    --dataset_type regression \
    --split_type scaffold_balanced \
    --ensemble_size 1 \
    --num_folds 1 \
    --no_features_scaling \
    --ffn_hidden_size 700 \
    --ffn_num_layers 2 \
    --bond_drop_rate 0.1 \
    --epochs 3 \
    --ffn_num_task_specific_layers 2 \
    --ffn_task_specific_hidden_size 400 \
    --task_groups 0 0 1 1 2 2 3 3 3 \
    --metric mae \
    --self_attention \
    --dist_coff 0.15 \
    --max_lr 1e-4 \
    --final_lr 2e-5 \
    --dropout 0.0 \
    --seed 42 \
    --show_individual_scores
```
The task-affinity groups are specified using `--task_groups` flag. The list of integers should be monotonically increasing. The tasks are grouped as follows:
- Group 0: Tasks 0, 1
- Group 1: Tasks 2, 3
- Group 2: Tasks 4, 5
- Group 3: Tasks 6, 7, 8


#### Finetuning with hyperparameter optimization
```bash
python main_hpo.py finetune --data_path tests/data/finetune/train.csv \
                            --features_path path/to/train.npz \
                            --separate_val_path tests/data/finetune/val.csv \
                            --separate_val_features_path  path/to/val.npz \
                            --separate_test_path tests/data/finetune/test.csv \
                            --separate_test_features_path  path/to/test.npz \
                            --save_dir finetune_hpo/ \
                            --checkpoint_path reference_pretrained_models/grover_base.pt \
                            --dataset_type regression \
                            --split_type scaffold_balanced \
                            --ensemble_size 1 \
                            --num_folds 1 \
                            --no_features_scaling \
                            --weight_decay 5e-06 \
                            --fine_tune_coff 1.0 \
                            --epochs 100 \
                            --n_trials 100 \
                            --metric mae \
                            --self_attention 
```
The number of trials can be set using `--n_trials` flag and the number of epochs per trial can be set using `--epochs` flag.

## Prediction
A finetuned model can be used to make predictions on target molecules.

#### Prediction with Finetuned Model
``` bash
python main.py predict \
    --data_path tests/data/finetune/test.csv \
    --checkpoint_dir path/to/finetuned_model/ \
    --no_features_scaling \
    --features_generator rdkit_2d_normalized_cuik_molmaker \
    --output path/to/predictions.csv
```

## Optimizations

KERMT 2.1 accelerates pretraining, finetuning and inference through `cuik-molmaker`
featurization, TF32, fused Adam, a `segment_reduce` readout, and DataLoader worker and
molecule-cache support. The speed-ups below are measured against the previous release on
NVIDIA H100 80GB, running both versions on the same node and the same data.

<p align="center">
    <img width="950" alt="KERMT 2.1 speed-up over the previous release, across pretraining, finetuning and inference" src="figures/release_v2p1_speedups.png"/>
</p>

| Stage | Speed-up |
|---|---|
| Pretraining | 2.4x - 7.0x |
| Finetuning | 1.2x - 2.1x |
| Inference | 1.0x - 1.2x |

This release supports the following flags, which can be enabled for further acceleration:

| Flag | What it does | Default |
|---|---|---|
| <nobr>`--use_cuikmolmaker_featurization`</nobr> | Atom and bond features via `cuik-molmaker` | off |
| <nobr>`--cache`</nobr> | Memoize featurized graphs by SMILES | off |
| <nobr>`--tf32`</nobr> | TF32 matmul on compute capability >= 8.0 | on, off for pretraining |
| <nobr>`--fused_adam`</nobr> | Fused Adam optimizer | on |
| <nobr>`--num_dataloader_workers`</nobr> | DataLoader workers for pretraining | 1 |

These are the commands that were run, with flags such as `--cache`, `--tf32`,
`--num_dataloader_workers` and `--batch_size` added where relevant.

Pretraining, 8 GPUs:
```bash
WORLD_SIZE=8 python pretrain_ddp.py  \
    --train_data_path <path to your prepared pretraining data> \
    --val_data_path <path to your prepared validation data> \
    --save_dir model/pretrain \
    --atom_vocab_path <path to atom vocab> \
    --bond_vocab_path <path to bond vocab> \
    --batch_size 256 --dropout 0.1 --depth 6 --num_attn_head 4 --hidden_size 800 \
    --epochs 100 --init_lr 1E-5 --max_lr 1.5E-4 --final_lr 1E-5 --warmup_epochs 20 \
    --weight_decay 1E-7 --activation PReLU --backbone gtrans \
    --embedding_output_type both --tensorboard --save_interval 100 \
    --use_cuikmolmaker_featurization --cache --tf32 --num_dataloader_workers 4
```
`--num_dataloader_workers 4` is the validated best setting for this workload on H100.

Finetuning:
```bash
WORLD_SIZE=8 python main.py finetune \
    --data_path tests/data/finetune/train.csv \
    --separate_val_path tests/data/finetune/val.csv \
    --separate_test_path tests/data/finetune/test.csv \
    --save_dir test_run/finetune \
    --checkpoint_path reference_pretrained_models/grover_base.pt \
    --dataset_type regression \
    --split_type scaffold_balanced \
    --ensemble_size 1 \
    --num_folds 1 \
    --no_features_scaling \
    --ffn_hidden_size 700 \
    --ffn_num_layers 3 \
    --bond_drop_rate 0.1 \
    --epochs 2 \
    --metric mae \
    --self_attention \
    --dist_coff 0.15 \
    --max_lr 1e-4 \
    --final_lr 2e-5 \
    --dropout 0.0 \
    --use_cuikmolmaker_featurization \
    --features_generator rdkit_2d_normalized_cuik_molmaker \
    --rdkit2D_normalization_type fast \
    --batch_size 32 \
    --num_workers 0
```
`--num_workers 0` is the validated best setting for this workload: the rdkit2d
descriptor cache removes most of the CPU bottleneck that extra DataLoader workers
used to help with.

## Hardware Requirements
- GPUs are required for pretraining, finetuning, and prediction. Multiple GPUs can be used for distributed pretraining. NVIDIA GPUs with atleast 32GB of vRAM and Turing (compute capability 7.5) or newer architectures is recommended.


## References
- Paper:[Multitask finetuning and acceleration of chemical
pretrained models for small molecule drug
property prediction](https://arxiv.org/abs/2510.12719)
- Contrastive KERMT (v2.0) preprint: [arXiv:2606.11508](https://arxiv.org/abs/2606.11508)
- Dataset: [Figshare link](https://figshare.com/articles/dataset/Datasets_for_Multitask_finetuning_and_acceleration_of_chemical_pretrained_models_for_small_molecule_drug_property_prediction_/30350548/2)
- [Original GROVER paper](https://arxiv.org/abs/2007.02835)
- [Original GROVER implementation](https://github.com/tencent-ailab/grover)
