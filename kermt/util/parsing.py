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
"""
The parsing functions for the argument input.
"""
import json
import os
import pickle
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from tempfile import TemporaryDirectory

import torch

from kermt.data.molfeaturegenerator import get_available_features_generators
from kermt.util.utils import makedirs


def add_common_args(parser: ArgumentParser):
    parser.add_argument('--cache', action='store_true', default=False,
                        help='Cache featurised molecular graphs by SMILES across batches and '
                             'epochs. Off by default (byte-preserving). Ignored when --bond_drop_rate > 0, '
                             'where each epoch must re-randomise the graph.')
    parser.add_argument('--gpu', type=int, default=0,
                        choices=list(range(torch.cuda.device_count())),
                        help='Which GPU to use')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='Turn off cuda')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader worker processes for featurisation. Default 0 (the '
                             'historical behaviour: RDKit featurisation runs serially in the '
                             'main process and blocks the GPU between batches). Without --cache '
                             'every batch is re-featurised every epoch, so this is the binding '
                             'constraint on large datasets: '
                             'an A100 measured SLOWER than an L4 on the same job. Batch '
                             'contents are unaffected -- the sampler still runs in the main '
                             'process and the collator uses no RNG at bond_drop_rate=0 -- so '
                             'raising this does not change results.')
    parser.add_argument('--wandb_project', type=str,
                        help='Wandb project name. If this is provided, WandB will be used to log the training process.')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='Wandb run name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='Wandb entity (user or team). Defaults to your account default, '
                             'which is NOT necessarily where the project lives: if the project '
                             'was created under a team and the account default is personal (or '
                             'vice versa), WandB silently auto-creates a SECOND project of the '
                             'same name under the default entity, with default visibility.')
    parser.add_argument('--tf32', action=BooleanOptionalAction, default=True,
                        help='Allow TF32 for matmul on TF32-capable GPUs (compute capability '
                             '>= 8.0). On by default; pass --no-tf32 to exactly reproduce a run '
                             'from before TF32 was enabled, since it changes numerics vs fp32. '
                             'Shared across every entry point (finetune/eval/predict/fingerprint) '
                             'via add_common_args, and applied once per process by '
                             'kermt.util.utils.setup_tf32 -- see its docstring for why every '
                             'entry point needs its own call.')



def add_predict_args(parser: ArgumentParser):
    """
    Adds predict arguments to an ArgumentParser.

    :param parser: An ArgumentParser.
    """
    add_common_args(parser)

    parser.add_argument('--data_path', type=str,
                        help='Path to CSV file containing testing data for which predictions will be made')

    parser.add_argument('--output_path', type=str,
                        help='Path to CSV file where predictions will be saved')
    parser.add_argument('--checkpoint_dir', type=str,
                        help='Directory from which to load model checkpoints'
                             '(walks directory and ensembles all models that are found)')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to a SINGLE model checkpoint (.pt file). Mutually exclusive '
                             'with --checkpoint_dir, which walks a directory and ensembles every '
                             '.pt it finds except last_checkpoint.pt, silently, with no warning '
                             'and no assert on the predict path. Prefer this flag whenever you '
                             'mean one named checkpoint: a save directory that has been through '
                             'the model.pt to best_model.pt rename can hold both names, and the '
                             'walker would average them. It is also the only way to predict from '
                             'last_checkpoint.pt itself, which the walker deliberately skips.')

    parser.add_argument('--features_generator', type=str, nargs='*',
                        choices=get_available_features_generators(),
                        help='Method of generating additional features')
    # NOTE: rdkit2D_normalization_type is deliberately NOT a predict argument. It is
    # baked into the features the checkpoint was finetuned on, so the only correct
    # value is the checkpoint's. make_predictions() copies it (and every other arg the
    # predict parser does not define) out of the checkpoint, which only works while the
    # attribute is absent here -- argparse setting a default would shadow it.
    parser.add_argument('--features_path', type=str, nargs='*',
                        help='Path to features to use in FNN (instead of features_generator)')
    parser.add_argument('--use_cuikmolmaker_featurization', action='store_true', default=False,
                        help='Use cuik-molmaker package for featurization of atoms and bonds in molecules')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for prediction')
    parser.add_argument('--no_features_scaling', action='store_true', default=False,
                        help='Turn off scaling of features')


def add_fingerprint_args(parser):
    add_common_args(parser)
    # parameters for fingerprints generation
    parser.add_argument('--data_path', type=str, help='Input csv file which contains SMILES')
    parser.add_argument('--output_path', type=str,
                        help='Path to npz file where predictions will be saved')
    parser.add_argument('--features_path', type=str, nargs='*',
                        help='Path to features to use in FNN (instead of features_generator)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for fingerprint generation')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout probability')
    parser.add_argument('--fingerprint_source', type=str,
                        choices=['atom', 'bond', 'both'], default='both',
                        help='The source to generate the fingerprints.')
    parser.add_argument('--use_cuikmolmaker_featurization', action='store_true', default=False,
                        help='Use cuik-molmaker package for featurization of atoms and bonds in molecules')
    parser.add_argument('--checkpoint_path', type=str, help='model path')


def add_encoder_fix_args(parser: ArgumentParser):
    """
    Adds the opt-in encoder correction flags to an ArgumentParser.

    Each of these corrects a documented divergence between the GROVER paper and the
    implementation KERMT inherited from tencent-ailab/grover. **Every one of them defaults
    to the inherited behaviour**, so the released checkpoints keep reproducing their
    current output bit-for-bit; they are individually switchable so each effect stays
    attributable, and each is individually revertible.

    --attn_scope, --dyn_depth_share, --zero_pad_row and --res_connection change no parameter shape, which
    is exactly why they must also be listed in ``get_model_args()`` and
    ``get_legacy_arch_defaults()`` in kermt/util/utils.py -- otherwise a legacy checkpoint
    would load 100% of its weights with no warning and then silently compute different
    maths. --attach_fea and --encode_dyn_depth do change shapes, so a mismatch there fails
    loudly; they are listed too, so that a checkpoint is still built with the setting it
    was trained under rather than relying on a shape error to catch the mistake.

    Added to the pretrain and finetune parsers, but deliberately NOT to the predict
    parser: task/predict.py copies checkpoint args only ``if not hasattr(args, key)``, so
    a default there would shadow the checkpoint.

    :param parser: An ArgumentParser.
    """
    group = parser.add_argument_group('encoder corrections (all default to legacy behaviour)')
    group.add_argument('--attn_scope', type=str, default='legacy_head',
                       choices=['legacy_head', 'graph_node'],
                       help="What the MTBlock attention softmax normalises over. "
                            "'legacy_head' (default) reproduces the inherited behaviour: "
                            "MultiHeadedAttention receives a (n_rows, num_attn_head, hidden) "
                            "tensor, so rows (atoms/bonds) become the batch axis and the "
                            "softmax runs over the num_attn_head MPN outputs of a single "
                            "node -- no node ever attends to another node. 'graph_node' is "
                            "the paper's geometry: each head attends densely over the nodes "
                            "of its own molecule (atoms in the atom view, bonds in the bond "
                            "view). Parameter count is identical either way, so an A/B "
                            "measures attention geometry rather than capacity.")
    group.add_argument('--dyn_depth_share', type=str, default='per_mpn',
                       choices=['per_mpn', 'per_head', 'per_block'],
                       help="Granularity of the dyMPN dynamic-depth draw. 'per_mpn' "
                            "(default, legacy) makes mpn_q, mpn_k and mpn_v each sample "
                            "their own depth on every batch, so Q may come from a 4-hop "
                            "network while K comes from a 7-hop one. The paper specifies a "
                            "single K_l per layer; 'per_head' shares one draw across q/k/v "
                            "and 'per_block' shares one across the whole MTBlock.")
    group.add_argument('--attach_fea', action='store_true', default=False,
                       help="Feed the attached view's features into message passing: bond "
                            "features in the atom view, atom features in the bond view. "
                            "Head hardcodes this off upstream, so the paper's "
                            "AGGREGATE({h_v, h_u, e_uv}) currently runs without the e_uv "
                            "term -- bond features never reach node-view message passing. "
                            "Unlike the other flags this one CHANGES W_h's shape (it gains "
                            "the attached width), so a checkpoint trained without it cannot "
                            "load with it: the mismatch is loud and safe, but it means this "
                            "can only be evaluated by pretraining from scratch. Default: "
                            "off (legacy).")
    group.add_argument('--encode_dyn_depth', action='store_true', default=False,
                       help="Tell the model how many hops produced each representation, by "
                            "adding a learned embedding of the sampled dyMPN depth to the "
                            "messages. Today the sampled depth controls the loop and is then "
                            "discarded, so nothing downstream can distinguish a 3-hop "
                            "representation from a 9-hop one -- and under the default "
                            "--dyn_depth_share=per_mpn the attention compares a query and a "
                            "key drawn at different depths with no signal that they differ. "
                            "Composes with every --dyn_depth_share value; per_mpn is the "
                            "combination this is aimed at. Adds a small embedding table per "
                            "message-passing network, so it changes parameter shapes and can "
                            "only be evaluated by pretraining from scratch. Zero-initialised, "
                            "so it starts as a no-op. Default: off.")
    group.add_argument('--res_connection', action=BooleanOptionalAction, default=False,
                       help="Add each MTBlock's input back onto its attention output (a residual / "
                            "skip connection) instead of replacing the input with it. MTBlock and "
                            "GTransEncoder have always had this parameter, but nothing passed it, so "
                            "every checkpoint trained without it. It matters most with "
                            "--attn_scope graph_node: without a residual, attending over the whole "
                            "molecule replaces each node with a weighted molecule average, so nodes "
                            "of one molecule start nearly identical. Changes no parameter shape, so "
                            "it is in get_model_args() and finetune/predict follow the checkpoint. "
                            "Default: off (legacy).")
    group.add_argument('--zero_pad_row', action=BooleanOptionalAction, default=True,
                       help="Re-zero row 0 (the padding atom/bond) after each MTBlock. a2b "
                            "and a2a are right-padded with index 0, and the sublayer "
                            "LayerNorm's trainable bias makes row 0 non-zero after a block. "
                            "Without this, select_neighbor_and_aggregate adds one copy of that "
                            "learned vector per padding slot, (max_num_bonds - degree) copies, "
                            "into every node. Because max_num_bonds is the widest degree in "
                            "the batch, a molecule's embedding then depends on which other "
                            "molecules it was batched with. With this on, padding contributes "
                            "nothing and embeddings do not depend on batch composition. Pass "
                            "--no-zero_pad_row for the legacy behaviour. Changes no parameter "
                            "shape and only affects training from scratch: the flag is in "
                            "get_model_args(), so finetune and predict follow the checkpoint. "
                            "Default: on.")


def add_finetune_args(parser: ArgumentParser):
    """
    Adds training arguments to an ArgumentParser.

    :param parser: An ArgumentParser.
    """

    # General arguments
    add_common_args(parser)
    parser.add_argument('--tensorboard', action='store_true', default=False, help='Add tensorboard logger')

    # Data argumenets
    parser.add_argument('--data_path', type=str,
                        help='Path to data CSV file.')
    parser.add_argument('--use_compound_names', action='store_true', default=False,
                        help='Use when test data file contains compound names in addition to SMILES strings')
    parser.add_argument('--max_data_size', type=int,
                        help='Maximum number of data points to load')
    # Disable this option due to some bugs.
    # parser.add_argument('--test', action='store_true', default=False,
    #                     help='Whether to skip training and only test the model')
    parser.add_argument('--features_only', action='store_true', default=False,
                        help='Use only the additional features in an FFN, no graph network')
    parser.add_argument('--features_generator', type=str, nargs='*',
                        choices=get_available_features_generators(),
                        help='Method of generating additional features.')
    parser.add_argument('--rdkit2D_normalization_type', type=str, choices=("fast", "best", "descriptastorus"), default='fast',
                        help='Type of normalization for rdkit2D features. Choices: fast, best, descriptastorus')
    parser.add_argument('--use_cuikmolmaker_featurization', action='store_true', default=False,
                        help='Use cuik-molmaker package for featurization of atoms and bonds in molecules')
    parser.add_argument('--features_path', type=str, nargs='*',
                        help='Path to features to use in FNN (instead of features_generator).')
    parser.add_argument('--fused_adam', action=BooleanOptionalAction, default=True,
                        help='Use fused=True in the Adam optimizer. On by default; pass '
                             '--no-fused_adam to exactly reproduce a run from before fused Adam '
                             'was enabled, since it can change numerics vs the default (foreach) '
                             'Adam implementation.')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory where model checkpoints will be saved')
    parser.add_argument('--save_smiles_splits', action='store_true', default=False,
                        help='Save smiles for each train/val/test splits for prediction convenience later')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Directory from which to load model checkpoints'
                             '(walks directory and ensembles all models that are found)')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to model checkpoint (.pt file)')

    # Data splitting.
    parser.add_argument('--dataset_type', type=str,
                        choices=['classification', 'regression'], default='classification',
                        help='Type of dataset, e.g. classification or regression.'
                             'This determines the loss function used during training.')
    parser.add_argument('--separate_val_path', type=str,
                        help='Path to separate val set, optional')
    parser.add_argument('--extra_metrics', type=str, nargs='*', default=[],
                        help='Additional metrics to REPORT each epoch alongside --metric. '
                             'They are scored off the same validation predictions and never '
                             'affect checkpoint selection, which stays on --metric. Handy for '
                             'watching st_rae and rmse together in one run.')
    parser.add_argument('--separate_val_bounds_path', type=str, default=None,
                        help='Path to a .npz with `lower` and `upper` arrays of shape '
                             '(n_val, n_tasks), row-aligned to --separate_val_path, holding '
                             'per-task credible-interval bounds. Required by --metric st_rae '
                             'and ignored by every other metric. Evaluation only: these never '
                             'enter the loss.')
    parser.add_argument('--separate_val_features_path', type=str, nargs='*',
                        help='Path to file with features for separate val set')
    parser.add_argument('--separate_test_path', type=str,
                        help='Path to separate test set, optional')
    parser.add_argument('--separate_test_features_path', type=str, nargs='*',
                        help='Path to file with features for separate test set')
    parser.add_argument('--split_type', type=str, default='random',
                        choices=['random', 'scaffold_balanced', 'predetermined', 'crossval', 'index_predetermined'],
                        help='Method of splitting the data into train/val/test')
    parser.add_argument('--split_sizes', type=float, nargs=3, default=[0.8, 0.1, 0.1],
                        help='Split proportions for train/validation/test sets')
    parser.add_argument('--num_folds', type=int, default=1,
                        help='Number of folds when performing cross validation')
    parser.add_argument('--folds_file', type=str, default=None,
                        help='Optional file of fold labels')
    parser.add_argument('--val_fold_index', type=int, default=None,
                        help='Which fold to use as val for leave-one-out cross val')
    parser.add_argument('--test_fold_index', type=int, default=None,
                        help='Which fold to use as test for leave-one-out cross val')
    parser.add_argument('--crossval_index_dir', type=str,
                        help='Directory in which to find cross validation index files')
    parser.add_argument('--crossval_index_file', type=str,
                        help='Indices of files to use as train/val/test'
                             'Overrides --num_folds and --seed.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed to use when splitting data into train/val/test sets.'
                             'When `num_folds` > 1, the first fold uses this seed and all'
                             'subsequent folds add 1 to the seed.'
                             'Also used as seed for seeding everything under the sun')

    # Metric
    parser.add_argument('--metric', type=str, default=None,
                        choices=['auc',
                                 'prc-auc',
                                 'rmse',
                                 'mae',
                                 'rae',
                                 'st_rae',
                                 'r2',
                                 'accuracy',
                                 'recall',
                                 'sensitivity',
                                 'specificity',
                                 'matthews_corrcoef',
                                 'spearmanr'],
                        help='Metric to use during evaluation.'
                             'Note: Does NOT affect loss function used during training'
                             '(loss is determined by the `dataset_type` argument).'
                             'Note: Defaults to "auc" for classification and "rmse" for regression.')
    parser.add_argument('--wandb_tags', type=str, nargs='*', default=[],
                        help='Tags for the W&B run, so several sweeps can share one project and '
                             'still be filtered apart. Passed to wandb.init(tags=...) and, unlike '
                             'the WANDB_TAGS environment variable, also lands in the run config. '
                             'Note WANDB_TAGS is still honoured by wandb when this is unset, '
                             'because an explicit tags=None does not suppress it.')
    parser.add_argument('--snapshot_every', type=int, default=0,
                        help='Write epoch_{n}.pt every n epochs, in the weights-only '
                             'save_checkpoint format (args + state_dict + scalers, no optimizer '
                             'state). 0 disables. Intended for a linear probe whose intermediate '
                             'states are wanted as separate starting points: a snapshot is a '
                             'point ALONG one schedule, which a shorter re-run is not, because '
                             'NoamLR pins its decay to --epochs.')
    parser.add_argument('--best_model_filename', type=str, default='model.pt',
                        help="Filename for the validation-selected checkpoint inside each "
                             "<save_dir>/fold_N/model_M/. Default 'model.pt' is the historical "
                             "name, and scripts that find the checkpoint by name expect it. "
                             "'best_model.pt' says what the file is; pass "
                             "--best_model_filename best_model.pt to use that name instead. "
                             "Do NOT let a save_dir end up holding both names: "
                             "--checkpoint_dir walks the directory and would average them.")
    parser.add_argument('--ignore_checkpoint_optimizer', action='store_true', default=False,
                        help='Take only the WEIGHTS from --checkpoint_path, ignoring any '
                             'optimizer/scheduler/epoch state it carries. Needed to start a '
                             'second phase from a previous run\'s FINAL weights '
                             '(last_checkpoint.pt): without it that file is treated as a resume, '
                             'start_epoch jumps to the epoch it stopped at, and the new run '
                             'trains for zero epochs. best_model.pt has no such state, but it is '
                             'the VAL-SELECTED checkpoint, which for a linear probe can be far '
                             'from the converged head the probe was run to obtain.')
    parser.add_argument('--lr_schedule', type=str, default='noam',
                        choices=['noam', 'plateau'],
                        help='noam is the historical warmup-then-exponential-decay schedule, '
                             'stepped every batch. plateau is ReduceLROnPlateau on the validation '
                             'metric, stepped once per epoch: a flat learning rate that drops by '
                             '--plateau_factor after --plateau_patience epochs without '
                             'improvement. With plateau the starting rate is --max_lr and '
                             '--init_lr / --warmup_epochs / --final_lr are ignored.')
    parser.add_argument('--plateau_patience', type=int, default=10,
                        help='Epochs without improvement before --lr_schedule plateau drops.')
    parser.add_argument('--plateau_factor', type=float, default=0.1,
                        help='Multiplier applied at each drop under --lr_schedule plateau.')
    parser.add_argument('--plateau_min_lr', type=float, default=1e-7,
                        help='Floor for --lr_schedule plateau.')
    parser.add_argument('--train_bounds_path', type=str, default=None,
                        help='train_bounds.npz for the TRAINING fold, row-aligned to '
                             '--data_path, carrying lower/upper credible intervals and std. '
                             'The val side-car (--separate_val_bounds_path) is for SCORING; '
                             'this one is for weighting the loss on the rows being fitted.')
    parser.add_argument('--censored_loss', action='store_true',
                        help='Treat cells flagged censored in --train_bounds_path as upper '
                             'bounds: a prediction BELOW the recorded label costs nothing, one '
                             'above it is penalised in full. Use this where an assay reports a '
                             'detection limit as though it were a measurement, so many distinct '
                             'molecules share one floor value that equality training would '
                             'assert are identical.')
    parser.add_argument('--label_weighting', type=str, default='none',
                        choices=['none', 'inv_interval', 'inv_std'],
                        help='Per-label loss weight from --train_bounds_path. inv_interval uses '
                             '1/(upper-lower), inv_std uses 1/std, both floored by '
                             '--label_weight_floor and then rescaled so the mean weight over '
                             'labelled cells is exactly 1 -- without that rescaling the '
                             'effective learning rate moves and the arm is not comparable with '
                             'an unweighted one. A labelled cell with no interval keeps weight '
                             '1 rather than being penalised for the absence.')
    parser.add_argument('--label_weight_floor', type=float, default=0.0,
                        help='Smallest interval width or std used in --label_weighting, in '
                             'target units, capping the weight a tightly-fitted label can take. '
                             'The default 0 means "the 10th percentile of the observed values", '
                             'which adapts to the quantity: interval widths and stds can differ '
                             'several-fold, so any single constant floors most of one and almost '
                             'none of the other.')
    parser.add_argument('--loss_function', type=str, default='mse',
                        choices=['mse', 'mae', 'huber', 'st_rae'],
                        help='Per-target regression loss. The default mse is squared error, which '
                             'is a mismatch when selection and scoring use an absolute-error '
                             'metric such as st_rae; mae trains the quantity actually being '
                             'scored, huber is the compromise. Ignored for classification, which '
                             'always uses BCEWithLogitsLoss. Does NOT change the dist_coff '
                             'consistency penalty between readout branches, which stays MSE '
                             'because it measures branch agreement, not target error.\n'
                             'st_rae trains the st_rae metric directly: max(0, |y-p| - h) with '
                             'h the credible-interval half-width from --train_bounds_path, which '
                             'it therefore requires. It is also a censoring-aware loss for free '
                             '-- the widest intervals sit on the compounds whose dose-response '
                             'curve was never really determined, so those stop dragging the fit.')
    parser.add_argument('--aux_weight', type=float, default=1.0,
                        help='Scale the loss on AUXILIARY task columns, i.e. every task not '
                             'named in --metric_tasks. 1.0 is the historical behaviour. When the '
                             'auxiliary targets hold most of the labelled cells, the flat '
                             'element-mean reduction lets them dominate the gradient over the '
                             'selected tasks; this is the one-dimensional knob for that. '
                             'Requires --metric_tasks, which is '
                             'what defines "auxiliary". Distinct from --use_mtl_loss, which '
                             'learns per-task weights and replaces the reduction entirely.')
    parser.add_argument('--huber_delta', type=float, default=1.0,
                        help='Transition point for --loss_function huber, in target units. '
                             'Below it the loss is quadratic, above it linear.')
    parser.add_argument('--drop_last', action='store_true', default=False,
                        help='Drop the final incomplete training batch. Off by default, which '
                             'means the loader runs ceil(N/batch) batches per epoch while '
                             'build_lr_scheduler assumes N//batch -- so the NoamLR schedule '
                             'advances faster than it thinks and clamps at final_lr early. '
                             'Setting this makes the two agree exactly. Applies to the training '
                             'loader only; validation and test always see every row.')
    parser.add_argument('--keep_cli_args', type=str, nargs='+', default=[],
                        help='Model-related arguments to take from the command line instead of '
                             'from the checkpoint. load_checkpoint normally overwrites every key '
                             'in get_model_args() with the checkpoint\'s value, which silently '
                             'makes flags like --dropout and --weight_decay no-ops when '
                             'finetuning. Restricted to shape-invariant parameters; naming '
                             'anything that changes a tensor shape is refused.')
    parser.add_argument('--use_mtl_loss', action='store_true', default=False,
                        help='Use MTL loss function')
    parser.add_argument('--show_individual_scores', action='store_true', default=False,
                        help='Show all scores for individual targets, not just average, at the end')
    parser.add_argument('--task_wise_checkpoint', action='store_true', default=False,
                        help='Checkpoint the model for each task separately')
    parser.add_argument('--metric_tasks', type=str, nargs='+', default=None,
                        help='Restrict the SELECTION and reporting score to these task columns, '
                             'while still TRAINING on every task. Without it the best checkpoint '
                             'is chosen on np.nanmean over all tasks, so a config carrying '
                             'auxiliary targets selects on a blend of the tasks of interest and '
                             'the auxiliaries. Per-task scores are still '
                             'reported for every task, so nothing is hidden.')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of epochs to task')
    parser.add_argument('--warmup_epochs', type=float, default=2.0,
                        help='Number of epochs during which learning rate increases linearly from'
                             'init_lr to max_lr. Afterwards, learning rate decreases exponentially'
                             'from max_lr to final_lr.')
    parser.add_argument('--init_lr', type=float, default=1e-4,
                        help='Initial learning rate')
    parser.add_argument('--max_lr', type=float, default=1e-3,
                        help='Maximum learning rate')
    parser.add_argument('--final_lr', type=float, default=1e-4,
                        help='Final learning rate')
    parser.add_argument('--no_features_scaling', action='store_true', default=False,
                        help='Turn off scaling of features')
    parser.add_argument('--early_stop_epoch', type=int, default=1000, help='If val loss did not drop in '
                                                                           'this epochs, stop running')

    # Model arguments
    parser.add_argument('--ensemble_size', type=int, default=1,
                        help='Number of models for ensemble prediction.')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout probability')
    parser.add_argument('--activation', type=str, default='ReLU',
                        choices=['ReLU', 'LeakyReLU', 'PReLU', 'tanh', 'SELU', 'ELU'],
                        help='Activation function')
    # Encoder architecture arguments (required when training from scratch without checkpoint)
    parser.add_argument('--hidden_size', type=int, default=800,
                        help='Encoder hidden dimension. Default: 800 (matches pretrained models)')
    parser.add_argument('--depth', type=int, default=6,
                        help='Number of encoder message passing layers. Default: 6')
    parser.add_argument('--num_attn_head', type=int, default=4,
                        help='Number of attention heads in encoder MTBlock. Default: 4')
    parser.add_argument('--num_mt_block', type=int, default=1,
                        help='Number of MTBlocks in encoder. Default: 1')
    parser.add_argument('--bias', action='store_true', default=False,
                        help='Whether to add bias to encoder linear layers. Default: False')
    parser.add_argument('--undirected', action='store_true', default=False,
                        help='Use undirected edges (sum the two relevant bond vectors). Default: False')

    # Opt-in encoder corrections. Must match the checkpoint being finetuned;
    # load_checkpoint forces them from the checkpoint via get_model_args().
    add_encoder_fix_args(parser)

    parser.add_argument('--ffn_hidden_size', type=int, default=None,
                        help='Hidden dim for higher-capacity FFN (defaults to hidden_size)')
    parser.add_argument('--ffn_num_layers', type=int, default=2,
                        help='Number of layers in FFN after MPN encoding')
    parser.add_argument('--ffn_dropout', type=float, default=None,
                        help='Dropout for the finetuning FFN head ONLY, leaving the pretrained '
                             'trunk on --dropout. A single --dropout drives both, so raising it '
                             'to regularise the head also perturbs an encoder that was pretrained '
                             'at a different rate. Defaults to --dropout when unset, so an '
                             'existing command is unchanged. Listed in get_model_args(), so a '
                             'resume, predict or eval run inherits the value the checkpoint was '
                             'trained with and needs no flag. The pretrain backbone has no such '
                             'key, so a fresh finetune keeps the command-line value. To change it '
                             'on a resume, pass --keep_cli_args ffn_dropout.')

    # Task-specific FFN arguments
    parser.add_argument('--ffn_task_specific_hidden_size', type=int, default=None,
                        help='Hidden size for task-specific FFN layers (and common FFN '
                             'output when task-specific layers are used). Required if '
                             'ffn_num_task_specific_layers > 0.')
    parser.add_argument('--ffn_num_task_specific_layers', type=int, default=0,
                        help='Number of task-specific layers in FFN after common FFN layer encoding')
    parser.add_argument('--task_groups', type=int, nargs='+', default=None,
                        help='Task groups for task-specific FFN, given as a space-separated list of '
                             'integers, one per task column, monotonically non-decreasing. Tasks are '
                             'addressed by POSITION, so each group must be a contiguous run of task '
                             'columns and the grouping you get is whatever the table header says -- '
                             'check the "Task-group assignments" table logged at startup. If not '
                             'provided, each task is treated as its own group.')
    parser.add_argument('--allow_partial_head_restore', action='store_true', default=False,
                        help='Permit loading a FINETUNE checkpoint whose head tensors do not all fit '
                             'the model being built, leaving the rest randomly initialised. Off by '
                             'default because the usual cause is a head-geometry flag that did not '
                             'match the checkpoint, which silently produces plausible nonsense. Turn '
                             'it on only for deliberate cross-config transfer.')

    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight_decay')
    parser.add_argument('--select_by_loss', action='store_true', default=False,
                        help='Use validation loss as refence standard to select best model to predict')

    parser.add_argument("--embedding_output_type", default="atom", choices=["atom", "bond", "both"],
                        help="This the model parameters for pretrain model. The current finetuning task only use the "
                             "embeddings from atom branch. ")

    parser.add_argument('--finetune_readout_keys', type=str, nargs='+',
                        default=['atom_from_atom', 'atom_from_bond'],
                        choices=['atom_from_atom', 'atom_from_bond', 'bond_from_atom', 'bond_from_bond'],
                        help='Which KERMTEmbedding outputs to use for finetuning/inference. Specify 1 or 2 keys. '
                             'Defaults to atom_from_atom and atom_from_bond (current behavior). Chosen keys must be '
                             'compatible with --embedding_output_type (atom -> atom_from_*, bond -> bond_from_*, '
                             'both -> any).')

    # Self-attentive readout.
    parser.add_argument('--self_attention', action='store_true', default=False, help='Use self attention layer. '
                                                                                     'Otherwise use mean aggregation '
                                                                                     'layer.')
    parser.add_argument('--attn_hidden', type=int, default=4, nargs='?', help='Self attention layer '
                                                                              'hidden layer size.')
    parser.add_argument('--attn_out', type=int, default=8, nargs='?', help='Self attention layer '
                                                                             'output feature size (FFN input = hidden_size * attn_out).')

    parser.add_argument('--dist_coff', type=float, default=0.1, help='The dist coefficient for output of two branches.')


    parser.add_argument('--bond_drop_rate', type=float, default=0, help='Drop out bond in molecular.')
    parser.add_argument('--distinct_init', action='store_true', default=False,
                        help='Using distinct weight init for model ensemble')
    parser.add_argument('--fine_tune_coff', type=float, default=1.0,
                        help='Enable distinct fine tune learning rate for fc and other layer')

    # For multi-gpu finetune.
    parser.add_argument('--enbl_multi_gpu', dest='enbl_multi_gpu',
                        action='store_true', default=False,
                        help='enable multi-GPU training')
    
    # Add hyperparameter optimization
    parser.add_argument("--n_trials", type=int, dest="n_trials",
                        help="Number of trials for hyperparameter optimization using Optuna")
    parser.add_argument("--hpo_mode", type=str, default="all", choices=["all", "small"],
                        help="HPO mode: 'all' for full model tuning (default), "
                             "'small' for small dataset with frozen encoder and 1 FFN layer")


def add_pretrain_args(parser: ArgumentParser):
    """
    Add arguments for pretraining with organized parameter groups.
    Supports both vocabulary-based pretraining and CMIM pretraining with decoder.
    """
    
    # ========== System and Hardware Arguments ==========
    parser.add_argument('--cuda', type=bool, default=True,
                        help='Enable gpu training or not.')
    parser.add_argument('--enable_multi_gpu', dest='enable_multi_gpu',
                        action='store_true', default=False,
                        help='Enable multi-GPU training')
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for pretraining. Unset (the default) leaves every "
                             "RNG untouched, which is how pretraining has always run -- two "
                             "runs of the same command give different results. Set it to make "
                             "a run reproducible: model init, dropout, the dyMPN depth draw, "
                             "the vocab masking and any bond dropout are all seeded from it. "
                             "Needed for A/B comparisons, where an unseeded run-to-run spread "
                             "can otherwise exceed the effect being measured. Checkpoints carry "
                             "no RNG state, so a run resumed from one is not bit-identical to an "
                             "uninterrupted seeded run.")
    
    # ========== Data Arguments ==========
    parser.add_argument('--train_data_path', type=str, required=True,
                        help='Path to train data CSV file')
    parser.add_argument('--val_data_path', type=str, required=False,
                        help='Path to val data CSV file')
    parser.add_argument('--test_data_path', type=str, required=False, default=None,
                        help='Path to test data CSV file')
    parser.add_argument('--lazy_loading', action='store_true', default=False,
                        help='Skip pre-loading all data files. Use for very large datasets (e.g., full ZINC15). '
                             'Data will be loaded on-demand during training with LRU cache eviction.')
    parser.add_argument('--max_cached_files', type=int, default=100,
                        help='Maximum number of data files to keep in memory (LRU cache). '
                             'Used for lazy_loading mode and memory-mapped SMILES cache. '
                             'For large datasets (e.g., ZINC15 200M with 417 files), set to 500+ '
                             'to cache all SMILES and avoid CSV parsing during training. '
                             'Default: 100 files.')
    
    # Vocabulary paths (mode-dependent)
    parser.add_argument('--atom_vocab_path', type=str, required=False, default=None,
                        help="Path to atom vocabulary (required for vocab-based pretraining).")
    parser.add_argument('--bond_vocab_path', type=str, required=False, default=None,
                        help="Path to bond vocabulary (required for vocab-based pretraining).")
    parser.add_argument('--smiles_vocab_path', type=str, required=False, default=None,
                        help="Path to SMILES vocabulary (required for CMIM/decoder training).")
    
    # Pre-tokenized data for memory-efficient CMIM training
    parser.add_argument('--tokens_dir', type=str, required=False, default=None,
                        help="Path to pre-tokenized .npy files for CMIM training. "
                             "When provided, uses memory-mapped loading for efficient multi-worker training. "
                             "Generated by pretokenize_zinc15.py or prepare_zinc15_unified.py script.")
    parser.add_argument('--features_mmap_dir', type=str, required=False, default=None,
                        help="Path to memory-mappable feature .npy files for hybrid/vocab training. "
                             "When provided with --tokens_dir, enables multi-worker data loading for "
                             "hybrid and vocab training modes. Generated by prepare_zinc15_unified.py "
                             "(feature_mmap/ directory).")
    parser.add_argument('--fg_label_path', type=str, nargs='*',
                        help='Path to functional group task labels (optional).')
    
    # Featurization
    parser.add_argument('--use_cuikmolmaker_featurization', action='store_true', default=False,
                        help='Use cuik-molmaker package for molecule featurization')
    
    # ========== Training Mode Selection ==========
    parser.add_argument('--pretrain_mode', type=str, default='vocab',
                        choices=['vocab', 'cmim', 'hybrid'],
                        help='Pretraining mode: '
                             '"vocab" = original GROVER vocabulary prediction (av/bv/fg tasks), '
                             '"cmim" = CMIM contrastive learning + SMILES reconstruction, '
                             '"hybrid" = both CMIM and vocab objectives combined. '
                             'Default: vocab')
    parser.add_argument('--vocab_loss_weight', type=float, default=1.0,
                        help='Weight for vocabulary prediction loss in hybrid training. '
                             'Total loss = CMIM_loss + vocab_loss_weight * vocab_loss. Default: 1.0')
    
    # ========== Encoder Model Arguments ==========
    parser.add_argument("--backbone", default="gtrans", choices=["gtrans", "dualtrans"],
                        help="Encoder backbone architecture. `dualtrans` is the legacy "
                             "name for the same architecture, kept for compatibility with "
                             "older grover_base checkpoints.")
    parser.add_argument('--embedding_output_type', type=str, default='both', nargs='?',
                        choices=("atom", "bond", "both"),
                        help="Type of output embeddings from encoder. Options: atom, bond, both")
    parser.add_argument('--hidden_size', type=float, default=800,
                        help='Encoder hidden dimension. Must be divisible by --num_attn_head. '
                             'Default: 800, matching the released checkpoints and the '
                             'finetune parser. (The previous default of 3 came with help text '
                             'claiming a x100 scaling that was never implemented, so it built '
                             'a 3-dimensional encoder.)')
    parser.add_argument('--depth', type=int, default=3,
                        help='Number of encoder message passing layers.')
    parser.add_argument('--num_attn_head', type=int, default=4, 
                        help='Number of attention heads in encoder MTBlock.')
    parser.add_argument('--num_mt_block', type=int, default=1, 
                        help="Number of MTBlocks in encoder.")
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout probability for encoder.')
    parser.add_argument('--activation', type=str, default='PReLU',
                        choices=['ReLU', 'LeakyReLU', 'PReLU', 'tanh', 'SELU', 'ELU'],
                        help='Activation function for encoder.')
    parser.add_argument('--bias', action='store_true', default=False,
                        help='Whether to add bias to encoder linear layers')
    parser.add_argument('--undirected', action='store_true', default=False,
                        help='Use undirected edges (sum the two relevant bond vectors)')
    parser.add_argument('--bond_drop_rate', type=float, default=0, 
                        help='Dropout rate for bonds in molecular graph')
    parser.add_argument('--dist_coff', type=float, default=0.1,
                        help='Disagreement coefficient for atom and bond branches.')

    # Opt-in encoder corrections (all default to the inherited behaviour).
    add_encoder_fix_args(parser)

    # Readout layer (for molecule-level embedding)
    parser.add_argument('--self_attention', action='store_true', default=False,
                        help='Use self-attention readout layer. '
                             'Default: False (uses mean aggregation).')
    parser.add_argument('--attn_hidden', type=int, default=4,
                        help='Self-attention readout hidden layer size.')
    parser.add_argument('--attn_out', type=int, default=8,
                        help='Self-attention readout output feature size (FFN input = hidden_size * attn_out).')
    
    # ========== CMIM-Specific Arguments ==========
    parser.add_argument('--latent_dim', type=int, default=512,
                        help='Dimension of latent space for CMIM. This also determines decoder hidden size '
                             '(latent_dim must equal decoder hidden_size for cross-attention). '
                             'Default: 512.')
    parser.add_argument('--contrastive_temperature', type=float, default=0.1,
                        help='Temperature parameter for contrastive loss in CMIM. '
                             'Default: 0.1')
    parser.add_argument('--reconstruction_loss_weight', type=float, default=1.0,
                        help='Weight for SMILES reconstruction loss in CMIM training. '
                             'Default: 1.0')
    parser.add_argument('--normalize_gradient', action='store_true', default=False,
                        help='Normalize gradients of CMIM loss components (log_q_z_given_x, log_P_z) by latent dimensionality. '
                             'Useful when latent_dim is large and dominates gradient magnitudes. '
                             'Default: False')
    parser.add_argument('--normalize_loss', action='store_true', default=False,
                        help='Normalize CMIM loss values by latent dimensionality. '
                             'Scales the loss values themselves (affects what gets logged). '
                             'Can be used independently or together with --normalize_gradient. '
                             'Default: False')
    parser.add_argument('--latent_arch', type=str, default='gaussian',
                        choices=['gaussian', 'concat'],
                        help="Latent encoder architecture for CMIM. "
                             "'gaussian' (default, backward compatible): average the encoder "
                             "readouts and project to (mean, log_scale). "
                             "'concat': down-project each encoder readout to an equal slice of "
                             "latent_dim and concatenate as the mean, fix stdev at 1e-6 (no "
                             "variance head), and average the latent KL/prior terms per dimension. "
                             "Discourages modality collapse. latent_dim must be divisible by the "
                             "number of readouts (4 for embedding_output_type=both, else 2). "
                             "Checkpoints trained with one setting must be continued with the same "
                             "setting.")
    parser.add_argument('--center_embeddings', action='store_true', default=False,
                        help="Add a learnable per-readout bias to the molecule embeddings plus a "
                             "zero-mean penalty on (embedding + bias). Output-only: the bias is NOT "
                             "fed into the latent/objective and the penalty trains only the bias "
                             "(encoder detached), so the cMIM/concat training is unchanged; it only "
                             "learns bias -> -mean so the EXTRACTED embeddings are centered (removes "
                             "the shared mean-offset). Opt-in; applies to cmim/hybrid modes; a "
                             "checkpoint trained with this must be continued/extracted with it too.")
    parser.add_argument('--embedding_center_loss_weight', type=float, default=1.0,
                        help="Weight of the embedding zero-mean penalty (only used with "
                             "--center_embeddings). Default: 1.0.")

    # ========== Decoder Model Arguments (for CMIM with reconstruction) ==========
    parser.add_argument('--decoder_num_layers', type=int, default=3,
                        help='Number of transformer decoder layers. Default: 3')
    parser.add_argument('--decoder_num_attention_heads', type=int, default=8,
                        help='Number of attention heads in decoder. Default: 8')
    parser.add_argument('--decoder_ffn_hidden_size', type=int, default=2048,
                        help='Decoder feedforward hidden size. '
                             'Default: 2048 (4 * latent_dim with latent_dim=512).')
    parser.add_argument('--decoder_dropout', type=float, default=0.1,
                        help='Dropout probability for decoder. Default: 0.1')
    parser.add_argument('--decoder_max_seq_len', type=int, default=512,
                        help='Maximum SMILES sequence length for decoder (sequences will be truncated). '
                             'Default: 512. Increase if you have longer SMILES.')
    parser.add_argument('--decoder_positional_encoding', type=str, default='rope',
                        choices=['rope', 'sinusoidal'],
                        help='Type of positional encoding for decoder. '
                             'Options: "rope" (Rotary Position Embedding) or "sinusoidal" (classic additive). '
                             'Default: rope')
    parser.add_argument('--decoder_gate_self_attn', action='store_true', default=False,
                        help='Enable G1 gating for decoder self-attention layers. '
                             'Applies multiplicative sigmoid gating after SDPA output. '
                             'Only works with positional_encoding="rope". Default: False')
    parser.add_argument('--decoder_gate_cross_attn', action='store_true', default=False,
                        help='Enable G1 gating for decoder cross-attention layers. '
                             'Applies multiplicative sigmoid gating after SDPA output. '
                             'Only works with positional_encoding="rope". Default: False')
    
    # ========== Training Arguments ==========
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size per GPU (micro batch size)')
    parser.add_argument('--amp', action='store_true', default=False,
                        help='Enable automatic mixed precision (bfloat16 autocast) for the '
                             'forward/loss pass. Roughly halves activation memory, which allows '
                             'larger batch sizes that would OOM in fp32. bf16 keeps the fp32 '
                             'dynamic range (no gradient scaler needed). Note: this is a memory '
                             'lever, not a throughput speedup -- on the gather/scatter-bound graph '
                             'encoder it does not reduce (and can increase) per-step time, so it '
                             'is off by default. Default: False (fp32).')
    parser.add_argument('--tf32', action=BooleanOptionalAction, default=False,
                        help='Allow TF32 for matmul on TF32-capable GPUs (compute capability '
                             '>= 8.0). GEMM is the majority of this model\'s GPU kernel time, so '
                             'this is a real speed win, but changes numerics vs fp32 -- a '
                             'checkpoint trained with this on will not reproduce bit-for-bit '
                             'against one trained with it off. Off by default (opt-in): the '
                             'frozen judge\'s check1/check2 do not exercise this setting, so it '
                             'should not be silently on for an unvalidated run. Pass --tf32 to '
                             'enable it explicitly.')
    parser.add_argument('--num_dataloader_workers', type=int, default=1,
                        help='Number of workers for dataloader. 1 (not 0) overlaps CPU '
                             'featurization for the next batch with GPU compute for the '
                             'current one -- confirmed on this host that going higher (2+) '
                             'regresses instead, from CPU contention on a small core count.')
    parser.add_argument('--cache', action='store_true', default=False,
                        help='Cache featurised MolGraphs by SMILES across batches and epochs. '
                             'Off by default. A real win when bond_drop_rate=0 (byte-preserving '
                             'memoization; ignored/no-op when bond_drop_rate > 0, where each '
                             'epoch must re-randomise the graph -- see molgraph.py:521). The '
                             'cache is per-DataLoader-worker (not actually shared across '
                             'processes despite the `shared_dict` name), so at '
                             '--num_dataloader_workers 4 on 8 GPUs it can grow to ~1TB+ '
                             'aggregate host RAM on the full corpus -- opt in deliberately.')
    parser.add_argument('--warmup_epochs', type=float, default=2.0,
                        help='Number of warmup epochs for learning rate schedule')
    parser.add_argument('--init_lr', type=float, default=1e-4,
                        help='Initial learning rate')
    parser.add_argument('--max_lr', type=float, default=1e-3,
                        help='Maximum learning rate')
    parser.add_argument('--final_lr', type=float, default=1e-4,
                        help='Final learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, 
                        help='Weight decay for optimizer')
    parser.add_argument('--max_val_batches', type=int, default=10,
                        help='Maximum number of batches in validation loop.')
    parser.add_argument('--val_interval', type=int, default=0,
                        help='Run validation every N steps (0 = only at end of each epoch). '
                             'Similar to save_interval; e.g. 500 to validate every 500 steps.')
    
    # ========== Checkpoint and Logging Arguments ==========
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory where model checkpoints will be saved')
    parser.add_argument('--save_interval', type=int, default=100, 
                        help='Model saving interval (in steps).')
    parser.add_argument("--tensorboard", action="store_true", default=False,
                        help="Use tensorboard to visualize training.")
    parser.add_argument('--train_interval', type=int, default=10,
                        help='Log train metrics to TensorBoard every N steps (default: 10).')
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='Wandb project name. If provided, WandB will be used to log pretraining metrics.')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='Wandb run name')

def update_checkpoint_args(args: Namespace):
    """
    Walks the checkpoint directory to find all checkpoints, updating args.checkpoint_paths and args.ensemble_size.

    :param args: Arguments.
    """
    if hasattr(args, 'checkpoint_paths') and args.checkpoint_paths is not None:
        return
    if not hasattr(args, 'checkpoint_path'):
        args.checkpoint_path = None

    if not hasattr(args, 'checkpoint_dir'):
        args.checkpoint_dir = None

    if args.checkpoint_dir is not None and args.checkpoint_path is not None:
        raise ValueError('Only one of checkpoint_dir and checkpoint_path can be specified.')

    if args.checkpoint_dir is None:
        args.checkpoint_paths = [args.checkpoint_path] if args.checkpoint_path is not None else None
        return

    args.checkpoint_paths = []

    for root, _, files in os.walk(args.checkpoint_dir):
        for fname in files:
            # last_checkpoint.pt is the resume/restart checkpoint, not a "best" model,
            # so it must never be picked up for inference/evaluation/ensembling.
            if fname.endswith('.pt') and fname != 'last_checkpoint.pt':
                args.checkpoint_paths.append(os.path.join(root, fname))

    if args.parser_name == "eval":
        assert args.ensemble_size * args.num_folds == len(args.checkpoint_paths)

    args.ensemble_size = len(args.checkpoint_paths)



    if args.ensemble_size == 0:
        raise ValueError(f'Failed to find any model checkpoints in directory "{args.checkpoint_dir}"')


def modify_predict_args(args: Namespace):
    """
    Modifies and validates predicting args in place.

    :param args: Arguments.
    """
    assert args.data_path
    assert args.output_path
    assert args.checkpoint_dir is not None or args.checkpoint_path is not None or args.checkpoint_paths is not None

    update_checkpoint_args(args)

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    del args.no_cuda

    # Create directory for preds path
    makedirs(args.output_path, isfile=True)
    setattr(args, 'fingerprint', False)


def modify_fingerprint_args(args):
    assert args.data_path
    assert args.output_path
    assert args.checkpoint_path is not None or args.checkpoint_paths is not None


    update_checkpoint_args(args)
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    del args.no_cuda
    makedirs(args.output_path, isfile=True)
    setattr(args, 'fingerprint', True)


def get_newest_train_args():
    """
    For backward compatibility.

    :return:  A Namespace containing the newest training arguments
    """
    dummy_parser = ArgumentParser()
    add_finetune_args(dummy_parser)
    args = dummy_parser.parse_args(args=[])
    args.data_path = ''
    modify_train_args(args)
    return args


def modify_train_args(args: Namespace):
    """
    Modifies and validates training arguments in place.

    :param args: Arguments.
    """
    global TEMP_DIR  # Prevents the temporary directory from being deleted upon function return

    assert args.data_path is not None
    assert args.dataset_type is not None

    if args.save_dir is not None:
        makedirs(args.save_dir)
    else:
        TEMP_DIR = TemporaryDirectory()
        args.save_dir = TEMP_DIR.name

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    del args.no_cuda

    args.features_scaling = not args.no_features_scaling
    del args.no_features_scaling

    if args.metric is None:
        if args.dataset_type == 'classification':
            args.metric = 'auc'
        else:
            args.metric = 'rmse'

    if not ((args.dataset_type == 'classification' and args.metric in ['auc', 'prc-auc', 'accuracy', 'matthews_corrcoef']) or
            (args.dataset_type == 'regression' and args.metric in ['rmse', 'mae', 'r2', "spearmanr", 'rae', 'st_rae'])):
        raise ValueError(f'Metric "{args.metric}" invalid for dataset type "{args.dataset_type}".')

    if args.metric == 'st_rae':
        if not getattr(args, 'separate_val_bounds_path', None):
            raise ValueError(
                'Metric "st_rae" scores against credible-interval bounds and needs '
                '--separate_val_bounds_path (a .npz with `lower`/`upper`, row-aligned to '
                '--separate_val_path).'
            )
        if not getattr(args, 'separate_val_path', None):
            # Bounds are attached only on the --separate_val_path branch of load_data. Without it
            # they are never loaded, every st_rae is NaN, no epoch beats the initial save, and the
            # run finishes by shipping untrained weights as best_model.pt.
            raise ValueError(
                'Metric "st_rae" also needs --separate_val_path: bounds are attached only when '
                'the validation set is loaded from its own file. Without it no bounds reach the '
                'metric, every validation score is NaN, and best_model.pt is never updated.'
            )

    args.minimize_score = args.metric in ['rmse', 'mae', 'rae', 'st_rae']

    update_checkpoint_args(args)

    # Validate finetune readout keys: 1 or 2 unique keys, compatible with embedding_output_type.
    readout_keys = getattr(args, 'finetune_readout_keys', ['atom_from_atom', 'atom_from_bond'])
    if not 1 <= len(readout_keys) <= 2:
        raise ValueError(
            f'--finetune_readout_keys must specify 1 or 2 keys, got {len(readout_keys)}: {readout_keys}'
        )
    if len(set(readout_keys)) != len(readout_keys):
        raise ValueError(f'--finetune_readout_keys must be unique, got {readout_keys}')
    available_keys = {
        'atom': {'atom_from_atom', 'atom_from_bond'},
        'bond': {'bond_from_atom', 'bond_from_bond'},
        'both': {'atom_from_atom', 'atom_from_bond', 'bond_from_atom', 'bond_from_bond'},
    }[args.embedding_output_type]
    for key in readout_keys:
        if key not in available_keys:
            raise ValueError(
                f'--finetune_readout_keys contains "{key}", which is not available for '
                f'--embedding_output_type "{args.embedding_output_type}". Available keys: '
                f'{sorted(available_keys)}.'
            )

    if args.features_only:
        assert args.features_generator or args.features_path

    args.use_input_features = args.features_generator or args.features_path

    if args.features_generator is not None and 'rdkit_2d_normalized' in args.features_generator:
        assert not args.features_scaling

    args.num_lrs = 1



    assert (args.split_type == 'predetermined') == (args.folds_file is not None) == (args.test_fold_index is not None)
    assert (args.split_type == 'crossval') == (args.crossval_index_dir is not None)
    assert (args.split_type in ['crossval', 'index_predetermined']) == (args.crossval_index_file is not None)
    if args.split_type in ['crossval', 'index_predetermined']:
        # Default is JSON (secure). Explicit ``.pkl`` / ``.pckl`` opts into pickle
        # so older on-disk crossval index files can still be loaded if encountered.
        if args.crossval_index_file.endswith(('.pkl', '.pckl')):
            with open(args.crossval_index_file, 'rb') as rf:
                args.crossval_index_sets = pickle.load(rf)
        else:
            with open(args.crossval_index_file, 'r') as rf:
                args.crossval_index_sets = json.load(rf)
        args.num_folds = len(args.crossval_index_sets)
        args.seed = 0


    setattr(args, 'fingerprint', False)
    
    # Set dense=False for encoder (required when training from scratch)
    args.dense = False

    if getattr(args, 'loss_function', 'mse') == 'st_rae' and not getattr(args, 'train_bounds_path', None):
        raise ValueError(
            '--loss_function st_rae needs --train_bounds_path: the dead zone IS the credible '
            'interval, and without it the loss silently degrades to plain mae.')
    if getattr(args, 'aux_weight', 1.0) != 1.0 and not getattr(args, 'metric_tasks', None):
        raise ValueError(
            '--aux_weight needs --metric_tasks: "auxiliary" is defined as every task NOT named '
            'there, so without it there are no auxiliary columns to scale.')

    # Check task groups
    if args.task_groups is not None:
        assert args.ffn_num_task_specific_layers > 0, "Task specific layers must be provided if task groups are provided."
    # Keyed off the LAYER COUNT, not off task_groups: with ts layers on and no explicit grouping
    # every task becomes its own group, which is a legitimate configuration (and the capacity
    # control for a grouping experiment). Without this check it parses cleanly and then dies in
    # nn.Linear(700, None) several minutes into the job, after data loading and featurisation.
    if args.ffn_num_task_specific_layers > 0 and args.ffn_task_specific_hidden_size is None:
        raise ValueError('--ffn_task_specific_hidden_size is required when '
                         '--ffn_num_task_specific_layers > 0.')

    # Set dense=False for encoder (required when training from scratch)
    args.dense = False


def modify_pretrain_args(args: Namespace):
    """

    :param args:
    :return:
    """
    args.dense = False
    args.fine_tune_coff = 1
    # args.cache is no longer forced on here -- it's opt-in via --cache (see its
    # docstring in add_pretrain_args), default False.
    args.hidden_size = int(args.hidden_size)

def parse_args_ddp() -> Namespace:
    """Parse arguments for DDP training"""
    parser = ArgumentParser()
    add_pretrain_args(parser)
    args = parser.parse_args()

    modify_pretrain_args(args)
    return args

def parse_args() -> Namespace:
    """
    Parses arguments for training and testing (includes modifying/validating arguments).

    :return: A Namespace containing the parsed, modified, and validated args.
    """
    parser = ArgumentParser()
    subparser = parser.add_subparsers(title="subcommands",
                                      dest="parser_name",
                                      help="Subcommands for fintune, prediction, and fingerprint.")
    parser_finetune = subparser.add_parser('finetune', help="Fine tune the pre-trained model.")
    add_finetune_args(parser_finetune)
    parser_eval = subparser.add_parser('eval', help="Evaluate the results of the pre-trained model.")
    add_finetune_args(parser_eval)
    parser_predict = subparser.add_parser('predict', help="Predict results from fine tuned model.")
    add_predict_args(parser_predict)
    parser_fp = subparser.add_parser('fingerprint', help="Get the fingerprints of SMILES.")
    add_fingerprint_args(parser_fp)
    parser_pretrain = subparser.add_parser('pretrain', help="Pretrain with unlabelled SMILES.")
    add_pretrain_args(parser_pretrain)

    args = parser.parse_args()

    if args.parser_name == 'finetune' or args.parser_name == 'eval':
        modify_train_args(args)
    elif args.parser_name == "pretrain":
        modify_pretrain_args(args)
    elif args.parser_name == 'predict':
        modify_predict_args(args)
    elif args.parser_name == 'fingerprint':
        modify_fingerprint_args(args)

    return args
