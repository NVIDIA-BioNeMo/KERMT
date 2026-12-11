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
The training function used in the finetuning task.
"""
import csv
import functools
import logging
import os
import json
import pickle  # noqa: F401  (kept; available if a caller wants to load legacy .pckl splits)
import time
from argparse import Namespace
from logging import Logger
from typing import List

import numpy as np
import pandas as pd
try:
    import wandb
except ImportError:
    wandb = None
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from kermt.data import MolCollator
from kermt.data import StandardScaler
from kermt.data.kermtdataset import setup_cuik_molmaker_features
from kermt.util.loss import MTLLoss
from kermt.util.metrics import get_metric_func
from kermt.util.nn_utils import param_count_trainable, param_count_total
from kermt.util.scheduler import NoamLR
from kermt.util.utils import build_optimizer, build_lr_scheduler, makedirs, load_checkpoint, get_loss_func, \
    save_checkpoint, build_model, save_model_for_restart
from kermt.util.utils import get_class_sizes, get_data, split_data, get_task_names, validate_task_groups
from task.predict import predict, evaluate, evaluate_predictions



def current_lr(scheduler, optimizer):
    """The head group's learning rate, for whichever scheduler is in use.

    NoamLR exposes get_lr(); ReduceLROnPlateau does not -- it mutates the optimiser directly and
    offers get_last_lr() only on newer torch. Reading the optimiser works for both and is the
    thing actually in effect.
    """
    return optimizer.param_groups[-1]['lr']


def build_half_widths(args, smiles, n_tasks, scaler=None, logger=None):
    """SMILES -> (n_tasks,) credible-interval HALF-WIDTH, for --loss_function st_rae.

    Same shape, same keying and the same row-alignment contract as build_label_weights, because
    it reads the same side-car; kept separate because it feeds the loss rather than scaling it.

    Cells with no interval get 0, which makes st_rae fall back to plain |y - p| on them. That is
    exactly what kermt/util/metrics.py does when scoring (`outside = |t - p|` where the bound is
    missing), so training and scoring agree cell for cell. An auxiliary target from a
    single-concentration screen rather than a dose-response fit is such a cell: it has no
    interval and is trained on plain absolute error.
    """
    if getattr(args, 'loss_function', 'mse') != 'st_rae':
        return None
    path = getattr(args, 'train_bounds_path', None)
    if path is None:
        raise ValueError('--loss_function st_rae needs --train_bounds_path')
    with np.load(path, allow_pickle=True) as z:
        half = np.abs(np.asarray(z['upper'], float) - np.asarray(z['lower'], float)) / 2.0
    if half.shape != (len(smiles), n_tasks):
        raise ValueError(
            f'{path} is {half.shape} but the data is ({len(smiles)}, {n_tasks}); the bounds '
            '.npz must be row-aligned to --data_path, like the features .npz')
    half = np.nan_to_num(half, nan=0.0, posinf=0.0, neginf=0.0)

    # UNITS. The loss sees STANDARDISED targets -- train.py fits a StandardScaler on the train
    # targets and trains on scaler.transform(...) -- while the credible intervals are in raw
    # target units. Comparing a standardised |y - p| against a raw-unit half-width would scale
    # the dead zone wrong by sd(y) per task; with sd(y) near 1 that looks plausible and is
    # still wrong. Validation scoring is unaffected: predictions are inverse-transformed before
    # st_rae is computed, which is why this only bites on the training side.
    if scaler is not None and getattr(scaler, 'stds', None) is not None:
        stds = np.asarray(scaler.stds, dtype=float).reshape(1, -1)
        if stds.shape[1] != n_tasks:
            raise ValueError(f'scaler has {stds.shape[1]} stds but the data has {n_tasks} tasks')
        half = half / np.where(stds > 0, stds, 1.0)
    elif logger is not None:
        logger.debug('st_rae: no target scaler supplied; the dead zone is being applied in RAW '
                     'target units, which is only correct if targets are not standardised.')

    if logger is not None:
        covered = float((half > 0).mean())
        logger.debug(f'st_rae dead zone: {covered:.1%} of cells carry an interval, '
                     f'median half-width {np.median(half[half > 0]):.3f}')
    return {sm: half[i] for i, sm in enumerate(smiles)}


def build_task_scale(args, metric_idx, n_tasks, logger=None):
    """(n_tasks,) multiplier that scales AUXILIARY columns by --aux_weight, or None.

    "Auxiliary" is every task not selected by --metric_tasks. Under the flat element-mean
    reduction, auxiliaries that hold most of the labelled cells dominate the gradient over the
    selected tasks; this is the knob for that.
    """
    w = float(getattr(args, 'aux_weight', 1.0) or 1.0)
    if w == 1.0:
        return None
    if metric_idx is None:
        raise ValueError('--aux_weight needs --metric_tasks to define which columns are auxiliary')
    scale = np.full(n_tasks, w, dtype=float)
    scale[list(metric_idx)] = 1.0
    if logger is not None:
        logger.debug(f'aux_weight {w}: scaling {n_tasks - len(metric_idx)} auxiliary column(s), '
                     f'{len(metric_idx)} scored column(s) left at 1.0')
    return scale


def build_label_weights(args, smiles, n_tasks, logger=None):
    """SMILES -> (n_tasks,) loss weight, from the train-fold credible intervals.

    Returns None when weighting is off, so the caller keeps its all-ones fast path.

    Keyed by SMILES rather than by row index because the collator hands the training loop
    `smiles_batch` and nothing else that identifies a row; the tables are one row per distinct
    molecule, so the key is unique.

    The weight is 1/max(width_or_std, floor), rescaled to mean 1 over the cells that HAVE a
    value. The rescaling is what keeps this comparable with an unweighted arm: without it the
    loss changes scale, which moves the effective learning rate and confounds the comparison.
    A labelled cell with no interval, such as an auxiliary target that does not come from a
    dose-response curve, keeps weight 1 rather than being penalised for the absence.
    """
    mode = getattr(args, 'label_weighting', 'none')
    if mode == 'none':
        return None
    path = getattr(args, 'train_bounds_path', None)
    if path is None:
        raise ValueError('--label_weighting needs --train_bounds_path')
    with np.load(path) as z:
        if mode == 'inv_interval':
            raw = np.abs(z['upper'] - z['lower'])
        else:
            if 'std' not in z:
                raise ValueError(f'{path} has no "std" array; rebuild the tables')
            raw = np.abs(z['std'])
    if raw.shape != (len(smiles), n_tasks):
        raise ValueError(
            f'{path} is {raw.shape} but the data is ({len(smiles)}, {n_tasks}); the bounds '
            '.npz must be row-aligned to --data_path, like the features .npz'
        )
    # A ZERO width is "no interval published", not "infinitely well measured". A bounds file can
    # write lower == upper on every cell that never had a dose-response fit, and 1/0 is inf,
    # which the mean-rescale then propagates to every weight. Treat them like the cells with no
    # bounds at all: weight 1, per this function's own docstring.
    have = np.isfinite(raw) & (raw > 0)
    # A fixed floor cannot serve both modes: interval widths and stds can differ several-fold, so
    # one constant can floor almost no widths and most of the stds, which would quietly flatten
    # inv_std into near-uniform weights. 0 means "10th percentile of what is actually there".
    floor = float(getattr(args, 'label_weight_floor', 0.0) or 0.0)
    if floor <= 0:
        floor = float(np.percentile(raw[have], 10)) if have.any() else 1.0
    w = np.ones_like(raw, dtype=float)
    w[have] = 1.0 / np.maximum(raw[have], floor)
    if have.any():
        w[have] /= w[have].mean()
    info = logger.info if logger is not None else print
    info(f'label weighting {mode}: {int(have.sum())}/{have.size} cells weighted, '
         f'floor {floor:.4f}, range [{w[have].min():.3f}, {w[have].max():.3f}]' if have.any()
         else f'label weighting {mode}: no finite values, every weight is 1')
    return {smi: w[i] for i, smi in enumerate(smiles)}


def _rebuild_cmm_features(collator, worker_id):
    """worker_init_fn for DataLoader workers under --use_cuikmolmaker_featurization.

    cuik_molmaker's feature-config tensors (built once in the main process by the
    collator's __init__) don't survive being pickled into a freshly-spawned worker
    process correctly -- the C++ extension's state doesn't round-trip through pickle,
    so the unpickled copy comes back with 0 feature columns instead of erroring, which
    then blows up deep inside mol2graph(). Rebuild them fresh inside each worker instead.
    Must be a module-level function (not a closure) so functools.partial(...) stays
    picklable for DataLoader's spawn workers. Same fix as the sibling pretraining branch's
    pretrain_ddp.py::_rebuild_cmm_features_and_seed.
    """
    if getattr(collator, "args", None) is not None and collator.args.use_cuikmolmaker_featurization:
        collator.cmm_feature_arrays, collator.cmm_feature_range = setup_cuik_molmaker_features(collator.args)





def build_censored(args, smiles, n_tasks, logger=None):
    """Per-(molecule, task) LEFT-CENSORING mask, or None when neither censored feature is on.

    An assay with a detection limit reports that limit as though it were a measurement, so a
    large share of its labels sit at exactly one value. The label means "at most X", not
    "equal to X", and training it as equality asserts that many distinct molecules are
    identical -- a false ordering constraint over whatever fraction of the endpoint is floored.

    The mask travels in the same .npz as the bounds: `censored` alongside `lower`/`upper`.

    `smiles` is the FULL --data_path row order, snapshotted in load_data before any split, since
    that is what the .npz is aligned to. The returned map is keyed by SMILES, so whichever rows
    end up in train_data pick up their own mask entries and the mask stays correct however
    load_data splits.

    Unrelated but worth knowing when reading a run that split internally: load_data's branch for
    a supplied val set calls split_data(..., sizes=(0.8, 0.2, 0.0)) and assigns
    `train_data, _, test_data`, so the 20% lands in the discarded val slot and test_data gets the
    empty 0.0 slot -- a fifth of the training rows is dropped and no test set is built. That is a
    separate defect in that branch, independent of censoring.
    """
    if not getattr(args, 'censored_loss', False):
        return None
    path = getattr(args, 'train_bounds_path', None)
    if path is None:
        raise ValueError('--censored_loss needs --train_bounds_path '
                         '(the censored mask lives in that .npz)')
    with np.load(path) as z:
        if 'censored' not in z:
            raise ValueError(f'{path} has no `censored` array; rebuild the folds')
        cen = np.asarray(z['censored'], dtype=bool)
    if cen.shape != (len(smiles), n_tasks):
        raise ValueError(f'{path} censored is {cen.shape} but the data is '
                         f'({len(smiles)}, {n_tasks}); it must be row-aligned to --data_path')
    info = logger.info if logger is not None else print
    info(f'censoring: {int(cen.sum())} of {cen.size} cells flagged left-censored')
    return {smi: cen[i] for i, smi in enumerate(smiles)}





def censor_gate(preds, targets, cen):
    """Multiplicative loss gate for LEFT-CENSORED cells: 0 where the penalty is waived, 1 elsewhere.

    A censored label says "at most this value". Predicting BELOW it is consistent with the
    observation and costs nothing; predicting above it is still penalised in full. Returned as a
    gate rather than applied here so it composes with the label weights, the missing-label mask
    and the st_rae dead zone rather than replacing any of them.

    `preds` is a TUPLE of readout branches in train mode. The gate reads their MEAN, which is what
    the model returns at eval (models.py: (outputs[0] + outputs[1]) / 2), so "did we under-predict"
    means the same thing during training as it does at scoring time.
    """
    p = sum(preds) / len(preds) if isinstance(preds, (tuple, list)) else preds
    return ~(cen & (p <= targets))


def train(epoch, model, data, loss_func, mtl_loss, optimizer, scheduler,
          shared_dict, args: Namespace, n_iter: int = 0,
          logger: logging.Logger = None,
          label_weights=None, half_widths=None, task_scale=None,
          censored=None, world_size: int = 1):
    """
    Trains a model for an epoch.

    :param model: Model.
    :param data: A MoleculeDataset (or a list of MoleculeDatasets if using moe).
    :param loss_func: Loss function.
    :param optimizer: An Optimizer.
    :param scheduler: A learning rate scheduler.
    :param args: Arguments.
    :param n_iter: The number of iterations (training examples) trained on so far.
    :param logger: A logger for printing intermediate results.
    :return: The total number of iterations (training examples) trained on so far.
    """
    # debug = logger.debug if logger is not None else print
    model.train()

    # data.shuffle()

    # Accumulated as a GPU scalar, read out once after the loop, instead of a .item()
    # CPU/GPU sync every batch.
    cum_loss_sum = None
    cum_iter_count = 0


    num_workers = getattr(args, 'num_workers', 0)
    if type(data) == DataLoader:
        # data is already a bound DataLoader (this job's real path: run_training builds it
        # once, with its own MolCollator, outside the epoch loop). A fresh MolCollator here
        # would be unused dead work -- constructing one every single epoch call for nothing.
        mol_loader = data
    else:
        mol_collator = MolCollator(shared_dict=shared_dict, args=args)
        _worker_init = (functools.partial(_rebuild_cmm_features, mol_collator)
                         if getattr(args, 'use_cuikmolmaker_featurization', False) and num_workers > 0
                         else None)
        mol_loader = DataLoader(data, batch_size=args.batch_size, shuffle=True,
                            num_workers=num_workers, collate_fn=mol_collator,
                            persistent_workers=num_workers > 0, worker_init_fn=_worker_init)

    for _, item in enumerate(mol_loader):
        smiles_batch, batch, features_batch, mask, targets = item
        if next(model.parameters()).is_cuda:
            mask, targets = mask.cuda(), targets.cuda()
        # Per-label loss weights, looked up by SMILES because that is the only row identity the
        # collator passes through. All-ones when --label_weighting is off, which is the
        # historical behaviour and keeps this a no-op by default.
        if label_weights is None:
            class_weights = torch.ones(targets.shape)
        else:
            class_weights = torch.tensor(
                np.stack([label_weights[s] for s in smiles_batch]),
                dtype=targets.dtype)

        # The st_rae dead zone, per (molecule, task). Looked up by SMILES for the same reason
        # the weights are: the collator passes nothing else that identifies a row.
        hw = None
        if half_widths is not None:
            hw = torch.tensor(np.stack([half_widths[s] for s in smiles_batch]),
                              dtype=targets.dtype)

        if args.cuda:
            class_weights = class_weights.cuda()
            if hw is not None:
                hw = hw.cuda()

        # Run model. optimizer.zero_grad() clears the gradient of every
        # registered parameter, including mtl_loss.log_sigma (appended to the
        # optimizer's param groups when --use_mtl_loss). model.zero_grad() alone
        # would miss it, letting the MTL task-weight gradient accumulate.
        optimizer.zero_grad()
        preds = model(batch, features_batch)
        loss = loss_func(preds, targets, half_width=hw) * class_weights * mask
        if censored is not None and getattr(args, 'censored_loss', False):
            cen = torch.tensor(np.stack([censored[s] for s in smiles_batch]),
                               dtype=torch.bool, device=loss.device)
            loss = loss * censor_gate(preds, targets, cen).to(loss.dtype)
        if task_scale is not None:
            # Broadcast over the batch: one multiplier per task column. Numerator only -- the
            # denominator below stays the unscaled mask sum, which is the intended semantics.
            loss = loss * torch.as_tensor(task_scale, dtype=loss.dtype, device=loss.device)

        if mtl_loss is not None:
            # Per-task mean loss. Under DDP the normalization must use the GLOBAL per-task
            # valid-label count, not each rank's local count: DDP averages the per-rank
            # gradients (1/world_size), so dividing by a local count weights ranks equally
            # rather than per-label and systematically down-weights tasks whose labels land on
            # only a subset of ranks. So all-reduce the count (not the loss sum, which stays
            # local so each rank differentiates only its own samples), then scale by world_size
            # to cancel DDP's 1/world_size average -> the net normalization is the true global
            # per-label mean, matching a single-GPU run. Reduces to the old local mean when
            # world_size == 1 or per-rank counts are equal.
            task_mask_sum = mask.sum(axis=0)
            if world_size > 1 and dist.is_initialized():
                dist.all_reduce(task_mask_sum, op=dist.ReduceOp.SUM)
            task_mask_sum = torch.clamp(task_mask_sum, min=1.0)  # Avoid division by zero
            task_losses = world_size * loss.sum(axis=0) / task_mask_sum
            loss = mtl_loss(task_losses)
        else:
            # Same global-count normalization for the single pooled loss (see the MTL branch).
            mask_sum = mask.sum()
            if world_size > 1 and dist.is_initialized():
                dist.all_reduce(mask_sum, op=dist.ReduceOp.SUM)
            denom = torch.clamp(mask_sum, min=1.0)
            # world_size==1 skips the now-redundant *1 kernel launch; byte-identical result.
            loss = loss.sum() / denom if world_size == 1 else world_size * loss.sum() / denom

        # Dead-code loss_sum/iter_count accumulator removed (never read) -- was a second,
        # redundant .item() GPU sync on top of this one.
        loss_detached = loss.detach().double()
        cum_loss_sum = loss_detached if cum_loss_sum is None else cum_loss_sum + loss_detached
        cum_iter_count += 1

        loss.backward()

        # Under DDP, the model's gradients are all-reduced automatically by the
        # DDP wrapper. mtl_loss is a separate module (not DDP-wrapped) whose
        # log_sigma is registered in the optimizer, so its gradient must be
        # averaged across ranks manually to keep the learned task weights in sync.
        if world_size > 1 and mtl_loss is not None and dist.is_initialized():
            for p in mtl_loss.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad /= world_size

        optimizer.step()

        if isinstance(scheduler, NoamLR):
            scheduler.step()

        n_iter += args.batch_size

        #if (n_iter // args.batch_size) % args.log_frequency == 0:
        #    lrs = scheduler.get_lr()
        #    loss_avg = loss_sum / iter_count
        #    loss_sum, iter_count = 0, 0
        #    lrs_str = ', '.join(f'lr_{i} = {lr:.4e}' for i, lr in enumerate(lrs))
        # if cum_iter_count % 10 == 0:
        #     current_mem, peak_mem = get_memory_usage()
        #     print(f"After {cum_iter_count} iterations: {current_mem}MB, {peak_mem}MB")

    return n_iter, cum_loss_sum.item() / cum_iter_count



def resolve_metric_tasks(names, task_names):
    """Indices --metric_tasks selects on, or None meaning all of them."""
    if not names:
        return None
    lookup = {t: i for i, t in enumerate(task_names)}
    idx, missing = [], []
    for n in names:
        (idx.append(lookup[n]) if n in lookup else missing.append(n))
    if missing:
        raise ValueError(f'--metric_tasks: no such task(s) {missing}. Available: {task_names}')
    return sorted(set(idx))


def selected_mean(values, idx):
    """Mean over the selected tasks, or over all of them when idx is None."""
    a = np.asarray(values, dtype=float)
    if idx is not None:
        a = a[idx]
    if a.size == 0 or not np.isfinite(a).any():
        # A task subset can legitimately be all-NaN -- a fold where none of the selected tasks
        # has a validation label. Return nan quietly rather than emitting "Mean of empty slice"
        # once per epoch.
        return float('nan')
    return float(np.nanmean(a))


def run_training(args: Namespace, logger: Logger = None, return_val=False,
                 rank: int = 0, world_size: int = 1) -> List[float]:
    """
    Trains a model and returns test scores on the model checkpoint with the highest validation score.

    :param args: Arguments.
    :param logger: Logger.
    :param rank: DDP process rank (0 for single-process / non-DDP runs).
    :param world_size: number of DDP processes (1 for non-DDP runs).
    :return: A list of ensemble scores for each task.
    """
    # DDP is active only when a process group has been initialized (i.e. launched
    # with WORLD_SIZE>1 via `main.py finetune`, which spawns one process per GPU).
    # `python main.py finetune ...` without WORLD_SIZE keeps world_size=1,
    # is_distributed=False, and behaves exactly as before.
    is_distributed = dist.is_available() and dist.is_initialized()
    is_main = (rank == 0)

    if logger is not None and is_main:
        debug, info = logger.debug, logger.info
    else:
        # Non-rank-0 processes stay silent; single-process runs without a logger print.
        debug = info = (print if is_main else (lambda *a, **k: None))


    # pin GPU. Under DDP the device was already pinned to `rank` in ddp_setup;
    # only honor args.gpu for single-process runs.
    if not is_distributed and args.gpu is not None:
        torch.cuda.set_device(args.gpu)

    # TF32 is a process-wide setting, applied once by the entry point (main.py,
    # main_hpo.py, or each DDP worker in _finetune_ddp_worker) via
    # kermt.util.utils.setup_tf32, tied to --tf32 -- not set here, so every entry point
    # (including predict/fingerprint, which never call run_training) stays consistent.

    features_scaler, scaler, shared_dict, test_data, train_data, val_data, data_smiles = \
        load_data(args, debug, logger)

    # Default return value; overwritten with real scores on rank 0 after test eval.
    ensemble_scores = [float('nan')] * args.num_tasks

    if args.task_groups is not None:
        validate_task_groups(args.task_groups, args.num_tasks, args.task_names, info)

    # Snapshot what the COMMAND LINE asked for, before any checkpoint can override it. Compared
    # against the effective values after load_checkpoint below.
    head_geometry_cli = {k: getattr(args, k, None) for k in
                         ('task_groups', 'ffn_num_task_specific_layers',
                          'ffn_task_specific_hidden_size')}

    metric_func = get_metric_func(metric=args.metric)
    # Reported alongside the primary each epoch; selection stays on metric_func.
    extra_metric_funcs = {m: get_metric_func(metric=m)
                          for m in getattr(args, 'extra_metrics', []) or []
                          if m != args.metric}

    # Set up test set evaluation
    test_smiles, test_targets = test_data.smiles(), test_data.targets()
    sum_test_preds = np.zeros((len(test_smiles), args.num_tasks))
    
    # Check if test data is blinded (no target columns)
    is_blinded_test = len(test_targets) == 0 or (len(test_targets) > 0 and len(test_targets[0]) == 0)

    # Train ensemble of models
    for model_idx in range(args.ensemble_size):
        save_dir = os.path.join(args.save_dir, f'model_{model_idx}')
        makedirs(save_dir)
        
        # Initialize TensorBoard writer if enabled (rank 0 only under DDP)
        if args.tensorboard and is_main:
            writer = SummaryWriter(save_dir)

        # Load/build model
        start_epoch = 0  # Default: start from epoch 0
        if args.checkpoint_paths is not None:
            if len(args.checkpoint_paths) == 1:
                cur_model = 0
            else:
                cur_model = model_idx
            debug(f'Loading model {cur_model} from {args.checkpoint_paths[cur_model]}')
            model, loaded_ckpt_state = load_checkpoint(args.checkpoint_paths[cur_model], current_args=args, logger=logger)
            # The three head-geometry arguments are in get_model_args(), so load_checkpoint has just
            # overwritten whatever the command line asked for. That is correct and wanted when the
            # command line said nothing -- it is how LP-FT stage 2 inherits the probe's head without
            # restating the flags. It is NOT acceptable when the command line asked for one geometry
            # and the checkpoint supplied another: "probe ungrouped, then finetune grouped" is not
            # expressible, and silently downgrading it produces a run with no tiers whose log still
            # shows the requested grouping (validate_task_groups ran ~40 lines above, BEFORE the
            # load). Fail loudly instead; the probe is the arm that must carry the flags.
            for _key, _default in (('task_groups', None),
                                   ('ffn_num_task_specific_layers', 0),
                                   ('ffn_task_specific_hidden_size', None)):
                _asked = head_geometry_cli.get(_key)
                _effective = getattr(args, _key, _default)
                if _asked != _default and _asked != _effective:
                    raise ValueError(
                        f'--{_key} was given as {_asked!r} on the command line, but the checkpoint '
                        f'{args.checkpoint_paths[cur_model]} was trained with {_effective!r} and its '
                        f'value wins (the head-geometry arguments are restored from the checkpoint, '
                        f'like the encoder geometry). Finetuning from a checkpoint cannot change the '
                        f'head shape. Train the probe with the same head flags, or start this run '
                        f'from the pretrained backbone instead.')
            # Re-log the assignments from the EFFECTIVE value: the table emitted before the load
            # describes the command line, and it is the only run-time evidence of which columns
            # share a tier.
            if args.task_groups is not None:
                validate_task_groups(args.task_groups, args.num_tasks, args.task_names, info)
        else:
            debug(f'Building model {model_idx}')
            model = build_model(model_idx=model_idx, args=args)
            loaded_ckpt_state = {}

        # Get loss and metric functions
        # Train on every task, but SELECT on a subset when asked. Resolved once: task_names are
        # fixed for the fold, and a typo must fail here rather than after the first epoch.
        metric_idx = resolve_metric_tasks(getattr(args, 'metric_tasks', None), args.task_names)
        if metric_idx is not None:
            debug(f'selecting on {len(metric_idx)}/{len(args.task_names)} task(s): '
                  f'{[args.task_names[i] for i in metric_idx]}')

        loss_func = get_loss_func(args, model)

        if args.use_mtl_loss:
            mtl_loss = MTLLoss(args.num_tasks)
        else:
            mtl_loss = None

        debug(model)
        debug(f'Number of trainable parameters = {param_count_trainable(model):,}')
        debug(f'Number of total parameters = {param_count_total(model):,}')
        if args.cuda:
            debug('Moving model to cuda')
            model = model.cuda()
            if mtl_loss is not None:
                mtl_loss = mtl_loss.cuda()
        optimizer = build_optimizer(model, args)
        if args.use_mtl_loss:
            # Train log_sigma with same LR as task head (FFN params), not encoder
            optimizer.param_groups[1]['params'].append(mtl_loss.log_sigma)

        # Try to load optimizer state - only use start_epoch if optimizer loads successfully
        # (indicates resuming a finetune job vs starting fresh from pretrain checkpoint)
        # --ignore_checkpoint_optimizer makes this a WEIGHTS-ONLY load. That is what lets a
        # second training phase start from a previous run's final weights: last_checkpoint.pt
        # carries optimizer/scheduler/epoch, and without the flag start_epoch jumps to where that
        # run stopped and the new run trains for zero epochs.
        if args.checkpoint_paths is not None and "optimizer" in loaded_ckpt_state \
                and not getattr(args, 'ignore_checkpoint_optimizer', False):
            try:
                print(f"Loading optimizer state from checkpoint: {args.checkpoint_paths[cur_model]}")
                optimizer.load_state_dict(loaded_ckpt_state["optimizer"])
                # Only resume from checkpoint epoch if optimizer loaded successfully
                if "epoch" in loaded_ckpt_state:
                    start_epoch = loaded_ckpt_state["epoch"]
                    print(f"Resuming from epoch {start_epoch}")
            except ValueError as e:
                print(f"Could not load optimizer state (model structure may differ): {e}")
                print("Starting fresh finetuning from epoch 0.")

        # A restart checkpoint written before best-so-far tracking cannot be resumed: starting
        # the thresholds at inf would let a worse post-resume epoch overwrite the best checkpoint.
        # Checked here, outside the try above and before anything is written to save_dir.
        if start_epoch > 0:
            _missing = [k for k in ('best_score', 'min_val_loss', 'best_epoch')
                        if k not in loaded_ckpt_state]
            if _missing:
                raise ValueError(
                    f'{args.checkpoint_paths[cur_model]} predates best-so-far tracking (it has no '
                    f'{", ".join(_missing)}), so resuming it would reset the best-checkpoint '
                    f'thresholds. To reuse its weights, rerun with --ignore_checkpoint_optimizer '
                    f'(weights-only, starts at epoch 0).')

        # Ensure that model is saved in correct location for evaluation if 0 epochs.
        # On resume (start_epoch > 0) do not clobber an already-saved best_model.pt.
        _best_name = getattr(args, 'best_model_filename', 'model.pt')
        _init_model_path = os.path.join(save_dir, _best_name)
        if is_main and not (start_epoch > 0 and os.path.exists(_init_model_path)):
            save_checkpoint(_init_model_path, model, scaler, features_scaler, args)

        # Learning rate schedulers. Pass world_size so steps-per-epoch accounts
        # for the DistributedSampler sharding the data across ranks.
        scheduler = build_lr_scheduler(optimizer, args, world_size=world_size)
        # Only load scheduler state if we're resuming (start_epoch > 0 means optimizer loaded successfully)
        if start_epoch > 0 and "scheduler" in loaded_ckpt_state:
            try:
                print(f"Loading scheduler state from checkpoint: {args.checkpoint_paths[cur_model]}")
                scheduler.load_state_dict(loaded_ckpt_state["scheduler"])
            except (ValueError, KeyError) as e:
                print(f"Could not load scheduler state: {e}")
                print("Starting with fresh scheduler state.")

        # mol2graph cache for the train collator. Fresh per run, so this is byte-preserving;
        # without --cache nothing is stored in it either way.
        feat_cache = {}

        # train_data is still a MoleculeDataset here and stays one: the loader is bound to
        # train_loader below, not back onto train_data. That removes the old ordering
        # constraint that these three had to be built before the rebind.
        label_weights = build_label_weights(
            args, train_data.smiles(), args.num_tasks, logger)
        half_widths = build_half_widths(
            args, train_data.smiles(), args.num_tasks, scaler, logger)
        censored = build_censored(args, data_smiles, args.num_tasks, logger)
        task_scale = build_task_scale(args, metric_idx, args.num_tasks, logger)

        # Wrap in DDP for data-parallel training (optimizer was built on the
        # unwrapped model above, so its encoder/FFN param-group split is intact).
        # find_unused_parameters=True: the finetune model can carry parameters
        # not exercised by every forward (e.g. encoder sub-paths / heads retained
        # from the loaded pretrain checkpoint that the FFN task head does not use).
        # DDP would otherwise error ("expected to have finished reduction ...").
        if is_distributed:
            model = DDP(model, device_ids=[rank], find_unused_parameters=True)
        # Unwrapped handle for eval and checkpoint saving (portable, non-DDP state dict).
        core_model = model.module if is_distributed else model

        # Build data_loader. Under DDP, a DistributedSampler shards the train set
        # across ranks and owns the shuffling (loader shuffle must be False).
        shuffle = True
        mol_collator = MolCollator(shared_dict=feat_cache, args=args)
        # Warm the rdkit2d descriptor cache for the whole train set before the
        # DataLoader forks workers, so every forked worker inherits it via
        # copy-on-write instead of each recomputing its own share.
        if mol_collator.rdkit2d_featurizer is not None:
            train_smiles = train_data.smiles()
            to_compute = [s for s in train_smiles if s not in mol_collator.feature_cache]
            if to_compute:
                computed = mol_collator.rdkit2d_featurizer.featurize(to_compute)
                for s, feat in zip(to_compute, computed):
                    mol_collator.feature_cache[s] = feat
        # Featurisation is the binding constraint here, not the GPU: without --cache every batch
        # re-runs RDKit on every molecule. With num_workers=0 that happens serially
        # in the main process while the GPU waits.
        # persistent_workers keeps the pool alive across epochs so the pool is not rebuilt 100x.
        _nw = getattr(args, 'num_workers', 0)
        _worker_init = (functools.partial(_rebuild_cmm_features, mol_collator)
                         if getattr(args, 'use_cuikmolmaker_featurization', False) and _nw > 0
                         else None)
        # drop_last aligns the loader with build_lr_scheduler, which computes steps_per_epoch as
        # train_data_size // batch_size. Left False the loader runs one more (short) batch per
        # epoch than the scheduler counts, so NoamLR reaches total_steps early and clamps at
        # final_lr for the tail of training. Training only -- val and test see every row.
        if is_distributed:
            train_sampler = DistributedSampler(train_data, num_replicas=world_size,
                                               rank=rank, shuffle=True)
            # drop_last=False: DistributedSampler pads to an equal sample count per rank, so
            # every rank has the same number of batches and DDP stays in sync without dropping
            # data. drop_last=True would discard up to world_size*(batch_size-1) samples -- a
            # large fraction for small finetune sets on many GPUs -- and diverge from single-GPU.
            # --drop_last is therefore NOT honoured here; say so rather than ignore it silently.
            if getattr(args, 'drop_last', False):
                debug('WARNING: --drop_last is ignored under DDP (DistributedSampler pads to an '
                      'equal per-rank count). The NoamLR steps_per_epoch mismatch it exists to '
                      'fix is therefore still present on this run.')
            train_loader = DataLoader(train_data,
                                      batch_size=args.batch_size,
                                      shuffle=False,
                                      num_workers=_nw,
                                      persistent_workers=_nw > 0,
                                      collate_fn=mol_collator,
                                      sampler=train_sampler,
                                      drop_last=False,
                                      worker_init_fn=_worker_init)
        else:
            train_sampler = None
            train_loader = DataLoader(train_data,
                                      batch_size=args.batch_size,
                                      shuffle=shuffle,
                                      num_workers=_nw,
                                      persistent_workers=_nw > 0,
                                      drop_last=getattr(args, 'drop_last', False),
                                      collate_fn=mol_collator,
                                      worker_init_fn=_worker_init)
        # Run training
        if args.task_wise_checkpoint:
            best_score = {task: float('inf') if args.minimize_score else -float('inf') for task in args.task_names}
            curr_epoch_best_by_loss = {}
        else:
            best_score = float('inf') if args.minimize_score else -float('inf')
        best_epoch = {task: 0 for task in args.task_names}
        n_iter = 0

        # Initialize validation losses
        if args.task_wise_checkpoint:
            min_val_loss = {task: float('inf') for task in args.task_names}
        else:
            min_val_loss = float('inf')

        # On resume, restore the best-so-far tracking state so we don't reset the best-checkpoint
        # thresholds. The keys were checked for right after start_epoch was set.
        if start_epoch > 0:
            best_score = loaded_ckpt_state['best_score']
            min_val_loss = loaded_ckpt_state['min_val_loss']
            best_epoch = loaded_ckpt_state['best_epoch']

        for epoch in range(start_epoch, args.epochs):
            s_time = time.time()
            # Reshuffle the sharded train data differently each epoch (DDP).
            if is_distributed:
                train_sampler.set_epoch(epoch)
            n_iter, train_loss = train(
                epoch=epoch,
                model=model,
                data=train_loader,
                loss_func=loss_func,
                mtl_loss=mtl_loss,
                optimizer=optimizer,
                scheduler=scheduler,
                args=args,
                n_iter=n_iter,
                shared_dict=shared_dict,
                logger=logger,
                label_weights=label_weights,
                half_widths=half_widths,
                censored=censored,
                task_scale=task_scale,
                world_size=world_size
            )

            # A non-finite training loss is never recoverable and never intended. cz_res trained
            # 30 epochs x 5 folds at loss_train: nan before anyone noticed, because nothing in the
            # loop objected. Fail on the FIRST epoch instead of producing a full set of junk
            # predictions that look like a result.
            if epoch == start_epoch and not np.isfinite(train_loss):
                raise RuntimeError(
                    f'training loss is {train_loss} after the first epoch. This is a bug, not a '
                    f'hyperparameter: check the target mask (a missing label is None, and any path '
                    f'that turns it into nan makes every cell look present).')
            t_time = time.time() - s_time
            s_time = time.time()
            # Evaluate on the unwrapped model over the FULL val set. Under DDP, only rank 0
            # scores (evaluate() runs a plain, non-DDP forward on core_model, so it involves no
            # collectives and is safe to run on a single rank) -- this avoids every rank
            # redundantly scoring the whole val set, which is wasteful for large val sets. The
            # scores are then broadcast so every rank makes the same best-model / early-stop
            # decisions; only rank 0 writes checkpoints.
            if is_main:
                val_scores, val_loss, val_extras = evaluate(
                    model=core_model,
                    data=val_data,
                    loss_func=loss_func,
                    num_tasks=args.num_tasks,
                    metric_func=metric_func,
                    extra_metrics=extra_metric_funcs,
                    batch_size=args.batch_size,
                    dataset_type=args.dataset_type,
                    scaler=scaler,
                    shared_dict=shared_dict,
                    logger=logger,
                    args=args
                )
            else:
                val_scores, val_loss, val_extras = None, None, None
            if is_distributed:
                payload = [val_scores, val_loss, val_extras]
                dist.broadcast_object_list(payload, src=0, device=torch.device(f"cuda:{rank}"))
                val_scores, val_loss, val_extras = payload
            avg_val_loss = np.nanmean(val_loss)
            v_time = time.time() - s_time
            # Average validation score
            avg_val_score = selected_mean(val_scores, metric_idx)
            # Logged after lr step
            if isinstance(scheduler, ExponentialLR):
                scheduler.step()
            elif isinstance(scheduler, ReduceLROnPlateau):
                # Per-EPOCH, and it needs the quantity being monitored. mode was set from
                # args.minimize_score when the scheduler was built, so pass the raw score.
                scheduler.step(avg_val_score)

            if args.show_individual_scores:
                # Individual validation scores
                for task_name, val_score in zip(args.task_names, val_scores):
                    debug(f'Validation {task_name} {args.metric} = {val_score:.6f}')
            if is_main:
                print('Epoch: {:04d}'.format(epoch),
                      'loss_train: {:.6f}'.format(train_loss),
                      'loss_val: {:.6f}'.format(avg_val_loss),
                      f'{args.metric}_val: {avg_val_score:.4f}',
                      *(f'{m}_val: {selected_mean(v, metric_idx):.4f}' for m, v in val_extras.items()),
                      'cur_lr: {:.5f}'.format(current_lr(scheduler, optimizer)),
                      't_time: {:.4f}s'.format(t_time),
                      'v_time: {:.4f}s'.format(v_time),
                      flush=True)
            if args.wandb_project and is_main:
                log_dict = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "train/time": t_time,
                    "val/time": v_time,
                    "val/loss": avg_val_loss,
                    f"val/{args.metric}": avg_val_score,
                    **{f"val/{m}": selected_mean(v, metric_idx) for m, v in val_extras.items()},
                    "cur_lr": current_lr(scheduler, optimizer),
                }
                if args.show_individual_scores:
                    for task_name, val_score in zip(args.task_names, val_scores):
                        log_dict[f"val/{task_name}_{args.metric}"] = val_score
                    for m, vs in val_extras.items():
                        for task_name, v in zip(args.task_names, vs):
                            log_dict[f"val/{task_name}_{m}"] = v
                wandb.log(log_dict)

            if args.tensorboard and is_main:
                writer.add_scalar('loss/train', train_loss, epoch)
                writer.add_scalar('loss/val', avg_val_loss, epoch)
                writer.add_scalar(f'{args.metric}_val', avg_val_score, epoch)

            # Always update min_val_loss as it is needed for HPO
            if args.task_wise_checkpoint:

                for itask, task_name in enumerate(args.task_names):
                    if val_loss[itask] < min_val_loss[task_name]:
                        curr_epoch_best_by_loss[task_name] = True
                        min_val_loss[task_name], best_epoch[task_name] = val_loss[itask], epoch
                    else:
                        curr_epoch_best_by_loss[task_name] = False
            else:
                if avg_val_loss < min_val_loss:
                    curr_epoch_best_by_loss = True
                    min_val_loss, best_epoch = avg_val_loss, epoch
                else:
                    curr_epoch_best_by_loss = False

            # Save model checkpoint if improved validation score
            if args.task_wise_checkpoint:
                if args.select_by_loss:
                    for task_name in args.task_names:
                        if curr_epoch_best_by_loss[task_name] and is_main:
                            print(f"Saving model {task_name} at epoch {epoch} with validation loss {min_val_loss[task_name]:.4f}")
                            save_checkpoint(os.path.join(save_dir, f'model_{task_name}.pt'), core_model, scaler, features_scaler, args)
                else:
                    for itask, task_name in enumerate(args.task_names):
                        task_val_score = val_scores[itask] if itask < len(val_scores) else avg_val_score
                        if args.minimize_score and task_val_score < best_score[task_name] or \
                                not args.minimize_score and task_val_score > best_score[task_name]:
                            best_score[task_name], best_epoch[task_name] = task_val_score, epoch
                            if is_main:
                              print(f"Saving model {task_name} at epoch {epoch} with validation score {best_score[task_name]:.4f}")
                              save_checkpoint(os.path.join(save_dir, f'model_{task_name}.pt'), core_model, scaler, features_scaler, args)
            else:
                if args.select_by_loss:
                    if curr_epoch_best_by_loss and is_main:
                        print(f"Saving model at epoch {epoch} with validation loss {min_val_loss:.4f}")
                        save_checkpoint(os.path.join(save_dir, _best_name), core_model, scaler, features_scaler, args)
                else:
                    if args.minimize_score and avg_val_score < best_score or \
                            not args.minimize_score and avg_val_score > best_score:
                        best_score, best_epoch = avg_val_score, epoch
                        if is_main:
                            print(f"Saving model at epoch {epoch} with validation score {best_score:.4f}")
                            save_checkpoint(os.path.join(save_dir, _best_name), core_model, scaler, features_scaler, args)

            # Save restart checkpoint after the best-state is updated so the persisted snapshot is
            # consistent (captures this epoch's best_score/min_val_loss/best_epoch for resume).
            # Weights-only snapshots along the trajectory. save_checkpoint stores no
            # optimizer state, so each one is directly loadable as a starting point without
            # --ignore_checkpoint_optimizer. A snapshot is NOT the same as re-running for fewer
            # epochs: NoamLR pins its decay to --epochs, so a short run is a different schedule.
            _snap = getattr(args, 'snapshot_every', 0)
            if _snap and (epoch + 1) % _snap == 0 and is_main:
                save_checkpoint(os.path.join(save_dir, f'epoch_{epoch + 1}.pt'),
                                core_model, scaler, features_scaler, args)

            if is_main:
                save_model_for_restart(
                    os.path.join(save_dir, 'last_checkpoint.pt'), core_model, optimizer, scheduler,
                    scaler, features_scaler, args,
                    epoch + 1,  # +1 so a loaded checkpoint starts from the next epoch
                    best_score=best_score, min_val_loss=min_val_loss, best_epoch=best_epoch,
                )
            # TODO: Reimplement this
            # if epoch - best_epoch > args.early_stop_epoch:
            #     break

        # Test-set evaluation + result writing happen on rank 0 only. All ranks
        # synchronize first; non-zero ranks then skip to the next ensemble member
        # (or fall out of the loop). Model weights are identical across ranks, so
        # rank 0's test scores are representative.
        if is_distributed:
            dist.barrier()
        if not is_main:
            continue

        ensemble_scores = 0.0

        # Evaluate on test set using model with best validation score
        if args.select_by_loss:
            if args.task_wise_checkpoint:
                for task_name in args.task_names:
                    info(f'Model {model_idx} best val loss = {min_val_loss[task_name]:.6f} on epoch {best_epoch[task_name]}')
            else:
                info(f'Model {model_idx} best val loss = {min_val_loss:.6f} on epoch {best_epoch}')
        else:
            if args.task_wise_checkpoint:
                for task_name in args.task_names:
                    info(f'Model {model_idx} best validation {args.metric} = {best_score[task_name]:.6f} on epoch {best_epoch[task_name]}')
            else:
                info(f'Model {model_idx} best validation {args.metric} = {best_score:.6f} on epoch {best_epoch}')

        if args.task_wise_checkpoint:
            test_preds = np.zeros((len(test_data), args.num_tasks))
            test_scores = []
            _loss_func = None if is_blinded_test else loss_func
            for itask, task_name in enumerate(args.task_names):
                print(f"{itask=}, {task_name=}")
                task_model, _ = load_checkpoint(os.path.join(save_dir, f'model_{task_name}.pt'), cuda=args.cuda, logger=logger)
                test_preds_task, _ = predict(
                    model=task_model,
                    data=test_data,
                    loss_func=_loss_func,
                    batch_size=args.batch_size,
                    logger=logger,
                    shared_dict=shared_dict,
                    scaler=scaler,
                    args=args
                )
                if not is_blinded_test:
                    test_scores_task = evaluate_predictions(
                        preds=test_preds_task,
                        targets=test_targets,
                        num_tasks=args.num_tasks,
                        metric_func=metric_func,
                        dataset_type=args.dataset_type,
                        logger=logger
                    )
                    test_scores.append(test_scores_task[itask])
                test_preds[:, itask] = np.array(test_preds_task)[:, itask]
            if is_blinded_test:
                test_scores = [float('nan')] * args.num_tasks
        else:
            model, _ = load_checkpoint(
                os.path.join(save_dir, getattr(args, 'best_model_filename', 'model.pt')),
                cuda=args.cuda, logger=logger)
            test_preds, _ = predict(
                model=model,
                data=test_data,
                loss_func=None if is_blinded_test else loss_func,
                batch_size=args.batch_size,
                logger=logger,
                shared_dict=shared_dict,
                scaler=scaler,
                args=args
            )
            if not is_blinded_test:
                test_scores = evaluate_predictions(
                    preds=test_preds,
                    targets=test_targets,
                    num_tasks=args.num_tasks,
                    metric_func=metric_func,
                    dataset_type=args.dataset_type,
                    logger=logger
                )

        if len(test_preds) != 0:
            sum_test_preds += np.array(test_preds, dtype=float)

        if not is_blinded_test and not args.task_wise_checkpoint:
            test_scores = evaluate_predictions(
                preds=test_preds,
                targets=test_targets,
                num_tasks=args.num_tasks,
                metric_func=metric_func,
                dataset_type=args.dataset_type,
                logger=logger
            )

        if not is_blinded_test:
            # Average test score
            avg_test_score = selected_mean(test_scores, metric_idx)
            info(f'Model {model_idx} test {args.metric} = {avg_test_score:.6f}')

            if args.show_individual_scores:
                # Individual test scores
                for task_name, test_score in zip(args.task_names, test_scores):
                    info(f'Model {model_idx} test {task_name} {args.metric} = {test_score:.6f}')
        else:
            info(f'Model {model_idx} test: Blinded data - skipping metric evaluation')

        # Evaluate ensemble on test set
        avg_test_preds = (sum_test_preds / args.ensemble_size).tolist()

        test_output_index = test_smiles

        if not is_blinded_test:
            ensemble_scores = evaluate_predictions(
                preds=avg_test_preds,
                targets=test_targets,
                num_tasks=args.num_tasks,
                metric_func=metric_func,
                dataset_type=args.dataset_type,
                logger=logger
            )

            # Output with both predictions and targets
            ind = [['preds'] * args.num_tasks + ['targets'] * args.num_tasks, args.task_names * 2]
            ind = pd.MultiIndex.from_tuples(list(zip(*ind)))
            data = np.concatenate([np.array(avg_test_preds), np.array(test_targets)], 1)
            test_result = pd.DataFrame(data, index=test_output_index, columns=ind)
            test_result.to_csv(os.path.join(args.save_dir, 'test_result.csv'))

            # Average ensemble score
            # selected_mean, not nanmean: the per-fold score above uses --metric_tasks, so
            # averaging all tasks here logged a DIFFERENT quantity under the same metric name,
            # and it is this one an HPO sweep or a cross-fold table compares on.
            avg_ensemble_test_score = selected_mean(ensemble_scores, metric_idx)
            info(f'Ensemble test {args.metric} = {avg_ensemble_test_score:.6f}')

            # Individual ensemble scores
            if args.show_individual_scores:
                for task_name, ensemble_score in zip(args.task_names, ensemble_scores):
                    info(f'Ensemble test {task_name} {args.metric} = {ensemble_score:.6f}')
            if args.wandb_project:
                for task_name, ensemble_score in zip(args.task_names, ensemble_scores):
                    wandb.summary[f"test/{task_name}_{args.metric}"] = ensemble_score
        else:
            # Blinded test data - output predictions only
            ensemble_scores = [float('nan')] * args.num_tasks
            test_result = pd.DataFrame(avg_test_preds, index=test_output_index, columns=args.task_names)
            test_result.to_csv(os.path.join(args.save_dir, 'test_result.csv'))
            info(f'Ensemble test: Blinded data - predictions saved to test_result.csv')
        
        # Close TensorBoard writer
        if args.tensorboard:
            writer.close()

    if return_val:
        return ensemble_scores, min_val_loss
    else:
        return ensemble_scores


def load_data(args, debug, logger):
    """
    load the training data.
    :param args:
    :param debug:
    :param logger:
    :return:
    """
    # Get data
    debug('Loading data')
    args.task_names = get_task_names(args.data_path, args.use_compound_names)
    data = get_data(path=args.data_path, args=args, logger=logger)
    # Snapshot of the --data_path row order, taken HERE because split_data's random branch calls
    # data.shuffle() in place and destroys it. The bounds/censoring .npz is row-aligned to this
    # order, so it is the only order the mask can be read against.
    data_smiles = data.smiles()

    # Set features dimension

    if data.data[0].features is not None:
        args.features_dim = len(data.data[0].features)
    else:
        args.features_dim = 0

    shared_dict = {}
    args.num_tasks = data.num_tasks()
    args.features_size = data.features_size()
    debug(f'Number of tasks = {args.num_tasks}')
    # Split data
    debug(f'Splitting data with seed {args.seed}')
    if args.separate_test_path:
        test_data = get_data(path=args.separate_test_path, args=args,
                             features_path=args.separate_test_features_path, logger=logger)
    if args.separate_val_path:
        val_data = get_data(path=args.separate_val_path, args=args,
                            features_path=args.separate_val_features_path,
                            bounds_path=getattr(args, 'separate_val_bounds_path', None),
                            logger=logger)
    if args.separate_val_path and args.separate_test_path:
        train_data = data
    elif args.separate_val_path:
        train_data, _, test_data = split_data(data=data, split_type=args.split_type,
                                              sizes=(0.8, 0.2, 0.0), seed=args.seed, args=args, logger=logger)
    elif args.separate_test_path:
        train_data, val_data, _ = split_data(data=data, split_type=args.split_type,
                                             sizes=(0.8, 0.2, 0.0), seed=args.seed, args=args, logger=logger)
    else:
        train_data, val_data, test_data = split_data(data=data, split_type=args.split_type,
                                                     sizes=args.split_sizes, seed=args.seed, args=args, logger=logger)
    if args.dataset_type == 'classification':
        class_sizes = get_class_sizes(data)
        debug('Class sizes')
        for i, task_class_sizes in enumerate(class_sizes):
            debug(f'{args.task_names[i]} '
                  f'{", ".join(f"{cls}: {size * 100:.2f}%" for cls, size in enumerate(task_class_sizes))}')

    #if args.save_smiles_splits:
    #    save_splits(args, test_data, train_data, val_data)

    if args.features_scaling:
        features_scaler = train_data.normalize_features(replace_nan_token=0)
        val_data.normalize_features(features_scaler)
        test_data.normalize_features(features_scaler)
    else:
        features_scaler = None
    args.train_data_size = len(train_data)
    debug(f'Total size = {len(data):,} | '
          f'train size = {len(train_data):,} | val size = {len(val_data):,} | test size = {len(test_data):,}')

    # Initialize scaler and scale training targets by subtracting mean and dividing standard deviation (regression only)
    if args.dataset_type == 'regression':
        debug('Fitting scaler')
        _, train_targets = train_data.smiles(), train_data.targets()
        scaler = StandardScaler().fit(train_targets)
        scaled_targets = scaler.transform(train_targets).tolist()
        train_data.set_targets(scaled_targets)

        val_targets = val_data.targets()
        scaled_val_targets = scaler.transform(val_targets).tolist()
        val_data.set_targets(scaled_val_targets)
    else:
        scaler = None
    return features_scaler, scaler, shared_dict, test_data, train_data, val_data, data_smiles


def save_splits(args, test_data, train_data, val_data):
    """
    Save the splits.
    :param args:
    :param test_data:
    :param train_data:
    :param val_data:
    :return:
    """
    with open(args.data_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)

        lines_by_smiles = {}
        indices_by_smiles = {}
        for i, line in enumerate(reader):
            smiles = line[0]
            lines_by_smiles[smiles] = line
            indices_by_smiles[smiles] = i

    all_split_indices = []
    for dataset, name in [(train_data, 'train'), (val_data, 'val'), (test_data, 'test')]:
        with open(os.path.join(args.save_dir, name + '_smiles.csv'), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['smiles'])
            for smiles in dataset.smiles():
                writer.writerow([smiles])
        with open(os.path.join(args.save_dir, name + '_full.csv'), 'w') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for smiles in dataset.smiles():
                writer.writerow(lines_by_smiles[smiles])
        split_indices = []
        for smiles in dataset.smiles():
            split_indices.append(indices_by_smiles[smiles])
            split_indices = sorted(split_indices)
        all_split_indices.append(split_indices)
    with open(os.path.join(args.save_dir, 'split_indices.json'), 'w') as f:
        json.dump(all_split_indices, f)
    return writer
