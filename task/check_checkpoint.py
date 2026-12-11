#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Inspect a pretrain or finetune checkpoint and print training status.

Usage:
    python task/check_checkpoint.py path/to/last_checkpoint.pt
    python task/check_checkpoint.py path/to/last_checkpoint.pt --show_args
    python task/check_checkpoint.py path/to/last_checkpoint.pt --show_optimizer
"""
import argparse
import os
import sys
from datetime import datetime

import torch


def format_size(nbytes):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def inspect_checkpoint(path, show_args=False, show_optimizer=False, show_model_keys=False):
    if not os.path.exists(path):
        print(f"ERROR: File not found: {path}")
        sys.exit(1)

    file_size = os.path.getsize(path)
    file_mtime = datetime.fromtimestamp(os.path.getmtime(path))

    print("=" * 80)
    print("CHECKPOINT INSPECTION")
    print("=" * 80)
    print(f"  Path:          {os.path.abspath(path)}")
    print(f"  File size:     {format_size(file_size)}")
    print(f"  Last modified: {file_mtime.strftime('%Y-%m-%d %H:%M:%S')}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    print(f"\n  Top-level keys: {sorted(ckpt.keys())}")

    # --- Training progress ---
    print("\n" + "-" * 80)
    print("TRAINING PROGRESS")
    print("-" * 80)

    epoch = ckpt.get("epoch", "NOT FOUND")
    print(f"  epoch:          {epoch}")

    # Pretrain checkpoint keys
    scheduler_step = ckpt.get("scheduler_step", None)
    batch_idx = ckpt.get("batch_idx", None)
    if scheduler_step is not None:
        print(f"  scheduler_step: {scheduler_step}")
    if batch_idx is not None:
        print(f"  batch_idx:      {batch_idx}")

    # Finetune checkpoint keys
    if "scheduler" in ckpt:
        sched_state = ckpt["scheduler"]
        if isinstance(sched_state, dict):
            print(f"  scheduler keys: {sorted(sched_state.keys())}")
            if "current_step" in sched_state:
                print(f"  scheduler current_step: {sched_state['current_step']}")
        else:
            print(f"  scheduler:      (type={type(sched_state).__name__})")

    has_optimizer = "optimizer" in ckpt
    print(f"  optimizer:      {'present' if has_optimizer else 'NOT FOUND'}")

    has_state_dict = "state_dict" in ckpt
    print(f"  state_dict:     {'present' if has_state_dict else 'NOT FOUND'}")
    if has_state_dict:
        sd = ckpt["state_dict"]
        n_params = len(sd)
        total_elements = sum(v.numel() for v in sd.values())
        total_bytes = sum(v.numel() * v.element_size() for v in sd.values())
        print(f"    param tensors:   {n_params}")
        print(f"    total elements:  {total_elements:,}")
        print(f"    total size:      {format_size(total_bytes)}")

    # --- Scalers ---
    data_scaler = ckpt.get("data_scaler", None)
    features_scaler = ckpt.get("features_scaler", None)
    print(f"  data_scaler:    {'present' if data_scaler else 'None'}")
    print(f"  features_scaler:{'present' if features_scaler else 'None'}")

    # --- Args (training config) ---
    args = ckpt.get("args", None)
    if args is not None:
        print("\n" + "-" * 80)
        print("TRAINING ARGS (key fields)")
        print("-" * 80)

        key_fields = [
            "pretrain_mode", "epochs", "batch_size", "init_lr", "max_lr",
            "final_lr", "warmup_epochs", "hidden_size", "depth", "num_heads",
            "num_mt_block", "ffn_hidden_size", "ffn_num_layers", "dropout",
            "activation", "weight_decay", "fine_tune_coff",
            "latent_dim", "contrastive_temperature",
            "decoder_hidden_size", "decoder_num_layers", "decoder_num_heads",
            "decoder_max_seq_len", "decoder_dropout",
            "vocab_loss_weight", "decoder_gate_self_attn",
            "self_attention", "attn_hidden", "attn_out",
            "ffn_num_task_specific_layers", "ffn_task_specific_hidden_size", "task_groups",
            "use_mtl_loss", "task_wise_checkpoint",
            "dataset_type", "metric", "num_tasks", "task_names",
            "seed", "save_dir",
            "train_data_path", "val_data_path", "data_path",
        ]

        if hasattr(args, '__dict__'):
            args_dict = vars(args)
        elif isinstance(args, dict):
            args_dict = args
        else:
            args_dict = {}
            print(f"  (args type: {type(args).__name__}, cannot inspect)")

        for field in key_fields:
            if field in args_dict:
                val = args_dict[field]
                if isinstance(val, list) and len(val) > 10:
                    print(f"  {field:<35} = [{val[0]}, ..., {val[-1]}] (len={len(val)})")
                else:
                    print(f"  {field:<35} = {val}")

        if show_args:
            print("\n  --- Full args ---")
            for k, v in sorted(args_dict.items()):
                if isinstance(v, list) and len(v) > 10:
                    print(f"  {k:<40} = [{v[0]}, ..., {v[-1]}] (len={len(v)})")
                else:
                    print(f"  {k:<40} = {v}")

        # Compute progress estimate
        total_epochs = args_dict.get("epochs", None)
        if total_epochs is not None and isinstance(epoch, (int, float)):
            pct = epoch / total_epochs * 100 if total_epochs > 0 else 0
            print(f"\n  Progress: epoch {epoch} / {total_epochs} ({pct:.1f}%)")

    # --- Optimizer details ---
    if show_optimizer and has_optimizer:
        print("\n" + "-" * 80)
        print("OPTIMIZER STATE")
        print("-" * 80)
        opt = ckpt["optimizer"]
        if isinstance(opt, dict):
            print(f"  param_groups: {len(opt.get('param_groups', []))}")
            for i, pg in enumerate(opt.get("param_groups", [])):
                pg_info = {k: v for k, v in pg.items() if k != "params"}
                print(f"    group[{i}]: {pg_info}")
                print(f"      num params: {len(pg.get('params', []))}")

    # --- Model keys ---
    if show_model_keys and has_state_dict:
        print("\n" + "-" * 80)
        print("MODEL STATE_DICT KEYS")
        print("-" * 80)
        for k, v in sorted(ckpt["state_dict"].items()):
            print(f"  {k:<60} {str(list(v.shape)):>25} {v.dtype}")

    # --- Quick diagnosis ---
    print("\n" + "=" * 80)
    print("DIAGNOSIS")
    print("=" * 80)

    if isinstance(epoch, (int, float)):
        total_epochs = args_dict.get("epochs", None) if args is not None else None
        if total_epochs is not None:
            if epoch >= total_epochs:
                print("  [OK] Training appears COMPLETE (epoch >= total epochs)")
            else:
                print(f"  [INFO] Training IN PROGRESS: epoch {epoch} / {total_epochs}")
        else:
            print(f"  [INFO] Current epoch: {epoch} (total epochs unknown)")
    else:
        print("  [WARN] epoch not found in checkpoint")

    if scheduler_step is not None:
        print(f"  [INFO] Scheduler has taken {scheduler_step} steps")
    if batch_idx is not None:
        if batch_idx == 0:
            print(f"  [INFO] batch_idx=0 → saved at epoch boundary (not mid-epoch)")
        else:
            print(f"  [INFO] batch_idx={batch_idx} → saved mid-epoch")

    if not has_optimizer:
        print("  [WARN] No optimizer state → this is a best-model checkpoint (not resumable)")
    else:
        print("  [OK] Optimizer state present → checkpoint is resumable")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a pretrain or finetune checkpoint .pt file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("checkpoint", help="Path to .pt checkpoint file")
    parser.add_argument("--show_args", action="store_true",
                        help="Print all training args (not just key fields)")
    parser.add_argument("--show_optimizer", action="store_true",
                        help="Print optimizer param group details")
    parser.add_argument("--show_model_keys", action="store_true",
                        help="Print all model state_dict keys and shapes")

    args = parser.parse_args()
    inspect_checkpoint(args.checkpoint, args.show_args, args.show_optimizer, args.show_model_keys)


if __name__ == "__main__":
    main()
