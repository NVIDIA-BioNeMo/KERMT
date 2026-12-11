# Finetuning Speedup Optimizations

Source: an automated optimization ("autoresearch") session, squashed into this
branch as a single commit (`kermt/data/molgraph.py`, `kermt/util/utils.py`,
`task/train.py`). Every change below was gated by 4 fixed correctness checks (batch
data integrity, model computation, training dynamics, job integrity) + the repo's
existing unit tests, re-run after every single commit -- a change only "kept" if all
checks passed AND it was faster than the last kept commit. Full run-by-run log:
`finetune_log.md` / `finetune_results.tsv` on that branch.

## Headline result

**2.72x faster epoch-1 total** (train + val time, `12.08s -> 4.44s`) on the
autoresearch session's own small single-GPU job (demo dataset, `batch_size=32`). This
number includes the val-side rdkit2d caching later removed for a correctness bug (see
"Known follow-up" below); with it removed, val time reverts to ~0.9s/epoch from ~0.2s,
so this headline no longer reproduces exactly, though train time (the bulk of the win)
is unaffected. Separately re-verified on the H100 cluster across `batch_size`, `num_workers`, and
`num_GPUs` sweeps (same demo dataset, ~1000 train samples, 10 epochs,
`--use_cuikmolmaker_featurization`), holding at **2.0x-2.4x on a single GPU** and
climbing to **3.6x at 8xH100** as DDP overhead becomes relatively cheaper for the
already-faster optimized code.

**Batch size** -- x-axis log base-2 (batch sizes are powers of 2: 8-256); both sides
plateau from `bs=64` on, so speedup holds steady at ~2.2-2.4x in the plateau region
rather than continuing to grow with batch size.
![](plots/batch_size_sweep.png)

**`num_workers`** -- linear axis (small range, 0-8 workers). Baseline is
workers-sensitive (big drop `0->1`, then flat ~6-6.2s); optimized is already fast at
`workers=0` (6.93s, rdkit-descriptor caching already removed the CPU bottleneck extra
workers used to help with) and only dips slightly further (~5.7-5.8s) at `workers>=1`.
![](plots/num_workers_sweep.png)

**8xH100 multi-GPU** -- x-axis log base-2 (GPU counts are powers of 2: 1/2/4/8),
`batch_size=32`, `num_workers=0`. Speedup grows with GPU count (2.04x -> 2.58x ->
3.28x -> 3.61x): the optimized code parallelizes more cleanly across GPUs than
baseline, whose per-step CPU work dominates enough to blunt DDP's benefit at low GPU
counts.
![](plots/num_gpus_sweep.png)

Real measured epoch times (H100, demo dataset, `num_workers=0`):

| Config | Baseline / epoch | Optimized / epoch | Speedup |
|---|---|---|---|
| bs=8, 1 GPU | 27.58s | 20.30s | 1.36x |
| bs=16, 1 GPU | 18.75s | 10.89s | 1.72x |
| bs=32, 1 GPU | 14.16s | 6.93s | 2.04x |
| bs=64, 1 GPU | 12.71s | 5.92s | 2.15x |
| bs=128, 1 GPU | 12.77s | 5.33s | 2.40x |
| bs=256, 1 GPU | 12.06s | 5.13s | 2.35x |
| bs=32, 2 GPU | 13.89s | 5.38s | 2.58x |
| bs=32, 4 GPU | 12.24s | 3.73s | 3.28x |
| bs=32, 8 GPU | 6.65s | 1.84s | **3.61x** |

No larger finetune dataset exists for this repo (unlike pretraining's real production
corpus), so all cluster numbers above are on the same small demo set
(`tests/data/finetune/*.csv`, ~1000 train samples) used by the autoresearch session --
a scale-dependent caveat worth keeping in mind: these ratios may not hold on a much
larger finetuning dataset where per-step CPU featurization cost (even cached) scales
differently against GPU compute.

Validated config: `--batch_size 32 --num_workers 0 --use_cuikmolmaker_featurization`,
scaling cleanly to 8xH100 (`WORLD_SIZE=8`).

## What worked

| Optimization | Why it helped |
|---|---|
| Cache the on-the-fly rdkit2d descriptor computation by SMILES (train side only -- see Known issues below) | cProfile found this was 92% of a pre-fix epoch's non-GPU time on the train side. The single biggest lever in the whole session. |
| TF32 matmul (`torch.backends.cuda.matmul.allow_tf32 = True`) | Off by default in this torch build; GEMM is a real share of GPU time. |
| Fused Adam (`torch.optim.Adam(..., fused=True)`) | Non-fused Adam launches several small kernels per parameter tensor (compute `exp_avg`/`exp_avg_sq`, bias correction, the update) -- hundreds of launches per step for this model. Fused Adam does the whole update in one CUDA kernel instead, cutting launch overhead. |
| `num_workers` 0->1->2, then back to 0 (two opposite tuning passes) | Raised first to overlap heavy per-batch rdkit featurization with GPU compute; brought back to 0 once the rdkit cache (above) made that CPU work small enough that worker IPC overhead stopped paying for itself. A kept optimization's premise was invalidated by a later optimization -- confirmed by re-testing, not assumed to still hold. |
| Defer `loss.item()` GPU sync to once per epoch (accumulate as a `torch.float64` GPU scalar) | `cum_loss_sum += loss.item()` ran every batch and forced a full CUDA stream sync; with `num_workers=0` the next batch's collation couldn't even start until that sync returned. 31 fewer sync points per epoch, byte-identical final value. |
| Skip the `world_size==1` no-op multiply | Small, byte-identical simplification -- provably not a regression. |
| Remove dead-code `loss_sum`/`iter_count` accumulator and a redundant per-epoch `MolCollator` rebuild | `train()` built a whole new, unused `MolCollator` every epoch when `data` was already a bound `DataLoader`. |
| `worker_init_fn` rebuilds `cuik_molmaker` feature tensors per DataLoader worker | Required for `--use_cuikmolmaker_featurization` + `num_workers>0` to work at all -- found and fixed during this PR's correctness verification, not part of the original autoresearch session. See Correctness verification below. |
| `is_main`-guard every `save_checkpoint()` call site | Every DDP rank was calling `save_checkpoint()` concurrently, racing on the same `tmp_path -> path` `os.replace`. Found and fixed during this PR's multi-GPU cluster verification -- also a pre-existing bug on baseline `develop`, unrelated to any optimization here. See Correctness verification below. |

## Known follow-up: val-side rdkit2d caching removed

The original session also cached the val set's on-the-fly rdkit2d descriptor computation
(82% of a single `evaluate()` call's non-GPU time), by eagerly precomputing it once before
training rather than every epoch. That code was removed after review
found it only populated `val_data`'s features and not `train_data`'s, so with the default
`--features_scaling` on, `train_data.normalize_features()` fits a scaler on 0 feature columns
while `val_data` has 200, crashing with a shape mismatch. The judge's fixed command always
passes `--no_features_scaling`, so this was never exercised during autoresearch verification.

Measured cost of the removal (2-epoch run, demo dataset, `--no_features_scaling`,
`--features_generator rdkit_2d_normalized_cuik_molmaker`): val time per epoch goes from
~0.2s back to ~0.9s (develop's uncached behavior). Train time is unaffected -- the train-side
`feature_cache` is a separate mechanism and still applies. Net effect on total epoch time is
small (~8-10% on this demo set's 101-row val split), since val is a small fraction of total
epoch time to begin with.

Worth revisiting in the next autoresearch round with a correct val-side caching mechanism
(e.g. populate both `train_data` and `val_data` consistently, or gate on
`not args.features_scaling`).

## What didn't work, and why

| Attempt | Result |
|---|---|
| `num_workers` pushed to 3, and retested at 1 twice more after other changes shifted the premise | Worse both times (4.54-4.58s vs the kept 4.44s on the retest) -- a later optimization (rdkit caching) changed the tradeoff, confirming it's worth re-checking stale tuning decisions rather than assuming they still hold. |
| `mol2graph`'s `MolGraph` object caching via `--cache=True` (tried 3x under different conditions: worker-diluted, clean single-process, after confirming the caching mechanism itself works) | Never showed a real-pipeline win -- the session's most persistent negative result. |
| `pin_memory` + `non_blocking` transfers (tried twice) | No measurable win at this job's scale. |
| Building `class_weights` directly on-device, or skipping its no-op multiply | No measurable win. |
| Hoisting a Python-only loop invariant out of the training loop | No measurable win. |
| `amp=True` (bfloat16 autocast) | Empirically 2.7x *slower* -- confirmed on the sibling pretraining branch, the flag's own docstring already warns of exactly this. |

### Kernel fusion -- same root cause as the sibling pretraining branch, not re-litigated here

The message-passing backward pass's `index_select` gradient scatter-add dominates GPU
time (44.8%, unchanged across the whole session) and was independently investigated
and ruled out via `embedding_bag` fusion, a hand-written Triton kernel, and
`F.scaled_dot_product_attention` -- all losing for the same dispatch/launch-overhead
reason documented in `../../profiling/PRETRAIN_OPTIMIZATIONS.md`'s kernel-fusion
section (this model's real per-call scale is too small for a more "fused" primitive's
own overhead to pay for itself). A fourth idea specific to this branch (fusing the
`Head.mpn_q`/`mpn_k`/`mpn_v` linear projections) was analyzed but never attempted:
`--dyn_depth_share='per_mpn'` (this job's default) means each of the three lanes
independently samples a random depth per batch, so a correct fusion would need real
masking logic to batch three differently-iterating lanes -- and even a clean
implementation would only touch the input/output projections, missing the actual
`index_select` bottleneck inside the depth loop entirely.

**Test MAE drift, for the record:** `0.246666` (baseline) -> `0.244081` (final), a
1.05% shift from the `0.247949` documented reference, driven mostly by TF32 and fused
Adam -- comfortably inside the check's tolerance floor throughout.

## Correctness verification

The fixed judge (`finetune_prepare.py` / `finetune_test.py` /
`finetune_train.py`) runs a small, fixed job (`train.csv`/`val.csv`/`test.csv`,
`batch_size=32`, `epochs=2`, world_size=1, finetuning from the pretrain judge's own
reference checkpoint) and checks:

| Check | What it covers | Defined in |
|---|---|---|
| `check_batch_data_integrity` | Real dataloader pipeline builds fixed target/mask tensors that exactly match a frozen reference -- catches a data/collation regression. | `check_batch_data_integrity()`, `finetune_prepare.py` |
| `check_model_computation` | Loads the frozen reference checkpoint, runs one deterministic forward+backward pass on fixed batches, checks loss and every parameter's gradient norm match a frozen reference within a precision-calibrated tolerance -- catches a model-computation regression. | `check_model_computation()`, `finetune_prepare.py` |
| `check_training_dynamics` | Runs the real 2-epoch finetuning job and checks the actual test MAE lands within tolerance of two real baseline runs (cross-checked against the repo's own documented reference) -- catches a training-dynamics regression. | `check_training_dynamics()`, `finetune_prepare.py`, read from `run.log` |
| `check_job_integrity` | Dataset size and every true (post-checkpoint-backfill) hyperparameter saved in the run's own checkpoint match the fixed expected values exactly -- catches silently shrinking the job or overriding an argument. | `check_job_integrity()`, `finetune_prepare.py`, read from the run's checkpoint + `run.log` |
| `check_existing_repo_tests` | Re-runs `tests/unit/test_arch_flag_backfill.py` (checkpoint/flag compatibility). | `check_existing_repo_tests()`, `finetune_prepare.py` |

All 5 checks plus the full `tests/unit/` suite (233 passed) pass on this branch.

Two real correctness bugs were found and fixed while re-verifying this branch on the
H100 cluster (neither present in the original autoresearch session's small-scale
single-GPU runs, since both only manifest at larger scale):

- **`cuik_molmaker` + DataLoader workers crash.** `cuik_molmaker`'s feature-config
  tensors (built once per collator in the main process) don't survive being pickled
  into a freshly-spawned DataLoader worker -- the C++ extension's state doesn't
  round-trip through pickle, silently coming back with 0 feature columns instead of
  erroring, then crashing deep inside `mol2graph()` with an out-of-bounds index.
  Fixed with a `worker_init_fn` that rebuilds the feature tensors inside each worker
  process. The sibling pretraining branch hit and fixed the identical bug; this PR
  ports the same fix to the finetuning side, which never had it.
- **DDP checkpoint-save race.** `is_main` guarded the `print()` before
  `save_checkpoint()` at two of four call sites, but not the save itself -- every DDP
  rank called `save_checkpoint()` concurrently, racing on the same
  `tmp_path -> path` rename. Deterministic, not timing-dependent (epoch 0's
  validation score is trivially "best so far," so every multi-GPU run hits it on the
  first checkpoint save). Confirmed this is **pre-existing on baseline `develop` too**
  -- unrelated to any optimization in this PR, just never exercised by develop's own
  single-GPU-only usage until this PR's multi-GPU cluster verification ran it.

## Not included in this PR

- The zero-sample-last-shard bug in `kermt/data/kermtdataset.py`'s `get_data()`
  (documented in `../../profiling/PRETRAIN_OPTIMIZATIONS.md`) is shared code and
  applies here too -- same scope decision, deferred to a separate follow-up PR.
- `finetune_test.py` (protected, predates `develop`'s `--best_model_filename` flag)
  hardcodes looking for `best_model.pt`, while `develop` now defaults to `model.pt` --
  a judge-vs-`develop` drift issue, not a code bug in this branch (worked around
  during verification with `cp model.pt best_model.pt`, not a code change).
