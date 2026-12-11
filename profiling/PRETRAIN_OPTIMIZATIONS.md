# Pretraining Speedup Optimizations

Source: an automated optimization ("autoresearch") session, squashed into
this branch as a single commit (`kermt/model`, `kermt/data`, `kermt/util/parsing.py`,
`pretrain_ddp.py`, `task/kermttrainer.py`). Every change below was gated by 4 fixed
correctness checks (batch data integrity, model computation, training dynamics, job
integrity) + the repo's existing unit tests, re-run after every single commit — a
change only "kept" if all checks passed AND it was faster than the last kept commit.
Full run-by-run log: `pretrain_log.md` / `pretrain_results.tsv` on that branch.

## Headline result

**5.3x-6.9x faster epoch time**, measured on real production corpus data (not just
the small smoke-test set), holding across dataset sizes from 1 to 11 shards (5%-55%
of the full 10.06M-sample corpus) and scaling cleanly to 8xH100.

**Dataset-size scaling** -- both axes log-log: epoch time follows a power law
(`t ∝ n^b`) across the 500K-10M sample range, which is a straight line on
log-log axes (left: measured + fitted curve; right: speedup, extrapolated to
the full 10.06M-sample corpus).
![](plots/scaling_law.png)

Real-corpus epoch times (8xH100, batch_size=256), measured directly except the
last row (power-law extrapolation to the full corpus, not measured):

| Dataset | Samples | Baseline / epoch | Optimized / epoch | Baseline / 100 epochs | Optimized / 100 epochs | Speedup |
|---|---|---|---|---|---|---|
| 1 shard | 500K (5.0%) | 323.6s | 50.4s | 9.0hr | 1.4hr | 6.43x |
| 2 shards | 1.0M (9.9%) | 636.3s | 102.8s | 17.7hr | 2.9hr | 6.19x |
| 4 shards | 2.0M (19.9%) | 1248.0s | 211.3s | 34.7hr | 5.9hr | 5.91x |
| 6 shards | 3.0M (29.8%) | 1858.8s | 331.2s | 51.6hr | 9.2hr | 5.61x |
| 11 shards | 5.5M (54.7%) | 3445.0s | 593.2s | 95.7hr | 16.5hr | 5.81x |
| **Full corpus** (*extrapolated*) | 10.06M (100%) | ~1.68hr | ~0.32hr | **~171hr (~7.1 days)** | **~32.5hr (~1.4 days)** | ~5.3x |

**Batch size** -- x-axis log base-2 (batch sizes are powers of 2: 16-512, evenly
spaced this way); y-axis (epoch time) log since times span ~1.3s-18s.
![](plots/batch_size_sweep.png)

**`num_dataloader_workers`** -- linear axes (small range, 0-8 workers).
![](plots/num_workers_sweep.png)

**8xH100 multi-GPU** -- x-axis log base-2 (GPU counts are powers of 2: 1/2/4/8);
y-axis linear speedup, with the L4 single-GPU reference line for comparison.
![](plots/h100_multigpu_speedup.png)

Validated production config: `--batch_size 256 --num_dataloader_workers 4
--use_cuikmolmaker_featurization --cache --tf32`, scaling to 8xH100. `--cache`
and `--tf32` are both opt-in (default off) -- pass them explicitly to get the
documented speedup; see `--cache`'s docstring for the ~1TB+ host-RAM cost at
num_workers=4 on 8 GPUs with the full corpus.

## What worked

| Optimization | Why it helped |
|---|---|
| TF32 matmul (`torch.backends.cuda.matmul.allow_tf32 = True`) | Off by default in this torch build even on TF32-capable GPUs. GEMM is the majority of this model's GPU kernel time. Single biggest win: -9.9%/-17.2% (epoch0/epoch1). |
| Skip DDP at `WORLD_SIZE=1` | DDP's per-parameter autograd hook and gradient bucketing cost real CPU overhead even with nothing to synchronize against. Only applies to single-GPU runs -- does not hold once scaling to multiple GPUs, where DDP is required. |
| Fused Adam (`torch.optim.Adam(..., fused=True)`) | Non-fused Adam launches several small kernels per parameter tensor (compute `exp_avg`/`exp_avg_sq`, bias correction, the update) -- for a model with hundreds of parameters, hundreds of kernel launches per step. Fused Adam does the whole model's update in one CUDA kernel instead, cutting launch overhead. |
| `num_dataloader_workers` 0->1 + `persistent_workers=True` | With 0 workers, batch featurization runs serially in the main process -- GPU idles while CPU prepares the next batch. With 1 worker, a separate process prepares the next batch while the GPU computes on the current one. `persistent_workers=True` keeps that worker process (and its `MolGraph` cache) alive across epochs instead of respawning it every epoch. Workers=2+ regresses from CPU contention on this host's core count. |
| Vectorized `Readout.forward` mean-pooling (`index_add_` over the batch) | Per-molecule embeddings are the mean of their atoms' embeddings. The old code computed this with a Python loop over each molecule in the batch; `index_add_` scatter-adds every atom's embedding into its molecule's running sum in one GPU call for the whole batch, then divides by atom count -- one kernel instead of a loop of small per-molecule ops. Verified numerically equivalent (50 randomized trials, ~1.2e-7 max diff) before landing. |
| `args.cache = True` (MolGraph memoization by SMILES) | Caches each molecule's parsed `MolGraph` by SMILES so repeat molecules across epochs skip RDKit re-parsing. Only byte-preserving when `bond_drop_rate=0` (this job's default) -- a nonzero `bond_drop_rate` makes a SMILES's graph non-deterministic (random bonds dropped per call), so caching it would replay a stale random pattern instead of a fresh one. The code enforces this: caching only activates when `args.bond_drop_rate == 0` (`kermt/data/molgraph.py:521`); it's a safe no-op fallback otherwise, not a correctness risk. |
| Parse each SMILES once per batch (`mols=` threaded into `mol2graph`/`atom_random_mask`/`bond_random_mask`) | Was 3x redundant `Chem.MolFromSmiles()` calls per batch. |
| Dedup redundant `.item()` GPU syncs (training + validation loops) | Up to 7 separate syncs/batch collapsed to 1 -- biggest single-commit win in the smoke-test sweep (-17.8% total). |
| Smaller "strictly less work" wins (kept even when timing delta was noise-level) | Hoisted stateless loss modules to module-level singletons, removed dead-code accumulators, consolidated redundant tensor conversions, `shutil.copyfile` instead of re-serializing the duplicate checkpoint write, SMARTS pattern compilation hoisted to import time, `ndtri`-based truncnorm sampling instead of `scipy.stats.truncnorm` (verified exact match over 200k draws). |
| `worker_init_fn` rebuilds `cuik_molmaker` feature tensors per DataLoader worker | Required for `--use_cuikmolmaker_featurization` + `num_dataloader_workers>0` to work at all -- see Correctness verification below. |

## What didn't work, and why

| Attempt | Result |
|---|---|
| `amp=True` (bfloat16 autocast) | ~2.7x *slower*. The flag's own docs already warned this is a memory lever, not a throughput win, on this gather/scatter-bound graph encoder. |
| `pin_memory=True` | Regressed on first attempt (no worker process yet to overlap the pinned transfer with); came back as a small real win once dataloader workers landed. Same optimization, different verdict depending on what else had already landed. |
| `num_dataloader_workers` 1->2 | Regressed -- CPU contention on this host's core count outweighs the extra overlap. |
| Consolidating validation's accuracy-counter syncs | Fewer syncs but more list/dict bookkeeping; net worse at only 20 calls/run -- not enough volume for the sync savings to pay for the added work. |
| `np.stack()` before `torch.tensor()` for one collation path | Silenced a UserWarning but wasn't actually faster. |

### Kernel fusion -- investigated four separate ways, consistently not a win

The message-passing gather+sum (`select_neighbor_and_aggregate` in
`kermt/util/nn_utils.py`, `index_select_nd(...).sum(dim=1)`) looks like an obvious
fusion target. Four independent attempts to fuse it (or the attention block) all
lost, for the same underlying reason:

| Attempt | Result |
|---|---|
| `F.embedding_bag(mode='sum')` | Numerically verified equivalent (1e-6 fwd, 0.0 bwd diff), 1.73x faster in an isolated synthetic benchmark at `n_rows=5000`, but **33% slower** at this job's real scale (`n_rows~800`, `max_nb~4`). |
| Hand-written Triton kernel (forward gather+sum, backward via `tl.atomic_add`, no sort) | Numerically verified (1.9e-6 fwd, 0.0 bwd diff), deliberately benchmarked at real scale from the start this time -- **still 0.68x (slower)**. |
| `F.scaled_dot_product_attention` in place of naive matmul/softmax | **~3x slower** (3.1ms/call vs 1.06ms/call) at this job's actual attention shape (`seq_len=4`, softmax over 4 MPN outputs per node, not a real per-molecule attention map). |
| `torch.compile(model, dynamic=True)` | **2.5x slower**; this model's per-batch atom/bond counts vary enough that dynamo recompiles constantly instead of reusing a compiled graph. |

**Why all four lose the same way**: at this job's real per-call scale (hundreds of
rows, not thousands), the actual compute is trivial -- the operation is
dispatch/launch-overhead-bound, not compute-bound. A more "fused" primitive's own
per-call overhead (Python dispatch, kernel selection, JIT lookup, compilation)
costs more than PyTorch's already-optimized native ops. This was independently
confirmed, not just carried over as an assumption from a prior session's findings.

## Correctness verification

The fixed judge (`pretrain_prepare.py` /
`pretrain_test.py` / `pretrain_train.py`) runs a small, fixed job (`train_9k`/
`val_1k`, `batch_size=32`, `epochs=2`, world_size=1) and checks:

| Check | What it covers | Defined in |
|---|---|---|
| `check1_data` | Real dataloader pipeline builds fixed input batches (`av_task`/`bv_task`/`fg_task` targets) that exactly match a frozen reference -- catches a data/collation regression. | `check_batch_data_integrity()`, `pretrain_prepare.py` |
| `check2_model` | Loads a frozen reference checkpoint, runs one deterministic forward+backward pass on the fixed batches, checks loss and every parameter's gradient norm match a frozen reference within a precision-calibrated tolerance -- catches a model-computation regression. | `check_model_computation()`, `pretrain_prepare.py` |
| `check3_dynamics` | Runs the real 2-epoch training job and checks the actual train/val loss trajectory lands within tolerance of two real baseline runs -- catches a training-dynamics regression (optimizer, scheduler, numerics compounding over steps). | `check_training_dynamics()`, `pretrain_prepare.py`, read from `run.log` |
| `check4_integrity` | Dataset size, steps/epoch, and every hyperparameter printed in the run's own log match the fixed expected values exactly -- catches silently shrinking the job or overriding an argument. | `check_job_integrity()`, `pretrain_prepare.py`, read from `run.log` |
| `check_repo_tests` | Re-runs `tests/unit/test_vocab_task_inputs.py` + `test_arch_flag_backfill.py` (label/graph-batch alignment, checkpoint/flag compatibility). | `check_existing_repo_tests()`, `pretrain_prepare.py` |

All 4 checks plus the full `tests/unit/` suite (233 passed, 2 skipped, run
separately and more broadly than just the 2 files above) pass on this branch,
re-verified independently after rebasing onto current `develop`.

One gotcha worth recording: `check3_dynamics` initially failed (~7.3% off a stale
reference constant) after the rebase. Root cause -- `develop`'s own
`--zero_pad_row` default flip (a real correctness fix, landed *after*
`pretrain-sep17b` branched) legitimately shifts training dynamics, and the judge's
hardcoded reference loss predates that fix. Confirmed with an apples-to-apples
comparison against the *unoptimized* baseline on current `develop`, on both the
L4 sandbox and the H100 cluster:

| | epoch-1 train_loss |
|---|---|
| Plain `develop` baseline (sandbox) | 5.549306 |
| This branch (sandbox) | 5.593511 |
| Plain `develop` baseline (cluster) | 5.583765 |
| This branch (cluster) | 5.578939 |
| Stale judge constant | 5.2119 |

Both environments land within ~0.1-0.8% of current `develop`'s own baseline, not
the stale ~5.21 reference -- i.e. this branch tracks current `develop` correctly;
the judge constant is just out of date. Not a bug in this branch.

## Not included in this PR

A pre-existing bug in `kermt/data/kermtdataset.py`'s `get_data()`: for a dataset
whose total sample count is an exact multiple of `sample_per_file`, the last file's
sample count computes to 0 (`n_samples % sample_per_file == 0`), silently dropping
that file's data. This predates `pretrain-sep17b` and is unrelated to any change
here -- scoped for a separate follow-up PR since a naive fix breaks `train_9k`'s
legitimately-empty last file.
