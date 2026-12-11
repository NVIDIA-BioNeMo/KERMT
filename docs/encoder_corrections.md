# Encoder corrections

KERMT's graph transformer is inherited verbatim from
[tencent-ailab/grover](https://github.com/tencent-ailab/grover). Four things in it diverge
from the GROVER paper ([arXiv:2007.02835](https://arxiv.org/abs/2007.02835)), and one
further flag is an experiment rather than a correction. Each gets its own flag, and each
can be reverted on its own. Every flag except `--zero_pad_row` defaults to the inherited
behaviour. `--zero_pad_row` is **on by default** as of v2.1, and the released v2.1
checkpoint (`nvidia/NV-KERMT-70M-v2-1`) was pretrained with it on.

**Existing checkpoints are unaffected.** A checkpoint saved before these flags existed,
including `nvidia/NV-KERMT-70M-v2` and the local pretrain checkpoints, loads with the
inherited behaviour (see [Checkpoint and argument plumbing](#checkpoint-and-argument-plumbing))
and reproduces its output bit-for-bit; this is checked by extracting embeddings before and
after and comparing md5s. **New pretraining runs do change:** they get `--zero_pad_row`
unless you pass `--no-zero_pad_row`.

## The flags

| flag | what it fixes | severity | default |
|---|---|---|---|
| `--attn_scope graph_node` | The attention doesn't attend over the graph. It normalises over the 4 message-passing heads of a single atom, so no atom ever sees another atom. | high (**the main finding**) | `legacy_head` |
| `--attach_fea` | Bond features never reach node-view message passing, so the paper's `AGGREGATE({h_v, h_u, e_uv})` runs without its `e_uv` term. | medium | off |
| `--dyn_depth_share per_head` | The query, key and value networks each draw their own random depth on every batch, so Q can see 4 hops while K sees 7. | medium | `per_mpn` |
| `--zero_pad_row` | The padding row isn't zero, so every atom absorbs a stray vector whose size depends on which molecules share its batch. Measured at ~9% of the atom-embedding signal on a checkpoint trained without it. | **high** | **on** (`--no-zero_pad_row` to disable) |
| `--encode_dyn_depth` | **Not a correction.** Tells the model how many hops produced each representation. An experiment, and the one thing here the paper does not describe at all. | unknown | off |

`--attn_scope`, `--dyn_depth_share` and `--zero_pad_row` change no parameter shapes, so
those three are capacity-matched: switching them changes what the model computes without
changing how many parameters it has. `--attach_fea` and `--encode_dyn_depth` both add
parameters — see their sections.

## Where the flags apply

**These are pretrain-time decisions**, settable on `pretrain_ddp.py`. Everywhere else they
are read back from the checkpoint and cannot be set:

| entry point | behaviour |
|---|---|
| `pretrain_ddp.py` | settable; this is where you choose |
| `main.py finetune` | on the parser, but `load_checkpoint` overrides them from the checkpoint. They only apply when finetuning **without** `--checkpoint_path`. |
| `main.py predict` | not on the parser — read from the checkpoint |
| `task/extract_embeddings.py` | read from the checkpoint |
| `skills/_shared/scripts/run_pretrain_local.py` | forwarded from the checkpoint on continue-pretrain |

---

## `--attn_scope` — the attention doesn't attend over the graph

### What the paper describes

A molecule's atoms all attend to each other. §3.1 defines the block as
`softmax(QKᵀ/√d)V` over the atom set — an `n×n` matrix for an `n`-atom molecule — and
calls it "a variant of GAT on a fully connected graph constructed by V". That global
atom-to-atom interaction is the entire reason for putting a transformer on top of the
message-passing network. The NeurIPS 2020 reviewers read it the same way; Reviewer 1
describes "dense self-attention (all nodes attend over *all* nodes, ignores graph
structure)". The bond-view block is the same thing on the line graph, where bonds play the
role of nodes.

### What the code does

A batch packs every molecule into one flat table of atoms; molecule boundaries live only
in `a_scope` / `b_scope`. `MTBlock` runs four message-passing heads, stacks their outputs
into a `(n_atoms, 4, hidden)` tensor, and hands it to a stock BERT-style
`MultiHeadedAttention`.

That module takes `query.size(0)` as its batch size. So it reads the tensor as
*n_atoms independent sequences, each of length 4*. The softmax normalises over the four
heads of a single atom. With `hidden=800` the score tensor is `(n_atoms, 4, 4, 4)`: one
4×4 mixing matrix per atom.

**No atom ever attends to any other atom.** `a_scope` and `b_scope` are unpacked at the
top of `MTBlock.forward` and repacked untouched at the bottom — they never reach the
attention. The `mask` argument is plumbed all the way down to `Attention.forward` and is
never passed a value.

### Why this is a wiring mistake, not a design choice

- **`W_o` is `Linear(hidden * num_attn_head, hidden)`.** That shape is only meaningful if
  each head emits a full-width `hidden` vector per atom, which are then concatenated and
  projected — precisely the paper's `Concat(head_1..head_A)W^O`. It has always been sized
  for the geometry this flag restores.
- **The block has two output projections.** `MultiHeadedAttention` already contains its own
  `output_linear: Linear(hidden, hidden)`. Having that *and* `W_o` is redundant unless
  `W_o` was meant to consume a genuine per-head concatenation.
- **The inner module is stock `codertimo/BERT-pytorch`** — `linear_layers` as a 3-element
  list, `output_linear`, and the `# why 3: query, key, value` comment are all verbatim. It
  expects `(batch, seq, d_model)`. Dropped into a flat graph layout it silently
  reinterprets the axes, and because the number of heads happens to equal the inner head
  count, the shapes line up and nothing errors.

### What it costs the model

The paper's one architectural claim over a plain D-MPNN — long-range atom interaction — is
absent. The receptive field is capped by the message-passing depth: with `depth=6` that is
5 hops inside the q/k/v networks plus one more in the pointwise feed-forward. Atoms more
than about six bonds apart never exchange information, and the only global mixing is the
mean readout at the very end. The attention that does exist is a softmax over four
elements, largely subsumed by `W_o`, which is a full linear map over the same
concatenation and could express any *fixed* head mixture by itself.

### Implementation

`MultiHeadedAttention` and `Attention` are unchanged. `MTBlock` gathers the packed batch
into a padded per-molecule view using `build_segment_index` (`kermt/util/nn_utils.py`),
passes the mask that was always accepted but never supplied, and scatters the result back.
Both directions use `index_select` only, so the path remains legal under
`torch.use_deterministic_algorithms(True)`, which `main.py` enables for every
finetune/eval/predict run and under which `index_copy_`, `index_put_` and `scatter_add_`
all raise.

The packed padding row is attended as its own one-element segment, which keeps its output
a deterministic function of its own features and guarantees a non-empty sequence even when
every molecule in the batch has zero bonds.

### Cost

The padded view inflates the *attention* activations, but the twelve message-passing
networks dominate the block, so the end-to-end cost is small. Measured on one L4,
forward+backward through `GTransEncoder` at `hidden=800, heads=4, depth=6`:

| mode | batch 32 | batch 128 |
|---|---|---|
| `legacy_head` | 146 ms, 1.51 GB | 610 ms, 5.33 GB |
| `graph_node` | 154 ms (1.05×), 1.60 GB | 650 ms (1.07×), 5.85 GB |

**Revert:** drop the flag.

---

## `--attach_fea` — bond features never reach node-view message passing

The paper's message-passing step aggregates `{h_v, h_u, e_uv}`: the node, its neighbour,
**and the bond between them**. `Head` hardcodes `attach_fea=False` for all three of its
q/k/v networks, so the `e_uv` term is dropped. In the atom view, message passing therefore
sees only neighbouring atom states — bond type, aromaticity, ring membership and
stereochemistry never enter it. (The bond-view branch still processes bonds, so the
information is not lost from the model as a whole, but the atom view is computing
something weaker than the paper specifies.)

`--attach_fea` restores it in both directions: the atom view attaches bond features, the
bond view attaches atom features.

**This flag changes parameter shapes**, unlike the other three. `W_h` gains the attached
width, going from `Linear(hidden, hidden)` to `Linear(hidden + attached_fdim, hidden)`. A
checkpoint trained without the flag cannot be loaded with it — the mismatch is loud and
safe, but it does mean this can only be evaluated by pretraining from scratch.

One implementation note worth knowing if you touch this: `MTBlock` only projects *its own*
view to `hidden_size`, so the attached tensor arrives at its **raw** width — 165-dim bond
features in the atom view, 151-dim atom features in the bond view. `Head` previously
assumed `hidden_size`, so simply flipping the flag on gave
`RuntimeError: mat1 and mat2 shapes cannot be multiplied (11x197 and 32x32)`. The real
width is now threaded from `GTransEncoder` through `MTBlock` into `Head`, and `Head` raises
if the flag is on without it.

(Unrelated but adjacent: `no_attach_fea` appears in `get_model_args()` but has no parser
entry and is read by nothing. It is dead.)

**Revert:** drop the flag.

---

## `--dyn_depth_share` — q, k and v each draw their own depth

`Head` hardcodes `dynamic_depth="truncnorm"` for all three of `mpn_q`, `mpn_k` and
`mpn_v`, and each one draws its own random depth on **every batch**. So within a single
attention head, the queries can come from a 4-hop network while the keys come from a
7-hop one — the two are then compared by a dot product. The paper specifies a single `K_l`
per layer, resampled per epoch.

- `per_mpn` (default) — inherited: three independent draws.
- `per_head` — one draw shared by `mpn_q` / `mpn_k` / `mpn_v`.
- `per_block` — one draw shared by the whole `MTBlock`.

All three still resample per batch rather than per epoch; that part is unchanged. The
sampling itself is unchanged too — `sample_dynamic_depth` is the inherited code lifted out
of `MPNEncoder.forward` verbatim so that the shared draws use the same distribution.

**Revert:** drop the flag.

---

## `--zero_pad_row` — the padding row is not zero

### The mechanism

A batch packs every molecule into one flat table of atoms, with **row 0 reserved as a
dummy**. For each atom the code stores a list of its neighbours' row numbers. That list
has to be a fixed width, because it is a rectangular tensor — and the width chosen is the
degree of the most-connected atom **anywhere in the batch**. Atoms with fewer neighbours
have their list padded out with row number 0.

Aggregation then looks up every row number in the list and sums the results. The dummy row
is supposed to be all zeros, so the padding entries contribute nothing.

**It is not all zeros.** Every projection in the block ends in a `LayerNorm`, and
`LayerNorm` applied to an all-zero vector returns its learned bias, which is not zero once
trained. So each atom's aggregation silently picks up

```
(degree of the widest atom in the batch  −  this atom's own degree)  ×  the LayerNorm bias
```

### How much it matters

Two effects, and the second is the one to care about.

1. It hands the model a free degree signal. Mild — degree is already an explicit input
   feature, so this is redundant rather than a leak.
2. **"The widest atom in the batch" is a property of the batch, not of the molecule.** So
   the same molecule produces different embeddings depending on which other molecules
   happen to be batched with it.

Effect 2 is the one that matters, and it is larger than it sounds. Measured on
`local/checkpoints/pretraining_paper` by embedding `CCO` alone and then in a batch with
three other molecules:

| | max atom-embedding drift | molecule embedding, cosine(alone, batched) |
|---|---|---|
| as shipped | **1.47 — 9.5% of signal** | 0.99722 |
| with `--zero_pad_row` | 0.0 | 1.000000 |

The LayerNorm biases this is built from are real: `node_blocks.0.layernorm.bias` has L2
norm 0.74 and `sublayer.norm.bias` 0.97 in that checkpoint.

So the same molecule genuinely does embed differently depending on which molecules share
its batch — by about 9% at the atom level, and about 0.3% angular on the molecule-level
readout that downstream code consumes. Not fatal, but well above rounding, and it means
extracted embeddings are not reproducible across different batch sizes or orderings. It is
exactly the property `test_graph_node_scope_is_molecule_isolated` guarantees for the new
attention path, violated by the default path today.

**Do not turn this on for an existing checkpoint expecting it to be a no-op** — the numbers
above are precisely how much its outputs would move. Like the others it is a pretrain-time
decision.

### Its impact *might* be positive, which is why this is a flag and not a fix

There is a real case that the leak *helps*, and it should be weighed before anyone turns
this on for a long run:

- **It re-injects degree at every block.** The leaked term is linear in `−degree(i)`.
  Degree is an input feature, but after several hops of aggregation the original one-hot is
  diluted; this hands the model a clean degree signal again at each block.
- **The direction is learned**, so in principle the optimiser can shrink `beta` if the leak
  hurts.
- **The batch-dependence is noise**, and noise regularises — effectively a data-dependent
  jitter on that degree signal.

The counter-argument, and why I would not bet on the leak being *well*-shaped: `beta` is
doing double duty. It is the `LayerNorm` bias for every real row as well as the padding
vector, so **the model cannot tune the leak independently** — its value is dominated by
what is useful for real features, and the degree signal is whatever happens to fall out of
that, scaled by an integer that depends on batch composition.

So `--zero_pad_row` may well make results worse. That is a legitimate outcome, and the
reason it is a flag rather than a correction applied outright. It is on by default as of
v2.1, whose released checkpoint was pretrained with it; pass `--no-zero_pad_row` to
pretrain with the inherited behaviour.

### The fix

The flag re-zeroes row 0 at **both** points where it becomes non-zero: immediately after
the `W_i` projection, which the per-head message-passing networks then read for every
padded neighbour slot, and after the output sublayer, which the downstream pointwise
feed-forward reads. Fixing only the second leaves message passing still absorbing the
bias, so an A/B would measure a partial effect;
`test_zero_pad_row_covers_both_positions` pins both. That test sets the `LayerNorm` bias
explicitly, because a freshly initialised bias is zero and would hide the entire problem.

**Revert:** pass `--no-zero_pad_row` (the flag is on by default).

---

## `--encode_dyn_depth` — tell the model how many hops it got (an experiment, not a fix)

**This one is not a divergence from the paper.** The paper does not propose it either. It
is included because the dyMPN design leaves an obvious gap.

The sampled depth `K_l` controls the message-passing loop and is then discarded. It never
enters a tensor and never conditions anything, so nothing downstream can tell a 3-hop
representation from a 9-hop one. Two consequences:

- Under the default `--dyn_depth_share=per_mpn`, the attention dot-products a query drawn
  at one depth against a key drawn at another, with no signal that they disagree. Encoding
  the depth is the alternative to forcing them to agree — it may be what makes `per_mpn`
  work as intended rather than as noise.
- At evaluation the depth is pinned to `args.depth`, so the model is always asked for one
  particular receptive field. Once the depth is encoded, it becomes a **lever you can turn
  at test time** instead of a fixed property of the run. The plumbing for that already
  exists: `MPNEncoder.forward`, `Head.forward` and `MTBlock` all accept an external
  `ndepth`, added for `--dyn_depth_share`. Exposing it on the CLI would be a small
  follow-on.

Implementation: a sinusoidal encoding of the hop count times one learned scalar gain, per
message-passing network, added **to the finished representation** — a conditioning label on
the node/edge embedding, the same shape of idea as a diffusion model's timestep. Sinusoidal
rather than a lookup table so that adjacent depths get similar codes and any depth is
encodable, which is what makes the hop count usable as a test-time dial. The gain is
**zero-initialised**, so switching the flag on is a no-op at step 0 and training starts from
exactly the function it would otherwise have had.

Tagging the output rather than the initial message is deliberate. Each message-passing
iteration re-adds the untagged `input` through the residual, so a tag injected before the
loop is progressively diluted over `ndepth − 1` steps and may barely survive to the
attention — which is the one place it needs to be read.

It composes with every `--dyn_depth_share` value. It adds parameters, so like
`--attach_fea` it can only be evaluated by pretraining from scratch.

One interaction worth knowing: the tag is added to every row including the reserved padding
row, which would re-break the invariant `--zero_pad_row` exists to restore. With both flags
on, row 0 is re-zeroed after tagging; `test_encode_dyn_depth_respects_zero_pad_row` pins it.

A caveat for A/B design: constructing the embedding **consumes RNG**, so an on-arm and an
off-arm at the same seed do not share initialisation for any parameter created afterwards.
Matched-seed comparisons across this flag (or `--attach_fea`) are not matched.

**Revert:** drop the flag.

---

## Also included

**Vocab-task accuracy logging.** Validation now reports top-1 accuracy for each vocab
branch (`val/av_task_from_atom_accuracy` and friends). Purely additive, always on, follows
the existing `recon_accuracy` precedent.

It is worth watching because the contextual-property label is a deterministic function of
the target's immediate neighbourhood, which the encoder can see — so the task is solvable
from local information alone. If the accuracy saturates near 1.0 early, that objective has
stopped contributing gradient. Observed 0.88 after two epochs on the 9k fixture, which is
a toy; check a real run's logs before drawing conclusions.

**Vocab-label alignment check.** The vocab task supervises individual atoms and bonds, so
each label must sit at the same index as the atom or bond it describes. Two independent
pieces of code decide those indices and nothing checked that they agreed:

- `MolGraph` parses the SMILES and lays atoms and bonds out in the packed batch. It emits
  **two rows per bond** (one per direction) and, when `--bond_drop_rate` is non-zero,
  **skips some bonds entirely**.
- `atom_random_mask` / `bond_random_mask` re-parse the same SMILES independently and emit
  **one label per RDKit bond**, with no knowledge of which bonds were dropped.

So with a non-zero bond drop rate the label vector is too long, every label after the first
dropped bond describes a different bond from the one it lands on, and the bond-vocab head
trains on shifted targets — with no error and a loss that still goes down.
`_check_vocab_label_alignment` now raises. `--bond_drop_rate` defaults to 0 in both
parsers, so this does not fire on any current configuration.

---

## Found but not changed

- **`MPNEncoder`'s `if self.dense:` is inverted**, as the inherited comment says
  (*"BUG here … The correct form should if not self.dense"*). But `args.dense` is force-set
  to `False` and has no parser entry, so the `else` branch runs and you get
  `act(input + message)` — the standard D-MPNN residual. The behaviour is right; only the
  flag's name is wrong.
- **`num_mt_block > 1` would crash under DDP.** Blocks after the first receive
  `hidden_size` input, so the `f.shape[1] != hidden_size` guard skips `W_i` entirely and
  its parameters never get gradient. DDP is built with `find_unused_parameters=False` when
  `embedding_output_type='both'`, so that combination fails. Latent; the default is 1.
- **`--hidden_size`'s pretrain default was 3** — its help text claimed an "actual dimension
  = hidden_size × 100" scaling that exists nowhere in the repo, so the default really was a
  3-dimensional encoder. It never bit because every entry point passes `--hidden_size`
  explicitly, and because with the default `--num_attn_head 4` it fails at construction
  (`assert d_model % h == 0`, and 3 % 4 ≠ 0). But with a head count that divides 3 it built
  one without complaint. **Changed here**: the default is now 800 — confirmed against both
  released checkpoints, whose saved args record `hidden_size=800` and whose `W_o` weights
  are `(800, 3200)`. That also makes the pretrain and finetune parsers agree, where they
  previously disagreed. The misleading scaling text is gone and the assert in
  `MultiHeadedAttention` now names both values.
- **`tests/integration/test_pretrain_finetune.py` fails at its predict stage** with
  `unrecognized arguments: --rdkit2D_normalization_type`. That flag is defined in
  `add_finetune_args` but not `add_predict_args`, and the test passes it to
  `main.py predict`. Verified identical on the commit this branch starts from, so it is not
  caused by this work — but it means the repo has no working end-to-end predict coverage.
- **`.gitignore` line 145 is `model/`**, which matches `kermt/model/`. Tracked files are
  unaffected, but any *new* file added under `kermt/model/` would be silently ignored.

---

## Checkpoint and argument plumbing

Three of the four flags change no parameter shape. That makes them the dangerous kind: a
checkpoint trained under one setting loads 100% of its weights under another with zero
warnings, and then computes different maths. Nothing crashes, nothing is logged, and the
numbers are quietly wrong. So each flag is wired through:

1. `add_encoder_fix_args()` in `kermt/util/parsing.py`, added to the **pretrain and
   finetune** parsers and deliberately **not** the predict parser — `task/predict.py`
   copies checkpoint args only `if not hasattr(args, key)`, so a default there would
   shadow the checkpoint.
2. `get_model_args()` in `kermt/util/utils.py`, so `load_checkpoint` forces the value from
   the checkpoint.
3. `get_legacy_arch_defaults()` / `apply_legacy_arch_defaults()`, applied **before** the
   whitelist copy. `get_model_args()` only copies keys the checkpoint *has*; a checkpoint
   predating a flag has nothing to copy and would otherwise inherit the current CLI
   default.
4. Every consumption site uses `getattr(args, key, legacy_default)`, never bare attribute
   access.
5. `task/extract_embeddings.py` seeds the same map for old checkpoints.
6. `task/kermttrainer.py::_check_arch_flags_match` hard-fails an architecture-mismatched
   resume. `pretrain_ddp.py` auto-resumes from `<save_dir>/last_checkpoint.pt`, never reads
   `ckpt["args"]`, and its strict `load_state_dict` passes whenever shapes match — so
   without this check, resuming without re-passing a flag would silently revert the
   architecture mid-run.
7. `skills/_shared/scripts/run_pretrain_local.py` forwards them on continue-pretrain.

`tests/unit/test_arch_flag_backfill.py` guards every one of those paths.

---

## Running the ablation on GB300 (aarch64)

`Dockerfile` is multi-arch and builds here unchanged — BuildKit's `TARGETARCH` selects
the aarch64 Miniforge installer, and `environment.yml`, cuik-molmaker included, installs
as on x86. (Before the variants were merged this needed a separate `Dockerfile.aarch64`;
it no longer does.) `scripts/smoke_aarch64.sh` builds it and checks the image,
cuik-molmaker, the unit suite and a short pretrain. An image built before the Dockerfile
installed the real cuik-molmaker carries a stub that raises; the smoke script flags it, so
rebuild before passing `--use_cuikmolmaker_featurization`.

```bash
./scripts/smoke_aarch64.sh              # --skip-build on re-runs, --gpus N
```

**Weights & Biases** is opt-in: leave `WANDB_PROJECT` unset for no logging and no key.
The key is read from `~/.wandb_key` (mode 600) and never baked into the image.

```bash
export WANDB_PROJECT=kermt-gb300 WANDB_ENTITY=<your-wandb-entity>
# optional: WANDB_BASE_URL (self-hosted W&B), WANDB_KEY_FILE, WANDB_MODE
```

**The ablation.** `KERMT_EXTRA_FLAGS` appends pretrain flags; `KERMT_RUN_TAG` keeps each
arm's `save_dir` and log apart, and without it the second run overwrites the first.
Repeated arguments take the last occurrence, so `KERMT_EXTRA_FLAGS` also overrides the
script's hardcoded `--epochs` and `--train_data_path`.

Each arm adds exactly one flag to the arm above, so every increment is attributable.
**`legacy` vs `attn` is the comparison that matters**; the rest are only worth the GPU time
if that one moves.

Leave the data paths out and the script's own 9k fixture is used, so the whole ablation is
runnable with no corpus — enough to confirm every arm trains and to compare curves, not
enough to decide anything. Add them to point at real data.

```bash
COMMON="--epochs 10"                                                    # 9k fixture
# COMMON="--epochs 10 --train_data_path <corpus> --val_data_path <val>" # real corpus

arm() { KERMT_RUN_TAG="$1" WANDB_RUN_NAME="$1" KERMT_EXTRA_FLAGS="$COMMON $2" \
        ./scripts/smoke_aarch64.sh --skip-build; }

# Each step adds one flag to the ones above it. The tag names the flag added at that
# step, numbered so the arms sort in order in W&B. --zero_pad_row is on by default, so
# the legacy arm turns it off; the pad arm turns it back on (the last occurrence wins).
STEPS=("legacy:--no-zero_pad_row" \
       "attn:--attn_scope graph_node" \
       "pad:--zero_pad_row" \
       "depth:--dyn_depth_share per_head" \
       "fea:--attach_fea" \
       "enc:--encode_dyn_depth")

FLAGS=""; i=0
for s in "${STEPS[@]}"; do
  FLAGS="$FLAGS ${s#*:}"
  arm "$((i++))-${s%%:*}" "$FLAGS"
done
```

To run a single arm, comment out the rest of `STEPS` — but keep the earlier entries, since
the flags accumulate. Stopping after `1-attn` gives the comparison that matters.

The first four arms are capacity-matched, so their differences are attributable to the
change under test. The last two add parameters, so those two increments confound the
change with a larger model.

**Scale.** 10 epochs is an example, not a verdict — enough to see whether curves separate.
A full-corpus arm is a multi-week run, so size the ablation to a corpus subset with equal
steps per arm, and only commit to the full run once `legacy` vs `attn` has been read.
