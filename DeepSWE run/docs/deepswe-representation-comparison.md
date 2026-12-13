# TRAIN layer and token-pooling comparison

This is an exploratory development experiment using the existing ninety TRAIN
rollouts, their native outcomes, and their frozen four task folds. It leaves the
twenty official TEST tasks, original probes, rollout policy, and task assignments
unchanged. It never launches a rental or generates a new rollout.

`configs/deepswe/comparison.qwen4_fp8.json` declares eight candidates before replay:
zero-based decoder blocks **8, 20, 32, 39**, each using **last_token** or
**last_32_mean**. The latter averages the last `min(32, prompt_length)` token states
in float32, then stores float16. Pooling retains all 8,192 residual-stream
coordinates. It includes the prompt suffix and excludes the checkpoint response
and every later token. One forward pass captures all eight candidates.

Turn **5 pre_gen** remains primary; turns **1 and 10** are comparisons. The seven
predeclared C values span `1e-8` through `1e4`. Three inner task folds select layer,
pooling and C by turn-5 log loss; the original four outer folds evaluate that
selection procedure. Preprocessing is fitted on training folds only. Other turns
use the same selected candidate and C. Every individual candidate is reported;
the best outer score is not used to select a winner. Constant-prior, prefix token
count and prefix elapsed-time baselines are included. Scalar baselines select
their own C inside the inner folds. Results remain TRAIN development estimates.

## CPU preparation

Use the existing probe environment with NumPy, pandas, torch and scikit-learn.
The preparation command verifies frozen input hashes, native TRAIN receipts,
exact prefix token hashes, and existing task folds before packaging prompts. Only
TRAIN episode paths are admitted, even when a source contains TEST directories.
Output must be separate from inputs. Missing tasks are listed with their original
assignments; an incomplete package cannot run replay or fit probes.

```bash
RUN=artifacts/deepswe/qwen4-layer-pooling-20261212
REF=artifacts/deepswe/qwen4-replay80-cv90-20261212
python scripts/compare_deepswe_representations.py prepare \
  --frozen_probe "$REF/frozen-probe" --reference_features "$REF/features-train90" \
  --sources artifacts/deepswe/qwen4-train10-20261203/rollouts \
    artifacts/deepswe/qwen4-train30-20261211/rollouts \
    artifacts/deepswe/qwen4-train50-batch40-20261212/rollouts \
    artifacts/deepswe/qwen4-train90-final10-20261212/rollouts \
  --output_dir "$RUN/requests"

# This uses only the existing block32/last-token activations, not synthetic alternatives.
python scripts/compare_deepswe_representations.py fit \
  --requests "$RUN/requests" --baseline_only --output_dir "$RUN/existing-baseline"
python -m unittest tests.test_deepswe_representation_comparison
```

The request package is portable: it contains only TRAIN checkpoint prompt IDs,
original reference vectors, labels, folds, hashes and prefix baseline statistics.
No raw rollout directories are needed on the replay host. `prepare` and `fit` do
not load language-model weights or call a model service.

## Separately authorized GPU replay

The new layers and pooling vectors are not recoverable from the existing saved
vectors. They need one additional model forward pass per saved checkpoint prompt,
**270 passes for ninety tasks**, using the same official FP8 checkpoint. Multiple
layers share each pass; no tools or agent responses are executed. Capture now runs
through the final block, so the prior block32 replay time is not a capacity or
cost guarantee. Verify the pod identifier in a copy of the pinned service config
before using this command. Starting paid compute requires separate authorization.

```bash
python scripts/compare_deepswe_representations.py replay \
  --requests "$RUN/requests" --service_config /path/to/verified-replay-config.json \
  --output_dir "$RUN/features"
# An interruption reruns only unfinished tasks; never resamples or substitutes tasks.
python scripts/compare_deepswe_representations.py replay \
  --requests "$RUN/requests" --service_config /path/to/verified-replay-config.json \
  --output_dir "$RUN/features" --resume
python scripts/compare_deepswe_representations.py fit \
  --requests "$RUN/requests" --features "$RUN/features" --output_dir "$RUN/comparison-fit"
```

Every replayed checkpoint must reproduce its saved block32/last-token control
within predeclared `rtol=atol=0.001`; a mismatch stops before committing that task.
Completed tasks are published atomically, checked by hash on resume, and reused
only with the identical request package and extractor identity. There are no
automatic retries. An interrupted task needs an explicit `--resume` invocation.
Fitting refuses missing tasks and never silently narrows the evaluation set.
Comparison artifacts have a separate schema and do not become a frozen TEST probe.

CPU torch fixtures verify pooling, indexing, single-pass extraction, hook cleanup,
resume behavior, reference parity gates, and nested task splits. These fixtures do
not establish real Qwen4 FP8 GPU capacity or vLLM/Transformers numerical agreement.

## Later TRAIN checkpoints

`configs/deepswe/comparison.qwen4_fp8.turn15-20.json` declares a separate follow-up
at turns **15 and 20 pre_gen**, repeating turn 10 as a numerical control. Prepare
it with the same command and sources above, adding `--spec` with that path and a
fresh output directory. Native saved receipts already contain these exact prefixes;
no rollout is regenerated. The original turn-5 experiment remains frozen.

This follow-up tunes each checkpoint separately inside the same task folds and
uses float64 for the local classifier. The layers, poolings, C grid, labels and
outer task assignments are unchanged. Later results are exploratory TRAIN estimates.

The follow-up uses the original pinned QSA indexer calculation
(`qsa_score_query_chunk_size: 0`). An experimental 128-query implementation passed
CPU fixtures but failed the saved activation control on the H200 and was blocked
before the full batch. It is not enabled in this protocol. Unused CUDA allocator
memory is released between independent prefixes.

Before the batch, `capacity` tests the longest saved prompt at each checkpoint,
requires finite outputs and at least 5% peak allocated-memory headroom, and checks
the saved turn-10 control. The full replay requires that successful report with
the identical package and extractor. Every task repeats the turn-10 control check.

```bash
python scripts/compare_deepswe_representations.py capacity \
  --requests "$RUN/requests" --service_config /path/to/verified-replay-config.json \
  --output_dir "$RUN/capacity"
python scripts/compare_deepswe_representations.py replay \
  --requests "$RUN/requests" --service_config /path/to/verified-replay-config.json \
  --capacity_report "$RUN/capacity/capacity.json" --output_dir "$RUN/features"
python scripts/compare_deepswe_representations.py fit \
  --requests "$RUN/requests" --features "$RUN/features" --output_dir "$RUN/comparison-fit"
```

Capacity failure blocks the batch. Missing tasks are reported without replacing
them or fitting a smaller cohort. The twenty official TEST tasks remain excluded.
