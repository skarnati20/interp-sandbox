# Qwen4 TRAIN collection and task cross-validation

## Expansion to 90 TRAIN and the same 20 TEST tasks

The expanded final selection is
`configs/deepswe/plan.experiment.qwen4.90-20.cv.json`. It includes every eligible
task in the pinned 113-task catalog, excluding calibration tasks 1–3. Every
existing TRAIN and TEST assignment is retained. The original 40 TRAIN rollouts
are reused; no completed task is repeated.

The additional 50 TRAIN tasks are frozen in
`configs/deepswe/batches.experiment.qwen4.90-20.json`: 40 tasks for the first
batch and the remaining 10 for the later batch. Selection seed 42 samples the
first batch from the 50 previously unselected identities without using outcomes
or rollout lengths. The saved complement is the later batch; missing tasks do
not trigger replacement sampling.

The first batch uses the intermediate
`configs/deepswe/plan.experiment.qwen4.80-20.cv.json` with `--new_train_only`.
That schedules exactly its 40 added TRAIN identities. Finish or resume that
batch before collecting the final 10 under the saved 90/20 plan, again with
`--new_train_only`. Both plans retain the same 20 untouched TEST identities.
Use a separate output directory and matching image lock for each batch.
After replay, merge all TRAIN feature sources under the final 90/20 plan and
fit the existing four-fold task CV probes. TEST collection follows final probe
selection and freezing. Collection settings and checkpoints 1, 5 and 10 are the
same as the existing Qwen4 FP8 experiment.

## Earlier 40 TRAIN / 20 TEST plan

The current experiment uses
`configs/deepswe/plan.experiment.qwen4.40-20.cv.json`. TRAIN is the ten existing
Qwen4 FP8 traces plus **30 additional tasks**. TEST contains 20 separate tasks.
The original 10/40 manifest, collected traces and frozen ten-task probes remain
unchanged. No language-model weights are trained.

## Selection and reuse

The new plan retains every original TRAIN identity in TRAIN and all 50 original
selected identities in the experiment. It adds ten previously unselected catalog
tasks with selection seed 42, then samples 20 TEST identities from the uncollected
pool with split seed 42. Thus 30 additional TRAIN tasks and 20 TEST tasks still
need collection. Calibration tasks 1–3 remain excluded. No outcomes or rollout
lengths select these identities. This is a newly versioned experiment; its TEST
memberships differ from the old plan.

To reproduce the supplied plan at a fresh path, without any collection:

```bash
PY=/path/to/cpu-probe-env/bin/python
RUN_ROOT=/path/to/new-experiment
"$PY" scripts/prepare_deepswe.py \
  --extend_train_plan configs/deepswe/plan.experiment.vllm.10-40.json \
  --train_tasks 40 --eval_tasks 20 --selection_seed 42 --split_seed 42 \
  --output "$RUN_ROOT/plan.40-20.json"
PLAN="$RUN_ROOT/plan.40-20.json"
OLD_FEATURES=artifacts/deepswe/qwen4-train10-20261203/gpu/features-train
```

Saved plans are exclusively created. Reuse that same file across models and
resumed runs rather than rerunning selection. For the existing ten traces,
reuse their replay feature directory; neither generation nor GPU replay needs
repeating. The merge command checks original completion/file hashes, source
TRAIN assignments, native labels, acting settings and model/extractor identities.
It copies activation and journal bytes unchanged and records the original
selection, run configuration and completion receipts. Incompatible sources fail.

An optional CPU-only preview copies the existing ten and explicitly reports the
30 missing TRAIN tasks. This cannot be used to freeze a 40-task CV probe:

```bash
"$PY" scripts/merge_deepswe_train.py --plan "$PLAN" --sources "$OLD_FEATURES" \
  --allow_incomplete --output_dir "$RUN_ROOT/reused-ten-preview"
```

## Collect only the additional 30 TRAIN tasks

Use the same pinned Qwen4 model/runtime and acting configuration as the existing
traces. Follow the setup and server instructions in [the Qwen4 guide](deepswe-qwen4.md).
The commands below do not start or rent a GPU themselves. Lock images on the
controller before paid compute. Supply the actual source and environment paths.

```bash
CONFIG=configs/deepswe/collection.experiment.qwen4_fp8.vllm.json
IMAGES="$RUN_ROOT/images.train.json"
"$PY" scripts/lock_deepswe_images.py --plan "$PLAN" --partition train \
  --deepswe_dir "$SOURCES/deep-swe" --output "$IMAGES" --pull

"$PY" scripts/collect_deepswe.py --plan "$PLAN" --config "$CONFIG" \
  --images "$IMAGES" --partition train --new_train_only \
  --max_infrastructure_retries 2 --retry_backoff_seconds 30 --recovery_timeout_seconds 120 \
  --output_dir "$RUN_ROOT/vllm-new-train30" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" \
  --mini_dir "$SOURCES/mini-swe-agent"

"$PY" scripts/replay_deepswe_activations.py \
  --rollouts "$RUN_ROOT/vllm-new-train30" --check_train_coverage

# Free vLLM's GPU memory before exact-token replay, as in the Qwen4 guide.
"$REPLAY_PY" scripts/replay_deepswe_activations.py \
  --rollouts "$RUN_ROOT/vllm-new-train30" \
  --service_config "$REPLAY_CONFIG" --output_dir "$RUN_ROOT/features-new-train30"
```

`--new_train_only` excludes the ten parent TRAIN identities from scheduling;
it does not remove them from the saved plan. Collection/replay reports retain
full-plan coverage and distinguish the requested new batch. Their CPU coverage
check describes the new batch only; the combined cohort is checked again before
fitting. Resume with the original command plus `--resume`. Missing/interrupted
episodes keep their identities; no replacement tasks are drawn.

### Automatic recovery during collection

The collection CLI enables two additional infrastructure attempts per task by
default (three attempts total). It detects OOM responses, connection failures,
temporary server errors/rate limits and killed workers from failure receipts.
Reason codes are retained without copying provider error bodies or credentials.
After owned-environment cleanup, it waits 30 seconds before the first retry and
60 before the second, checks that the same model service is available, and
automatically requeues the missing task. Other selected tasks and completed
episodes keep their identities. A restarted task begins from its original
prompt with the original seed schedule; this is task-level recovery, not
continuation from a saved conversation turn.

Naturally completed successes and failures are never rerun. Committed cutoffs
stay excluded under the existing label policy. Context/output/time cutoff
attempts and cancellation are not automatically retried. Authentication,
identity and evidence-validation failures stop recovery. Unclassified errors
remain missing rather than being assumed transient. No replacement tasks are
sampled and no model/context/generation settings change.

Model readiness has a 120-second timeout. A service that stays down or a task
that exhausts its retry budget stops the batch with an incomplete status and
nonzero CLI exit. The collector waits for the existing model service; it does
not restart the model server, rent compute or resize GPU memory. Pod shutdown
still uses the deployment's existing controls.

`collection_status.json` includes per-task recovery decisions and the stop
reason; original failed attempts remain in `attempts/`. Counts persist across
`--resume`, so repeated command launches do not silently reset the budget.
After fixing a persistent problem, an operator can explicitly increase
`--max_infrastructure_retries`; this changes the coordinator budget, not the
saved acting configuration. Set it to `0` to disable automatic recovery.

## Merge, cross-validate and freeze on CPU

```bash
"$PY" scripts/merge_deepswe_train.py --plan "$PLAN" \
  --sources "$RUN_ROOT/features-new-train30" "$OLD_FEATURES" \
  --output_dir "$RUN_ROOT/features-train40"

"$PY" scripts/probe_deepswe.py --plan "$PLAN" \
  --data_dir "$RUN_ROOT/features-train40" --output_dir "$RUN_ROOT/probe-train40" \
  --layer 32 --anchor pre_gen --checkpoints 1 5 10
```

The saved plan automatically enables four-fold stratified task CV, seed 42,
with `C = [0.01, 0.1, 1, 10]`. All rollouts from a task stay in one fold.
Normalization and the classifier are fitted separately inside each training
fold. The same folds and matched eligible episodes are used across checkpoints
and the token/time baselines. Each task has total scoring weight one.

The primary turn-5 activation probe chooses C by pooled out-of-fold log loss.
Ties favor the smaller C (stronger regularization). That C is then used to refit
all checkpoint probes and scalar baselines on the complete eligible TRAIN
cohort. The manifest stores settings, task folds, source hashes, candidate
metrics, out-of-fold predictions and the selected C. These are development
scores, not unbiased final test scores. The classification threshold stays at
0.5; CV does not establish that this threshold is suitable for automatic shutdown.

CV fitting requires every planned TRAIN rollout to have a committed outcome.
Natural completions supply labels; cutoffs/infrastructure failures are reported
and excluded under the existing policy. Tasks completing before checkpoints are
reported, not padded. Existing primary/secondary checkpoint coverage rules still
apply. CV needs at least four tasks in each task-outcome stratum and both classes
in every training/validation fold. Insufficient coverage stops fitting without
resampling or changing assignments. Actual folds are saved when the complete
TRAIN labels are available; incomplete collections cannot silently redraw folds.

Only after freezing the probe should the 20 TEST tasks be collected and replayed,
using the full new plan and a TEST image lock. Follow the existing TEST commands
with `--probe_dir "$RUN_ROOT/probe-train40"`. TEST outcomes never tune C,
normalization, checkpoints or thresholds. Keep turn 5 primary, turn 1 the early
comparison, and turn 10 secondary. Report false failure alerts on successful
tasks, failure detection, coverage and token/time baseline comparisons. The
existing ten traces have been inspected during development, so CV is exploratory;
the untouched TEST tasks provide the final evaluation.
