# Qwen4 FP8 rollouts and exact-token replay

This profile uses `Qwen/Qwen4-35B-A3B-FP8`, revision
`4d35041fcd017a5608bd83bb65388757919d029c`, for both vLLM generation and
Transformers replay. `configs/deepswe/qwen4.fp8.release.json` pins the official
metadata/tokenizer hashes, all 33 weight-shard hashes, and the Linux AMD64 vLLM
Qwen4 image by digest. The existing Qwen3.8 configurations remain available.
The required Transformers FP8 Triton kernel is also pinned to an immutable commit
and its CUDA sources are hash-verified and staged before replay. Replay loads that
local kernel rather than fetching a floating Hub version during inference.
Offline loading requests the same pinned file set as staging, so unrelated Hub
repository files are not required.

The rollout uses the reference Python tokenizer, reasoning effort `high`, and
preserves previous reasoning. Compatibility Jinja tokenization is not used.
Saved-prompt preparation matches the pinned server's tool-field ordering before
comparing token IDs; JSON key reordering otherwise changes the tool preamble's tokens.
Every admitted response includes the original vLLM prompt and completion IDs.
Replay forwards those prompt IDs directly, without generating, decoding or
re-tokenizing a response. Transformers 5.26.0 and the separate replay dependencies
are pinned in `requirements-deepswe-qwen4-replay.txt`.
Linux setup uses the complete hash-locked closure in
`requirements-deepswe-qwen4-replay-linux.txt`, including CUDA dependencies.

The main checkpoint remains turn 5 `pre_gen`, compared with turns 1 and 10.
The optional [TRAIN layer and token-pooling comparison](deepswe-representation-comparison.md)
packages the existing checkpoint prompts on CPU and preserves the frozen task folds.
At zero-based decoder block 32, Qwen4 has four 2,048-dimensional residual streams.
The feature keeps the raw concatenated block output, width 8,192. It does not
average streams or apply the final output mixer. The feature manifest records this
representation and FP8 identity. BF16 checkpoints, silent dequantization, CPU weight
offload and incompatible tokenizer/replay identities are rejected.

The current experiment uses [40 TRAIN tasks with task-level cross-validation and
20 TEST tasks](deepswe-training-cv.md), reusing the original ten TRAIN traces plus
30 additional TRAIN tasks. The old 10/40 plan remains a historical artifact.
Natural-completion-only probe labels are retained. Context/output/time cutoffs remain reported separately. Turn 5
TRAIN coverage is checked before loading replay weights. TEST collection still
requires the frozen TRAIN probe. Interrupted tasks retain their original splits.

## Local preparation, without a GPU

Create a separate environment. The CPU flag is for software checks, never an FP8
model fallback. This installs packages and does not download model weights.

```bash
bash scripts/setup_deepswe_qwen4_replay.sh --allow-cpu-test \
  --venv /tmp/deepswe-qwen4-replay
PY=/tmp/deepswe-qwen4-replay/bin/python
$PY scripts/stage_deepswe_qwen4.py --cache_dir .cache/qwen4
QWEN4_SNAPSHOT=.cache/qwen4/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c
```

Staging downloads only verified tokenizer/loader files and the shard index by
default. `--with_weights` is the explicit opt-in for the roughly 60 GB checkpoint.
Use an existing saved-prompt array with `saved_turn` and structured `request`
fields. Prefer saved checkpoint prompts from the excluded calibration task at
turns 1, 5 and 10. These diagnostic prompts are not collected Qwen4 outcomes.

```bash
$PY scripts/check_deepswe_qwen4.py prepare --inputs /path/saved-checkpoints.json \
  --snapshot "$QWEN4_SNAPSHOT" --output /tmp/qwen4-prompts.json
$PY scripts/check_deepswe_qwen4.py local --prompts /tmp/qwen4-prompts.json \
  --snapshot "$QWEN4_SNAPSHOT" --output /tmp/qwen4-local-checks
QWEN4_TEST_SNAPSHOT="$QWEN4_SNAPSHOT" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  $PY -m unittest discover -s tests -p 'test_deepswe*.py'
```

The local command verifies saved IDs and renders 128K, 256K, 512K and 1M-token
boundary prompts using the official tokenizer. CPU tests run a tiny random Qwen4
model with real PLE, MoE, QSA and residual streams, comparing extraction with an
independent full forward pass. They do not establish FP8 GPU capacity or quality.
The reference tokenizer is imported only after verifying its upstream bytes.
This avoids AutoTokenizer's static scan incorrectly requiring optional XGrammar
for CPU-only tokenization.
Run the existing native-runtime tests separately in the environment created by
`scripts/setup_deepswe.sh`; its Transformers/native package pins intentionally
differ from this Qwen4 replay environment. Qwen4 model checks skip in that older
environment and must pass in the new one.

## Later one-H200 serving and capacity check

No script creates or rents a pod. The launcher prints its command unless explicitly
given `--serve`, an existing pod ID, and the matching `RUNPOD_POD_ID`. The authorized
pod must use the digest-pinned image from the release manifest, which includes the
new Qwen4 support absent from the old vLLM 0.23 environment. Configure a sufficiently
recent CUDA 13.2-compatible driver. Stage weights before running the diagnostic.
The official serving image uses Python 3.14. Use a separate Python 3.12 interpreter
for the pinned native and replay environments; do not install their dependencies
over the serving image's packages.
Call `python3` inside that image; it does not provide a `python` alias. The launcher
enables the authenticated render endpoint on localhost and uses the Qwen4 indexer's
required `bf16` spelling for its BF16 cache.

```bash
python3 scripts/stage_deepswe_qwen4.py --cache_dir /workspace/hub --with_weights
QWEN4_SNAPSHOT=/workspace/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c
python3 scripts/serve_deepswe_qwen4.py --snapshot "$QWEN4_SNAPSHOT"
# Set DEEPSWE_MODEL_API_KEY privately. Execute only after compute is authorized:
python3 scripts/serve_deepswe_qwen4.py --snapshot "$QWEN4_SNAPSHOT" \
  --serve --expected_runpod_pod_id "$AUTHORIZED_QWEN4_POD"
```

The serving profile uses one visible H200, one sequence, chunked prefill, an
explicit 1,048,576 context limit, FP8 weights and BF16 attention/indexer caches.
BF16 caches are intentional: the initial replay comparison avoids adding the
official recipe's NVFP4 KV/FP8 indexer quantization as another numerical difference.
N-gram CPU offload and MTP are disabled. Their performance can be investigated
after the basic path passes GPU validation. The launcher records the exact runtime
version/build in `artifacts/deepswe/qwen4-runtime.json`; the client requires that
manifest and the server version to agree. Preserve/copy it with the rollout files.

```bash
python3 scripts/check_deepswe_qwen4.py capacity --prompts /path/qwen4-prompts.json \
  --output /workspace/qwen4-capacity --native_python /workspace/deepswe-native/bin/python \
  --expected_runpod_pod_id "$AUTHORIZED_QWEN4_POD"
```

This generates saved-prompt diagnostic responses, tests both EOS IDs, and exercises
each context boundary with a 256-token decode tail. It never executes an agent tool
or runs a benchmark task. The Mini interpreter parses a naturally emitted tool call
and supplies an inert observation. Stop the serving process to free the GPU before loading
the separate replay environment. Set `HF_HUB_CACHE=/workspace/hub` for replay and
set the authorized pod ID in the replay config. Then replay the saved early prompts:

```bash
/workspace/qwen4-replay/bin/python scripts/check_deepswe_qwen4.py replay \
  --prompts /path/qwen4-prompts.json --receipts /workspace/qwen4-capacity \
  --output /workspace/qwen4-smoke-replay \
  --expected_runpod_pod_id "$AUTHORIZED_QWEN4_POD"
```

Exact tokens and a shared checkpoint do not imply bitwise equality between vLLM
and Transformers kernels. Real FP8 loading, cache/backend compatibility, feature
finiteness, throughput and memory remain GPU gates. The Transformers QSA reference
path can allocate dense masks; serving 1M tokens does not establish that replaying
a 1M-token prompt is affordable. Production replay targets only the early saved
checkpoint prompts. The GPU diagnostics deliberately keep serving capacity and
early-prompt replay results separate.

## Collection after those gates pass

The configured completion allowance is the context limit minus the exact rendered
prompt length on each request. There is no fixed 16K response reservation and no
history compaction. The streamed prompt IDs must match the budget render.

```bash
python scripts/lock_deepswe_images.py \
  --plan configs/deepswe/plan.experiment.vllm.10-40.json \
  --deepswe_dir external/deepswe/deep-swe --partition train --pull \
  --output /path/images.train.lock.json
python scripts/collect_deepswe.py \
  --plan configs/deepswe/plan.experiment.vllm.10-40.json \
  --config configs/deepswe/collection.experiment.qwen4_fp8.vllm.json \
  --images /path/images.train.lock.json --partition train --output_dir /path/qwen4-rollouts-train
python scripts/replay_deepswe_activations.py --rollouts /path/qwen4-rollouts-train \
  --check_train_coverage
/workspace/qwen4-replay/bin/python scripts/replay_deepswe_activations.py \
  --rollouts /path/qwen4-rollouts-train --service_config configs/deepswe/replay.qwen4_fp8.json \
  --output_dir /path/qwen4-features-train
python scripts/probe_deepswe.py --plan configs/deepswe/plan.experiment.vllm.10-40.json \
  --data_dir /path/qwen4-features-train --output_dir /path/qwen4-probe \
  --layer 32 --anchor pre_gen --checkpoints 1 5 10
```

Use the existing TEST collection command with `--partition test --probe_dir
/path/qwen4-probe`, then replay its saved IDs. Use `--resume` with the same plan,
config, runtime manifest and output directories to retain incomplete assignments.
Partition image locks retain the full frozen plan identity while fetching/building
only that partition's environments. A TRAIN-only lock cannot be used for TEST.
