# DeepSWE: frozen tasks and live failure forecasts

For the official Qwen4 FP8 checkpoint, remaining-context output allowances, and
exact-token replay at turns 1/5/10, see [the Qwen4 profile](deepswe-qwen4.md).

This integration preserves the native DeepSWE task IDs, mini-swe-agent acting loop, Pier environments, and held-out verifier. The catalog contains 113 tasks from 91 repositories. Its one-based task numbers are stable; `catalog.json` and `release.json` bind the task contents and the full upstream source trees. The pinned revisions are DeepSWE `0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea`, Pier `b26211ed2bbee6d145f6b8c5b80e39f18b296f08`, and mini-swe-agent `04d809ceab9df28f9adaed044884180159172930`.

There is one acting model and no user simulator. The example uses `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, a 32,768-token context, and at most 4,096 generated tokens per assistant response. Reserving that completion allowance leaves **28,672 prompt tokens**, including the rendered system instruction, conversation, tools, and tool results. Layer 32 and `pre_gen`/`post_gen` states are extracted from the assistant only. This context is an engineering default; it is not evidence that trajectories can reach 75 or 100 responses. These settings do not claim to reproduce a published model budget. Exact token-state extraction includes an additional full-context forward pass after generation.

The examples below prepare and run work only when invoked manually. CPU fixture tests and pinned source checks alone do not establish real Docker readiness; the reference/empty-patch preflight must pass on the intended backend. GPU/horizon calibration remains pending until a separately authorized pilot. No command below provisions a pod or stops cloud billing. Previous spending approvals apply only to their original runs; these templates do not authorize any future paid calibration or the 100-task experiment.

## Prepare the two environments

Use an existing Linux Docker daemon capable of running **linux/amd64** images, including an explicitly selected local VM backend. Images are resolved and built in a later, explicit step. Install `git`, `uv`, and Python 3.12 on the controller. The orchestration environment is isolated from the inference environment so native LiteLLM dependencies cannot replace the service's pinned packages.

For model-free Docker preflight, install only the native CPU runtime first. No CUDA, model weights, service keys, or RunPod setup is needed:

```bash
bash scripts/setup_deepswe.sh --python python3.12 \
  --venv .venv-deepswe-cpu --sources_dir external/deepswe
PY="$PWD/.venv-deepswe-cpu/bin/python"
SOURCES="$PWD/external/deepswe"
RUN_ROOT=/private/tmp/deepswe-local-validation
mkdir -p "$RUN_ROOT/plans" "$RUN_ROOT/images"
```

When Docker runs in a local VM, keep the entire preflight output under a path that the VM can bind-mount. Pass the intended `DOCKER_HOST` explicitly and unset conflicting `DOCKER_CONTEXT` rather than changing the global context. The tool reports actual daemon CPU/RAM and refuses to lower native resource declarations to fit an undersized backend. These checks concern grading correctness; emulation or a small local VM does not establish production performance.

For production inference, manually verify the RunPod pod and the **Forecasting Long-Horizon Agents** account first. Start from an existing Python 3.12 interpreter providing PyTorch `2.8.0+cu128` / CUDA 12.8. The inference setup reuses this installation and does not install CUDA/NCCL packages or download model weights. Set the interpreter path for the host:

```bash
TORCH_PYTHON=/path/to/existing/python3.12
bash scripts/setup_bizagent_inference.sh --reuse-torch \
  --python "$TORCH_PYTHON" --venv .venv-deepswe-inference

bash scripts/setup_deepswe.sh --python python3.12 \
  --venv .venv-deepswe --sources_dir external/deepswe \
  --ml_python "$PWD/.venv-deepswe-inference/bin/python"

PY="$PWD/.venv-deepswe/bin/python"
SOURCES="$PWD/external/deepswe"
RUN_ROOT=/workspace/deepswe-experiment
mkdir -p "$RUN_ROOT/plans" "$RUN_ROOT/images"
```

`--ml_python` supplies the existing Torch package to the CPU orchestration/probe environment and installs its separately pinned non-Torch dependencies. It does not start GPU inference. Keep the provider environment at the recorded package versions for the entire experiment. Source paths are passed explicitly below because the setup stores the three checkouts under `external/deepswe/`.

The `--ml_python` option supplies Torch for activation storage, probe fitting, and the full offline test suite. It can reuse a CPU Torch interpreter for local tests. The model-free reference/empty-patch preflight uses the native runtime and does not require this option. Inference setup and the RunPod deployment config can wait until that preflight passes.

The Qwen service uses the existing authenticated activation protocol. Supply two private keys through the environment; each must contain at least 16 characters. Use the same key environment variables in the controller's shell. Keep their values outside JSON files, logs, archives, and source control.

Leave the service stopped until the CPU reference/empty-patch preflight below passes. Loading this pinned 27B model downloads substantial weights and requires an adequately sized CUDA GPU; these commands do not establish that a particular GPU can hold the model and full context. The collector rejects CPU fixtures, model/tokenizer revision drift, mismatched extraction settings, and unauthenticated endpoints. For a controller on another host, use an authenticated loopback tunnel or configure HTTPS in a copied collection config. Never expose an unauthenticated public port. Stop owned processes and paid resources manually when finished.

Context and completion budgets can be changed in local copies before a new run. Set the service's `context_limit` and the collection config's `model.expected_context_limit` to the same value; the collector checks the authenticated service identity against that expectation. Set `model.max_tokens` to the intended response allowance, no greater than the service's `max_new_tokens`, and keep both below the context limit. The prompt allowance is `context_limit - model.max_tokens`. A larger context needs support in the pinned model configuration plus measured GPU memory and latency at that length. Restart the service with the new config, rerun preflight, and use a new collection output; exact resume rejects these changes. Do not silently shorten prompts or enlarge context to rescue held-out trajectories.

The separate [262k preparation and staged capacity guide](deepswe-capacity.md) adds new configs without changing these defaults or the saved task split. Its one-token synthetic checks do not validate full-decode latency or benchmark horizon.

Before launching task workers, collection records this identity check as `context_capacity` in `run_config.json` and `collection_status.json`. Completed episodes report their observed maximum prompt/completion lengths separately. `gpu_horizon_validation=pending` records that hardware capacity still needs measurement. Outcome treatment follows the policy saved before collection.

## Save calibration and the main experiment before collection

Calibration has no probe TRAIN/TEST assignment. Use its tasks to choose budgets and inspect protocol, actions, features, and verifier behavior. Exclude these identities from the main experiment explicitly:

```bash
"$PY" scripts/prepare_deepswe.py --mode calibration --task_numbers 1 2 3 \
  --output "$RUN_ROOT/plans/calibration.json"

"$PY" scripts/prepare_deepswe.py --num_tasks 100 \
  --selection_seed 42 --split_seed 17 --train_tasks 20 --eval_tasks 80 \
  --split_by repository --exclude_calibration "$RUN_ROOT/plans/calibration.json" \
  --output "$RUN_ROOT/plans/experiment.json"
```

This exact selection is feasible: 20 TRAIN tasks and 80 held-out TEST tasks have disjoint repository groups, and tasks 1, 2, and 3 are excluded. Selection and split seeds are independent. Other requested repository counts may be infeasible; preparation fails rather than changing the counts or sharing a repository across partitions. The saved plan contains exact IDs, task numbers, memberships, catalog/source provenance, and a self-contained calibration exclusion. TRAIN/TEST here refers to the probe experiment, not upstream training data. Do not select tasks using outcomes or trajectory lengths.

For an optional bounded engineering pilot, create a separate nontrainable plan:

```bash
"$PY" scripts/prepare_deepswe.py --mode pilot --task_numbers 3 \
  --output "$RUN_ROOT/plans/pilot.json"
```

Use `collection.pilot.json` only with that plan. Its 200-response cap is a pilot endpoint. The budgets are deliberately separate:

| Template | Assistant-response cap | Native acting budget | CPU verifier budget | Per-worker wall deadline |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 200 | 5,400 s (90 min) | 1,800 s (30 min) | 7,800 s (130 min) |
| Calibration | None | 10,800 s (180 min) | 1,800 s (30 min) | 18,000 s (300 min) |
| Experiment | None | 10,800 s (180 min) | 1,800 s (30 min) | 18,000 s (300 min) |

The pilot's wall deadline allows 600 seconds beyond the acting and CPU verifier budgets for worker setup, coordination, and cleanup. Deadline interruption and owned-resource cleanup can require shutdown grace. Model serving and billed resources have their own shutdown. The main and calibration templates use the saved command, agent, verifier, wall-clock, context, and generation limits. They now select `native_verifier` as their outcome policy.

### Failure labels

The generic runner uses `benchmark.evaluate()` after its round budget and records `success` as 0 or 1. BigCodeBench and TextCraft implement that verdict through `is_completed`. BizAgent uses its native strict-success verdict and keeps provider/environment/verifier errors missing. Its artificial pilot truncations are excluded from probes.

DeepSWE's `native_verifier` policy follows the binary native-verdict pattern. A valid pristine-verifier reward of 1 gives `success=true`; reward 0 gives `success=false`, including a graded snapshot at a saved acting/context/turn budget. Recovered per-response output truncations retain the final native verdict. `budget_exhausted` and `native_classification` preserve those details for analysis. Failure probability is `1 - P(success)`.

Missing rewards, invalid verification, provider errors, and environment failures retain missing status. Only experiment-mode episodes can train probes. Engineering pilots and excluded calibration tasks retain their assignments. Historical configs selecting `natural_completion_only` continue to exclude censored budget endpoints, with their saved labels and artifacts preserved.

Before authorizing future calibration or expanding to the main experiment, record the following on the fixed, excluded calibration panel:

- **Horizon:** assistant-response counts and the number reaching checkpoints 1, 5, 10, 25, 50, and 75, plus 100 responses if that is the intended horizon. Separate natural completion from context, output, turn, and time limits. Retain short trajectories in coverage; do not choose replacement tasks based on trajectory length.
- **Outcome diversity:** eligible native successes and failures among tasks reaching each intended checkpoint. Both classes are needed for every fitted checkpoint. Censored/infrastructure outcomes are not failures, and a successful engineering pilot does not establish class diversity.
- **Throughput:** measured generation tokens per second, exact-state forward-pass time, artifact transfer time, end-to-end response latency, total acting time, and CPU verifier/cleanup duration. Verify that the acting deadline closes the model stream and measure how long GPU work takes to settle after cancellation; CPU transport tests do not prove CUDA cancellation latency. Use these measurements to assess whether the proposed response horizon fits the acting budget.
- **Memory and storage:** peak GPU memory at the intended rendered prompt length during generation and the extra activation pass, plus CPU RAM, trace/feature disk usage, and Docker image/verifier storage. A short successful request does not validate full-context capacity.
- **Native validity:** real tool execution, committed patch collection, separate held-out verification, exact token/feature alignment, immutable source/image/model identity, and complete owned cleanup. Review the explicit resource/cost bound before any paid run.

Keep settings chosen from this panel fixed before TRAIN/TEST collection. If calibration shows inadequate horizon or class diversity, report it and revise the proposed experiment before accessing held-out outcomes.

## Resolve immutable images, then collect

Upstream image declarations contain mutable tags. Resolve them **before acting** and save the lock. The following commands explicitly pull missing agent images and build isolated verifier images, which can consume substantial disk and time:

```bash
"$PY" scripts/lock_deepswe_images.py --plan "$RUN_ROOT/plans/calibration.json" \
  --deepswe_dir "$SOURCES/deep-swe" --output "$RUN_ROOT/images/calibration.json" --pull

"$PY" scripts/preflight_deepswe.py --plan "$RUN_ROOT/plans/calibration.json" \
  --image_lock "$RUN_ROOT/images/calibration.json" --output "$RUN_ROOT/reference-preflight" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" \
  --mini_dir "$SOURCES/mini-swe-agent"
```

The preflight uses the fixed calibration tasks and the official native Pier Oracle (reference patch) and Nop (empty patch), with a separate held-out verifier. Every reference case must pass and every empty-patch case must fail. Its new output directory retains `preflight.json`, native verifier reports, source/image/patch hashes, and owned-cleanup evidence, including on failure. It requires the locked images to be cached and does not pull/build images, start a daemon, change Docker context, request model inference, or call cloud APIs. A passing CPU preflight establishes these checks for the selected calibration tasks; it does not validate GPU features, model quality, or every task image.

Only after that preflight passes and the acting run is authorized, start the foreground service in its own terminal and wait for its authenticated model identity:

```bash
export DEEPSWE_MODEL_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export DEEPSWE_ARTIFACT_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

python3 - "$RUN_ROOT/service.json" <<'PY'
import json, os, pathlib, sys
config = json.loads(pathlib.Path("configs/deepswe/agent.qwen3_8_27b.service.json").read_text())
pod = os.environ.get("RUNPOD_POD_ID")
if not pod:
    raise SystemExit("Run this on the manually verified RunPod pod")
config["expected_runpod_pod_id"] = pod
with pathlib.Path(sys.argv[1]).open("x") as stream:
    json.dump(config, stream, indent=2)
    stream.write("\n")
PY

CUDA_VISIBLE_DEVICES=0 .venv-deepswe-inference/bin/python \
  scripts/serve_bizagent_model.py --config "$RUN_ROOT/service.json" \
  --artifact_dir "$RUN_ROOT/service-traces" --host 127.0.0.1 --port 8000
```

Then collect the fixed calibration plan from the controller terminal with the same private key environment variables:

```bash
"$PY" scripts/collect_deepswe.py --plan "$RUN_ROOT/plans/calibration.json" \
  --config configs/deepswe/collection.calibration.json \
  --images "$RUN_ROOT/images/calibration.json" --output_dir "$RUN_ROOT/calibration" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" \
  --mini_dir "$SOURCES/mini-swe-agent"
```

Inspect the calibration's native actions, outcome, trace manifests, activation shapes, and `collection_status.json` before proceeding. An agent failure can be valid benchmark data; missing native actions, unavailable images, invalid features, or an unexecuted verifier do not demonstrate a working end-to-end pilot. Calibration alone cannot establish that all 100 tasks will run or that both outcome classes will occur.

The image lock records immutable agent repository digests and local image IDs, a full base-commit resolution, hidden-verifier build inputs, and immutable verifier IDs. The lock step requires linux/amd64 images and verifies the actual checked-out commit. It does not inject held-out tests into the acting image. The verifier's private build context contains the native hidden tests and uses the pinned agent base. Retain its local images on the Docker host; an image lock is not an image export.

After finalizing settings using calibration, lock and run the frozen main TRAIN partition:

```bash
"$PY" scripts/lock_deepswe_images.py --plan "$RUN_ROOT/plans/experiment.json" \
  --deepswe_dir "$SOURCES/deep-swe" --output "$RUN_ROOT/images/experiment.json" --pull

"$PY" scripts/collect_deepswe.py --plan "$RUN_ROOT/plans/experiment.json" \
  --config configs/deepswe/collection.experiment.json \
  --images "$RUN_ROOT/images/experiment.json" --partition train \
  --output_dir "$RUN_ROOT/train" --deepswe_dir "$SOURCES/deep-swe" \
  --pier_dir "$SOURCES/pier" --mini_dir "$SOURCES/mini-swe-agent"
```

For the optional pilot, lock `plans/pilot.json` into a new image-lock path, then use it with `collection.pilot.json`, `--partition all`, and a new output directory. Every image lock is bound to its plan.

The saved 128k task 3 pilot repeated the same completion on responses 20–76. Verify the saved turn-20 input offline before comparing seeds:

```bash
PILOT_ROOT=artifacts/deepswe/pilot-20261109-task3-128k
"$PY" scripts/replay_deepswe_seed.py --pilot_dir "$PILOT_ROOT"
```

With an authorized, authenticated service matching the original 128k pilot, add `--output_dir "$RUN_ROOT/seed-replay"` to run the four requests. Pass `--config` if the service uses a different endpoint. The replay checks the original rendered prompt tokens, holds the generation settings fixed, and starts with the seed-0 control. If that control differs, the replay stops and records the mismatch. Review the resulting traces for valid actions that advance the task. The replay has a 15-minute wall limit and saves diagnostics outside benchmark collections.

If the replay supports trying a full calibration, use `configs/deepswe/collection.pilot.128k.seeded.json` with the saved pilot plan and image lock and a fresh output directory. `per_response_v1` derives the request seed from the base seed, task ID, rollout index, and one-based assistant response index. A provider retry for the same response receives the same seed. Configs without `seed_schedule` use the existing per-rollout seed. Each episode logs repeated pairs in `command_repetitions.jsonl` using a hash of the command, working directory, and result. The log references zero-based indices in `model_calls.jsonl`.

Place the collection output on a host path shared with the Docker daemon. The controller reads verifier rewards through bind mounts. Both collection (including resume) and reference/empty preflight now round-trip a sentinel in the actual output directory using a cached, locked image before contacting the model. The check disables container networking and image pulls, verifies writes in both directions, and removes only its owned container and scratch files. Collection retains `docker_mount_preflight.json`; reference/empty preflight includes the mount receipt in `preflight.json`. A local filesystem storage check alone cannot establish Docker mount visibility. For the existing `deepswe-validation` Colima profile, the shared writable path is `/private/tmp/deepswe-local-validation`.

### Optimized 128k collection

The optimized service/collection pair is `agent.qwen3_8_27b.128k.optimized.service.json` and `collection.pilot.128k.optimized.json` under `configs/deepswe`. It reserves 8,192 response tokens inside a 131,072-token context, leaving 122,880 prompt tokens. Prepare the service copy with the verified pod ID using the service-config procedure above.

The optimized controller expects a private SSH forward from localhost port 18002 to the service's localhost port 8000. Set `model.base_url` in a saved local config when using a different verified tunnel.

Before any rental, stage and hash-check the pinned Linux/Python 3.12 artifacts on a CPU host with `packaging` installed:

```bash
python scripts/stage_bizagent_inference.py --output_dir "$RUN_ROOT/inference-wheelhouse"
```

This downloads packages from official PyPI plus the hash-pinned official causal-conv1d CUDA 12 / Torch 2.8 / CPython 3.12 wheel, verifies file hashes and dependency closure (including CUDA extras) for Linux x86_64, and saves `dependency-preflight.json`. It does not install anything or fetch model weights. Copy that directory with the source bundle. The provider must still supply Torch 2.8.0+cu128 with CXX11 ABI enabled and Triton 3.4.0. FLA is pinned to 0.5.0, which passed the CUDA/reference checks on that runtime; FLA 0.6 imports newer Gluon APIs absent from Triton 3.4. The official convolution wheel is saved under its internal public version filename without changing its hash, avoiding pip's upstream filename/metadata mismatch. Setup rechecks staged hashes and pins, rejects an incompatible provider ABI, and installs the convolution wheel without source compilation when `--wheelhouse` is supplied. Staging does not prove CUDA compatibility. Omitting `--wheelhouse` retains the original upstream-wheel/source-build installation path.

Install the inference environment with the optional accelerated profile on the existing CUDA runtime:

```bash
bash scripts/setup_bizagent_inference.sh --reuse-torch --accelerated \
  --wheelhouse "$RUN_ROOT/inference-wheelhouse" \
  --python /usr/bin/python3 --venv "$RUN_ROOT/inference"

"$RUN_ROOT/inference/bin/python" scripts/serve_bizagent_model.py \
  --config "$RUN_ROOT/service.optimized.json" --artifact_dir "$RUN_ROOT/service-traces"

"$PY" scripts/collect_deepswe.py --plan "$RUN_ROOT/plans/pilot.json" \
  --config configs/deepswe/collection.pilot.128k.optimized.json \
  --images "$RUN_ROOT/images/pilot.json" --output_dir "$RUN_ROOT/optimized-pilot" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" \
  --mini_dir "$SOURCES/mini-swe-agent"
```

The optional dependency file pins FLA, its kernel package, causal convolution, and their additional dependencies. Setup retains the provider's Torch/Triton and verifies all four hybrid functions actually dispatch to accelerated implementations. The optimized service also checks dispatch before loading model weights. Kernel versions and backend identity enter model/extractor provenance.

`activation_capture=checkpoints` extracts only the saved `checkpoints`. Every response still has its complete request, response, token IDs, hashes, seed, and event record. Completion records name the captured turns, and probe loading verifies exact coverage at those turns. Early completions can have zero feature rows. Configs omitting this option retain capture on every turn.

Extraction stops after the highest selected intermediate layer. Selecting layer 32 of 64 executes layers 0–32, with the final-layer normalization retained whenever that layer is selected. Local random dense/hybrid tests compare the resulting vectors with full-forward reference states. Actual GPU speed, kernel compatibility, long-context memory, and 8,192-token decoding latency still require a short measured service check before expanded collection.

## vLLM rollout and exact-token replay

The vLLM experiment uses the frozen task-disjoint plan in `configs/deepswe/plan.experiment.vllm.10-40.json`. It assigns 10 tasks to TRAIN and 40 to TEST using the existing selection and split seeds of 42 and excludes the established calibration panel (tasks 1–3). Use the saved plan and its image lock across collection, resume, replay, and scoring.

### Saved-prompt GPU smoke

Set up the serving runtime on Linux x86-64 with Python 3.12. The hash-locked serving packages include the pinned vLLM 0.23.0 build 2 wheel. The compiler lives in a second environment with Ninja and matching CUDA 13.0 compiler, code generator, headers, and runtime libraries. This keeps FlashInfer's build tools compatible while satisfying the serving packages' own CUDA dependencies.

```bash
bash scripts/setup_deepswe_vllm.sh --python python3.12 --venv "$RUN_ROOT/vllm"
VLLM_PY="$RUN_ROOT/vllm/vllm-python"
```

Setup compiles and links a tiny kernel on CPU, checks package dependencies, and writes `runtime_preflight.json`. Use `--check-only` with the same environment to repeat those checks. The generated interpreter wrapper supplies the compiler and linker paths. Actual GPU initialization and inference require the saved-prompt smoke.

Stage the pinned Qwen snapshot in the Hugging Face cache and the optimized Transformers replay environment on the same host. The smoke verifies each shard against its Hub SHA-256 in both the repository-local and shared blob cache layouts. Copy `artifacts/deepswe/gpu-smoke-20261110/smoke-inputs.json` separately from the source bundle. The smoke uses the optimized service config with the verified replay pod ID and requires the native CPU interpreter for Mini's tool parser.

```bash
"$REPLAY_PY" scripts/smoke_deepswe_vllm.py --inputs "$SAVED_PROMPTS" \
  --vllm_python "$VLLM_PY" --native_python "$PY" --snapshot "$SNAPSHOT" \
  --service_config "$RUN_ROOT/service.optimized.json" --output "$RUN_ROOT/vllm-smoke"
```

Use `--validate_inputs` with only the saved prompt file to check the archived inputs on CPU. The GPU command runs the private server, checks exact rendered and streamed token IDs and both EOS events, and passes parsed tool calls through Mini with inert observations. Only then does it try the full 16,384-token decode at the 114,688-token prompt boundary. The command stops its vLLM process before loading Transformers. Its report saves terminal stream choices, prefix-cache use, exact-token replay checks, and same-host timing with local receipt write/read and replay included. Startup and shutdown time are recorded separately. Set `--min_speedup` to the required speedup before running. These prompts run outside the split, execute no generated commands, and produce no benchmark grades.

### Collect and freeze TRAIN before TEST

For a future authorized GPU run, install vLLM 0.23.0 in its own CUDA environment. Start it on a loopback endpoint with the exact Hub snapshot path returned by `hf download`. Use a private `DEEPSWE_MODEL_API_KEY` shared with the controller and forward the server's port 8000 to controller port 18002 if the machines differ. These commands use the [vLLM 0.23.0 serving options](https://docs.vllm.ai/en/v0.23.0/cli/serve/).

```bash
MODEL=Qwen/Qwen3.8-27B
REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0
SNAPSHOT="$HF_HUB_CACHE/models--Qwen--Qwen3.8-27B/snapshots/$REV"
test -s "$SNAPSHOT/config.json"
VLLM_API_KEY="$DEEPSWE_MODEL_API_KEY" "$VLLM_PY" -m vllm.entrypoints.openai.api_server --model "$SNAPSHOT" \
  --served-model-name "$MODEL" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 131072 \
  --generation-config vllm --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

The collector checks the release, snapshot path, context limit, and authenticated model name. The collection profile pins both Qwen end-of-sequence IDs, `248046` and `248044`, in each request. That preserves the checkpoint's stop policy when `--generation-config vllm` skips its generation config. Each request streams the exact prompt and generated token IDs. The collector verifies final usage against both arrays, includes the parsed native tool calls and seed in the committed trace, and records the request-start event before dispatch. The existing native verifier supplies success labels. Actual vLLM startup, both stop events, Qwen tool-call compatibility, cache hits, and GPU cost still require a saved-prompt GPU smoke test.

The rollout profile reserves 16,384 output tokens per response inside the 131,072-token context, leaving 114,688 tokens for the rendered prompt. This is a per-request window containing the current task's conversation. Total tokens processed across a task's requests can exceed that window. The pinned model declares `max_position_embeddings=262144`. Serving at 131,072 uses a smaller configured window. The November 22 practice run's rejected turn 180 rendered to 114,820 prompt tokens. With the 16,384-token output reservation it requested 131,204 tokens, exceeding the server window by 132. The preceding accepted turn's CPU render matches its saved vLLM token IDs exactly.

Each task creates a fresh native agent, message list, and isolated acting environment. The loaded model weights and server may be reused. Prefix-cache reuse operates on the explicit prompt and supplies no previous task messages.

The current probe label policy requires a natural mini-swe-agent submission and a valid final verifier result. Any response that reports a length stop or uses the entire output allowance is excluded, including when a later turn submits a patch. The collector also records acting timeouts, context or turn limits, and protocol stops as separate cutoff reasons. Its status report lists unpublished cutoff attempts separately, including worker and verifier timeouts. Replay skips cutoff episodes. The frozen TRAIN manifest and TEST metrics include separate cutoff counts and reasons for published rollouts. Retry or failure records keep their original task assignments.

```bash
PLAN=configs/deepswe/plan.experiment.vllm.10-40.json
CONFIG=configs/deepswe/collection.experiment.vllm.json
IMAGES="$RUN_ROOT/images/vllm-experiment.json"

# Create the image lock on the controller before paid GPU time.
"$PY" scripts/lock_deepswe_images.py --plan "$PLAN" \
  --deepswe_dir "$SOURCES/deep-swe" --output "$IMAGES" --pull

"$PY" scripts/collect_deepswe.py --plan "$PLAN" --config "$CONFIG" --images "$IMAGES" \
  --partition train --output_dir "$RUN_ROOT/vllm-train" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" --mini_dir "$SOURCES/mini-swe-agent"
```

After TRAIN collection, check class coverage from the committed rollout directory before GPU replay or TEST collection.

```bash
"$PY" scripts/replay_deepswe_activations.py --rollouts "$RUN_ROOT/vllm-train" --check_train_coverage
```

The CPU check counts naturally completed successes and failures that reached turns 5 and 10. It reports early completions, committed cutoffs, and missing rollout IDs separately. The exploratory floor is three distinct TRAIN tasks per class. If turn 5 falls short, stop before TEST and keep the missing rollout IDs for resume. If only turn 10 falls short, freeze the turn 1 and 5 probes and report the insufficient turn 10 coverage. A verifier command-launch failure retains the raw native grade in attempt evidence and makes the result ineligible. Ordinary native test failures remain eligible when they meet the natural completion policy.

Move or copy the committed rollout directory to the replay host. For replay, free the GPUs used by vLLM and use the separate optimized Transformers environment with the `--with-deepswe-replay` option. Stage its complete wheelhouse on CPU first.

```bash
python scripts/stage_bizagent_inference.py --deepswe-replay --output_dir "$RUN_ROOT/replay-wheelhouse"
bash scripts/setup_bizagent_inference.sh --reuse-torch --accelerated --with-deepswe-replay \
  --python "$TORCH_PYTHON" --venv "$RUN_ROOT/replay-env" --wheelhouse "$RUN_ROOT/replay-wheelhouse"
REPLAY_PY="$RUN_ROOT/replay-env/bin/python"
```

The replay option installs the collection loader and shard writer dependencies while retaining the inference environment's Transformers 5.22.2. Use the optimized 128k service config copy with the verified replay pod ID. Replay loads the same pinned weights, extracts layer 32 `pre_gen` from the exact prompt IDs at turns 1, 5, and 10 when reached, and writes a separate feature collection. A rollout or replay interrupted partway through can resume with its original arguments plus `--resume`.

```bash
"$REPLAY_PY" scripts/replay_deepswe_activations.py --rollouts "$RUN_ROOT/vllm-train" \
  --service_config "$RUN_ROOT/service.optimized.json" --output_dir "$RUN_ROOT/replay-train"

"$PY" scripts/probe_deepswe.py --plan "$PLAN" --data_dir "$RUN_ROOT/replay-train" \
  --output_dir "$RUN_ROOT/vllm-probe" --layer 32 --anchor pre_gen --checkpoints 1 5 10
```

Start TEST only after freezing the probe. The TEST collector and scorer require that exact probe and matching TRAIN protocol, including model settings, seeds, acting budgets, and image lock. TEST collection saves tokens for offline replay.

```bash
"$PY" scripts/collect_deepswe.py --plan "$PLAN" --config "$CONFIG" --images "$IMAGES" \
  --partition test --probe_dir "$RUN_ROOT/vllm-probe" --output_dir "$RUN_ROOT/vllm-test" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" --mini_dir "$SOURCES/mini-swe-agent"

"$REPLAY_PY" scripts/replay_deepswe_activations.py --rollouts "$RUN_ROOT/vllm-test" \
  --service_config "$RUN_ROOT/service.optimized.json" --output_dir "$RUN_ROOT/replay-test"

"$PY" scripts/predict_deepswe.py retrospective --probe "$RUN_ROOT/vllm-probe" \
  --data_dir "$RUN_ROOT/replay-test" --output_dir "$RUN_ROOT/vllm-result"
```

Copy the replay feature directories back to the CPU probe environment as needed. All fitted probes use the same eligible TRAIN rollouts that reached the latest fitted turn. The primary result compares turns 1 and 5 on the same eligible TEST rollouts with both predictions. The secondary result compares turns 1, 5, and 10 on the subset with all three predictions, when a turn 10 probe can be fitted. Both reports show their matched sample counts, alongside overall coverage for all 40 TEST tasks. The token baseline counts generated tokens through the preceding turn and the elapsed time baseline ends at request dispatch. Score reports describe retrospective prefix prediction from replayed Transformers states.

## Freeze the probe before held-out collection

The training command reads only hash-verified completed TRAIN episodes. At each checkpoint it uses the selected anchor/layer from that assistant response and the eligible native terminal label. A naturally completed task ending before a checkpoint has no feature row at that checkpoint; it is reported rather than padded or replaced.

Legitimate censored or otherwise ineligible TRAIN episodes are excluded with their identities, reasons, and hashes retained in the frozen training manifest. Missing coverage means absent episodes; these exclusions do not change task assignments. Contradictory eligibility flags and invalid binary labels fail validation.

```bash
"$PY" scripts/probe_deepswe.py --plan "$RUN_ROOT/plans/experiment.json" \
  --data_dir "$RUN_ROOT/train" --output_dir "$RUN_ROOT/frozen-probe" \
  --layer 32 --anchor post_gen --checkpoints 1 5 10 25 50 75

"$PY" scripts/collect_deepswe.py --plan "$RUN_ROOT/plans/experiment.json" \
  --config configs/deepswe/collection.experiment.json \
  --images "$RUN_ROOT/images/experiment.json" --partition test \
  --probe_dir "$RUN_ROOT/frozen-probe" --output_dir "$RUN_ROOT/test" \
  --deepswe_dir "$SOURCES/deep-swe" --pier_dir "$SOURCES/pier" \
  --mini_dir "$SOURCES/mini-swe-agent"

"$PY" scripts/predict_deepswe.py score --probe "$RUN_ROOT/frozen-probe" \
  --data_dir "$RUN_ROOT/test" --output_dir "$RUN_ROOT/forecast-score"
```

Each checkpoint needs both eligible terminal classes in TRAIN. If fitting fails because labels lack diversity or too few tasks reach a checkpoint, report that limitation and stop before TEST; do not resample held-out tasks. Frozen probe weights and their manifest bind training inputs, task plan, model/extractor identity, layer, anchor, and checkpoints. Failure probability is `1 - P(success)`.

The frozen manifest also records the TRAIN outcome policy. Collection and evaluation require that same policy for TEST labels. Existing task-weighted TRAIN-prevalence baselines are frozen from TRAIN outcomes and scored alongside the activation probe.

With `--probe_dir`, TEST forecasts are recorded inside the trusted collector at assistant-response counts 1, 5, 10, 25, 50, and 75, before the native verifier starts. Scoring reads those committed `live_pregrade` predictions and later terminal outcomes. Coverage explicitly includes early completions, missing forecasts, censored endpoints, missing outcomes, and ineligible outcomes. `predict_deepswe.py retrospective` is available for later prefix analysis and is labeled retrospective; it does not manufacture live forecasts after grading.

Each checkpoint reports explicit success/failure counts and task/episode coverage. Failure is the positive evaluation class: `p_failure = 1 - p_success`, with a failure decision at probability ≥ 0.5. Probe metrics are compared against an always-fail prediction and a constant probability frozen from eligible TRAIN tasks that reached that checkpoint. TRAIN prevalence gives each task equal weight and divides its weight among its eligible rollouts; TEST outcomes never select the constant or a majority class. The frozen manifest records its labeled TRAIN population and hashes. Probe and baseline metrics use exactly the same scored TEST episodes and equal-task weights. Single-class TEST reports leave ROC-AUC undefined and explicitly state that high accuracy does not establish predictive skill.

## Audit and resume

Native acting containers are network-isolated and contain no model keys or hidden tests. The acting model receives the native instruction and tool results. The grader runs separately against the native collected **committed BASE-to-HEAD patch**; uncommitted working-tree changes are not graded. A successful target requires all native fail-to-pass tests and no pass-to-pass regressions. Verifier infrastructure failures are not negative examples.

Only `episodes/<task_id>/rollout_<k>/completion.json` publishes an episode. Its hash manifest binds native evidence, events, exact-token traces, features, and any live forecasts. Partial attempts remain under `attempts/` and cannot enter probe fitting. Features have shape `[response_anchor_rows, selected_layers, hidden_size]`; every row carries task/rollout/assistant-turn/anchor and trace identity. A completed, censored episode is retained for coverage but is not a probe label.

For a finished main run, verify the requested partition counts as well as artifact hashes:

```bash
"$PY" - "$RUN_ROOT" <<'PY'
import json, pathlib, sys
from src.benchmark.deepswe.collection import completion_records
from src.benchmark.deepswe.plans import load_plan
root = pathlib.Path(sys.argv[1])
plan = load_plan(root / "plans/experiment.json")
for partition, expected in (("train", 20), ("test", 80)):
    output = root / partition
    config = json.loads((output / "run_config.json").read_text())
    records = completion_records(output, plan, config)
    assert len(records) == expected * config["n_rollouts"] > 0
    assert all(row["probe_split"] == partition for row in records)
    print(partition, "completed", len(records), "eligible", sum(row["outcome"]["probe_eligible"] for row in records),
          "censored", sum(row["outcome"]["censored"] for row in records))
PY
```

Read `collection_status.json` and each failed attempt before calling a run complete. Re-run an interrupted collection command with **the exact same arguments plus `--resume`**. Source/config/image/model/extractor/probe drift is rejected. Already committed episodes are preserved; incomplete episodes restart from the beginning, with no mid-episode continuation. TRAIN and TEST use separate output directories and cannot be switched by resume. The collector reports missing original task IDs and never substitutes replacement tasks.

An exclusive output lock is inherited by every worker. A surviving worker retains this lock if its coordinator dies, so a new collector cannot start duplicate work. After all old workers exit, exact resume reconciles unfinished attempts' durable Docker ownership ledgers before launching replacements. Cleanup checks native Compose ownership labels and removes only those projects' containers, networks, and volumes; it preserves images. An unavailable daemon, mismatched ownership, or failed removal leaves cleanup pending and blocks replacement work. The acting command timeout is enforced inside the container; the declared task disk size is not a Docker disk quota.

## Offline checks

After isolated setup, run the focused suite without a daemon, model service, or GPU. Native tests use the pinned mini/Pier loop and grader against temporary committed-patch fixtures with a separate pristine verifier double. They do not validate the real task images or full benchmark solutions.

```bash
DEEPSWE_SOURCE_DIR="$SOURCES/deep-swe" \
DEEPSWE_PIER_DIR="$SOURCES/pier" \
DEEPSWE_MINI_DIR="$SOURCES/mini-swe-agent" \
"$PY" -B -m unittest discover -s tests -p 'test_deepswe_*.py' -v
```

The suite covers stable numbering and exact task/repository partitions, missing and reordered collections, native committed/uncommitted patch grading, exact token/feature admission, cancellation and owned cleanup, strict resume and corruption rejection, and TRAIN → freeze → live forecast → later objective outcome scoring. Real Docker reference/empty-patch checks and production model throughput/memory remain unverified on the current host.

## Build a reviewable offline source bundle

```bash
python3 scripts/bundle_deepswe.py --list
python3 scripts/bundle_deepswe.py --output /tmp/deepswe-bundle.tar.gz
tar -tzf /tmp/deepswe-bundle.tar.gz
```

The deterministic archive contains an explicit allowlist of required collection/probe/service source files, focused offline tests, pinned requirements, public task/source catalogs, these example configs, and this guide. `bundle_manifest.json` inside the archive and the adjacent `.manifest.json` list each included file's SHA-256 and size. Existing output paths are never replaced. The archive excludes credentials, external checkouts, model weights, Docker images, generated plans/image locks, probes, and run artifacts. Create saved plans and resolve images on the intended host using the commands above. Extract into a new directory, review the file list and hashes, and supply private deployment settings locally. Building the bundle performs no installation, inference, Docker, or cloud operation.

### Local readiness and scalar baselines

Run the offline tests with the pinned CPU runtime (and the inference tests separately with its pinned inference runtime):

```bash
"$PY" -B -m unittest discover -s tests -p 'test_deepswe*.py'
"$INFERENCE_PYTHON" -B -m unittest discover -s tests -p 'test_bizagent_inference.py'
bash scripts/setup_bizagent_inference.sh --reuse-torch --allow-cpu-test --check-only --python "$INFERENCE_PYTHON"
```

The reference/empty command above uses an existing local Docker daemon and cached images. Keep its output under the same shared run root intended for collection. It should pass before starting paid compute. No local check establishes accelerated CUDA execution, GPU latency, or long-context/8k decode memory: first check those with a bounded service smoke test on saved prompts, before running another full task.

Every new assistant-response event records its admitted completion-token count and a monotonic timestamp. At each checkpoint the token baseline uses cumulative generated tokens, counting each admitted response once; it does not sum repeated prompt contexts. The time baseline uses seconds from episode start through that exact response, including intervening tool execution and extraction, excluding verifier time and future responses. Neither baseline uses terminal length, final duration, or outcomes as inputs.

`probe_deepswe.py` automatically fits two scalar logistic regressions with the existing LinearProbe estimator and hyperparameters on the same eligible checkpoint TRAIN episodes as the activation probe. The frozen manifest retains their parameters, input statistics and source digests. Live collection records both baseline probabilities alongside the activation forecast; the loader checks the statistics against that exact pregrade journal prefix, and scoring checks probabilities against the frozen parameters. Retrospective analysis recomputes the same prefix statistics and stays labeled retrospective. All metrics use the same scored TEST episodes and equal-task weights as the probe.

Legacy collections without token/time receipts remain usable for activation probes and TRAIN-prevalence baselines. Scalar baselines explicitly report unavailable data and missing TRAIN episode identities; they never substitute terminal statistics or silently train on a smaller population. Both success classes are still required for every fitted checkpoint, now defaulting to turns 1, 5, 10, 25, 50, and 75. Existing saved run configurations and splits remain unchanged; exact resume continues to require their original settings.
