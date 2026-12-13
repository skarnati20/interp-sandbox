# DeepSWE run

Collection, exact-token replay and linear-probe code for the DeepSWE experiment
using `Qwen/Qwen4-35B-A3B-FP8`. The final selection has **90 TRAIN tasks** and
**20 held-out TEST tasks**. No TEST rollouts or outcomes are included here.

Dataset: [jd06/DeepSWE-Qwen4-35B-A3B-Replays](https://huggingface.co/datasets/jd06/DeepSWE-Qwen4-35B-A3B-Replays).

## Pipeline

1. Run the native agent through vLLM, saving complete conversations, exact prompt
   and response token IDs, and the native verifier outcome.
2. Replay saved checkpoint prefixes through the same pinned official FP8 checkpoint
   with Transformers. Extract `pre_gen` activations before the checkpoint response;
   no new action or tool execution is needed for replay.
3. Fit standardized L2 logistic probes locally. Keep every representation and rollout
   from a task in its assigned fold; cross-validation trains probes, not the model.

The model/tokenizer revision is `4d35041fcd017a5608bd83bb65388757919d029c`.
The original primary checkpoint is turn 5. Configuration files declare the
turn/block/pooling/regularization comparisons. Raw block outputs retain four
2,048-wide residual streams, concatenated into 8,192 coordinates.

Native submission and verifier success define the labels. Context, output and time
cutoffs remain separately recorded. Matching tokens and model weights does not by
itself prove equality of live vLLM and Transformers activations.

## Contents

- `src/`, `scripts/`, `configs/`, `tests/`, `docs/`, pinned requirements: the
  121-file source snapshot from the native-QSA later-turn replay. The exact
  original file hashes are recorded in `bundle_manifest.json`.
- Final 90/20 and staged 80/20 plans and the saved batch list are added under
  `configs/deepswe/`. Earlier plans/docs are retained for historical context.
- `analysis/`: CPU diagnostic code used for regularization, representation,
  split-sensitivity, label-permutation and independent fitting checks.
- `scripts/fit_published_deepswe.py`: a small adapter that fits the later checkpoint
  procedure directly from the published vectors and saved task folds.

This folder contains code and configuration only. Experiment-result reports,
expected prediction arrays, fitted probe weights, conversations, activations,
deployment credentials and machine-specific operational files are not included.
Generated outputs belong in a separate local artifact directory.

## Fit from the public TRAIN vectors on CPU

Run from this folder, using a separate CPU environment from GPU serving/replay:

```bash
cd "DeepSWE run"
uv venv --python 3.12 .venv-probe
uv pip install --python .venv-probe/bin/python --require-hashes --only-binary :all: \
  -r requirements-deepswe-probe.txt

# Dataset download only; no language-model weights.
.venv-probe/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("jd06/DeepSWE-Qwen4-35B-A3B-Replays", repo_type="dataset"))'
.venv-probe/bin/python scripts/fit_published_deepswe.py \
  --dataset_dir /path/printed/above --output_dir artifacts/published-train-fit
```

The adapter uses only NumPy vectors, task labels and the preserved four TRAIN folds.
It reruns three-fold inner layer/pooling/C selection separately at turns 10/15/20,
then writes a local report and out-of-fold probabilities. It neither starts a rental
nor evaluates the official TEST population.

## Original collection and replay

- Native sources, Docker image locks and collection: [docs/deepswe.md](docs/deepswe.md).
- Pinned official FP8 serving/replay: [docs/deepswe-qwen4.md](docs/deepswe-qwen4.md).
- Task selection, reuse, bounded infrastructure retries and CV: [docs/deepswe-training-cv.md](docs/deepswe-training-cv.md).
- Representation comparisons/capacity gates: [docs/deepswe-representation-comparison.md](docs/deepswe-representation-comparison.md).

Use `configs/deepswe/plan.experiment.qwen4.90-20.cv.json` for the final population.
Collection uses `scripts/collect_deepswe.py` with explicit `--partition train`;
primary replay uses `scripts/replay_deepswe_activations.py`; fitting uses
`scripts/probe_deepswe.py` or `scripts/compare_deepswe_representations.py fit`.
Those original paths require the committed native raw-artifact layout and image
preflights. A filtered public conversation export does not replace native verifier
receipts. GPU configs intentionally require an explicitly verified deployment ID;
these instructions do not authorize or automatically rent compute.

The analysis helpers retain their original local artifact assumptions. Numerical
comparison helpers require their original reference inputs. The public-data adapter
is provided for fitting without those internal reports. A learned final-mixer helper
also expects the pinned model configuration and three small mixing tensors.

The original source snapshot includes an optional experimental QSA query-chunking
implementation; the published later-turn configuration disables it (`0`).
Third-party benchmark material and dependencies retain their upstream licenses.
