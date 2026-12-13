# DeepSWE 262k context: preparation and capacity evidence

This is a separate, **preparation-only** path for a 262,144-token context. No GPU, service, pod, Docker operation, model download, or capacity request has been started by preparing these files. Real capacity, memory, throughput, and benchmark horizon remain unvalidated. A future capacity run and any subsequent paid pilot need their own explicit resource/time/cost authorization; these examples do not extend a previous approval.

The existing 32,768-token configs, saved task plans, calibration exclusion, and 100-task repository split remain unchanged. The new files are:

- `configs/deepswe/agent.qwen3_8_27b.262k.service.json`: assistant-only service, 262,144-token context, 4,096-token maximum response.
- `configs/deepswe/collection.pilot.262k.json`: expects that context and keeps the original pilot bounds: 200 assistant responses, 5,400 seconds acting, 1,800 seconds CPU verification, and a 7,800-second worker deadline.

Both retain `Qwen/Qwen3.8-27B` and tokenizer revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, the `qwen3_5_xml` parser, `enable_thinking=false`, `preserve_thinking=true`, layer 32, and `pre_gen`/`post_gen` extraction. There is no simulator. With the pilot's 4,096-token completion reservation, its effective prompt allowance becomes **258,048 tokens**, including the rendered instruction, conversation, tools, and tool results. The authenticated service must report the expected 262,144-token context; the collector rejects a 32k service paired with this config.

## Required stages

The capacity checker uses synthetic, exactly measured rendered chat prompts and a **one-token** completion allowance. It admits each stage only after checking the exact prompt IDs and the returned token/activation evidence. The intended sequence is:

| Stage | Rendered prompt tokens | Maximum generated tokens | Maximum total tokens | What it checks |
| --- | ---: | ---: | ---: | --- |
| 1 | 32,768 | 1 | 32,769 | Initial long-prompt request |
| 2 | 65,536 | 1 | 65,537 | Larger prompt and activation pass |
| 3 | 131,072 | 1 | 131,073 | Intermediate capacity |
| 4 | 258,048 | 1 | 258,049 | Prompt length available to the 4,096-token pilot budget |
| 5 | 262,143 | 1 | 262,144 | Full configured context boundary |

Stage 4 does **not** execute 4,096 decode steps. Stage 5 reaches the full context boundary with at most one generated token. Even if every stage passes, neither 4,096-token generation latency nor memory during a 4,096-token decode has been measured. Synthetic filler also provides no evidence that an acting benchmark trajectory can sustain 75, 100, or 200 useful responses. The exact-state extraction's additional full-context forward pass is part of these capacity requests and must complete successfully.

## Future invocation after authorization

First complete the CPU reference/empty-patch preflight from [the main guide](deepswe.md) on the fixed excluded calibration tasks. Keep the existing task-3 pilot plan and its image lock; context changes do not require a replacement task, a new split, or modification of the acting/verifier images.

Prepare a local copy of the **new 262k service config**, set its expected RunPod pod ID only after manually verifying the account and pod, and use the same private API/artifact environment-variable names as the original guide. Start that service only within the authorized run. Its model identity, pinned tokenizer, context, and extraction settings must match the new config. Use a new service-artifact directory and new capacity output directory; preserve prior logs and results. A service already started with the 32k config must be stopped and restarted with the new config, rather than relabeled in saved metadata.

The runner accepts the collection config and addresses an already-running authenticated service. This command is provided for review and future manual invocation; it has not been run here:

```bash
CAPACITY_ROOT=/workspace/deepswe-capacity-262k
"$PY" scripts/check_deepswe_capacity.py \
  --config configs/deepswe/collection.pilot.262k.json \
  --output_dir "$CAPACITY_ROOT/capacity" \
  --stages 32768 65536 131072 258048 262143 \
  --stage_timeout_seconds 3600 --wall_clock_seconds 14400 \
  --artifact_timeout_seconds 180
```

`PY` must provide the capacity CLI's HTTP/NumPy dependencies and the **same tokenizer/template implementation as the measured service**. The native DeepSWE CPU environment currently pins Transformers 5.8.0/tokenizers 0.22.2, while the inference environment pins Transformers 5.22.2/tokenizers 0.23.3. Use a matching capacity environment or the existing inference environment with the HTTP client available; do not merge the two environments' site-packages. The loader checks the actual tokenizer and template hashes against authenticated service identity and fails on a mismatch. It never loads model weights.

The runner overrides request `max_tokens` to 1 and temperature to 0.0; the saved pilot config continues to reserve 4,096 tokens for later native acting. The shown limits are a one-hour ceiling per stage and a four-hour ceiling for the checker; they are independent of the pilot's 90-minute acting limit and do not authorize four hours of paid compute. Set stricter limits when required by the separately approved resource bound. Model startup, source/image preparation, and billed-resource shutdown are separate operations. The runner does not provision or stop cloud resources.

An optional `--cache_dir` selects the local Hugging Face tokenizer cache. Prepare the exact pinned tokenizer ahead of the authorized run. Capacity preparation itself must not trigger an unapproved model or tokenizer download. If the cache, service identity, token budget, feature evidence, or any stage is invalid, keep the partial report and diagnose the original failure rather than silently reducing the requested context.

## Interpret and retain the evidence

Read `capacity_report.json` and retain its stage artifacts: exact prompt IDs and hashes, request/response evidence, local timing measurements, and hash-verified trace/feature NPZ data. The report marks its purpose as `capacity_only`. A failed, interrupted, partial, or subset run does not establish the full requested context sequence. Preserve the output from failures; do not overwrite it with a later attempt.

The per-run measured service wrapper writes synchronized generation/extraction times and per-device allocator peaks to its separate `request-metrics.jsonl`; the service API does not expose that file. Archive the wrapper's `service-ready.json`, wrapper source/hash, and metric rows keyed by the capacity report's trace IDs. The checker's client wall times and trace duration cannot replace these GPU measurements. If those separate metrics are unavailable, the report explicitly marks phase/memory telemetry unavailable.

The complete sequence can establish only the checker's `full_context_status`. Its `decode_4096_tokens_status` and `benchmark_horizon_status` remain `not_validated`. Do not treat a successful one-token synthetic request as proof of acceptable latency, full-decode memory, native tool quality, or class diversity.

After separately reviewing capacity, any authorized native pilot must still use **task 3 from the existing excluded pilot plan**, `collection.pilot.262k.json`, and a new output directory. Do not resume a 32k collection under the 262k config. Retain its 200-response/5,400-second acting limits and the original native verifier and cleanup protocol. Report actual response counts, censored context/output/time endpoints, native tool execution, committed-patch verification, token/feature alignment, and complete owned cleanup.

Before any expanded calibration or main experiment, apply the [horizon, outcome-diversity, throughput, and memory checklist](deepswe.md#save-calibration-and-the-main-experiment-before-collection). Both eligible terminal classes are still required at each fitted checkpoint. Capacity success cannot substitute for this evidence, and no held-out task may be replaced based on its outcome or trajectory length.
