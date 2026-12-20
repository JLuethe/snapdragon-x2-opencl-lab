# Local hybrid completion service

Use the 1B Q4_0 model from the [study](STUDY.md). This is a single-machine experimental endpoint. It supports a plain text prompt and greedy generation. It does not implement chat templates, tool calling, streamed output, or OpenAI API compatibility. Each request starts with empty slots. The HTTP server services concurrent callers sequentially, so a long request can delay the next caller.

**Accuracy warning** — The original Hexagon settings exceeded the [logit error limit](STUDY.md). An [alternate configuration](ISOLATION.md#hexagon-precision) passed the four-prompt repeat. The same alternate settings missed the [16K transfer check](SPRINT.md#hexagon-at-16k-and-32k). Select Hexagon explicitly for experiments. The default is guarded OpenCL. Neither path guarantees CPU-identical text.

## Start

Run from this checkout. Set MODEL to the path to the 1B GGUF.

```bash
./serve.sh "$MODEL" --backend htp --port 8091
```

The wrapper starts a user systemd scope with a 12 GiB memory limit and no additional swap. It binds only to 127.0.0.1 and launches separate authenticated workers on ephemeral loopback ports. The service prints a URL and the path of a private, temporary client key. It does not print the key. Use Ctrl+C to stop the service. Normal shutdown stops workers and removes temporary keys and saved state. A forced kill can leave files under .lab/cache. Keep this directory private. Do not expose the endpoint to the network.

The optional Hexagon path requires the local Snapdragon b12973 package and FastRPC setup referenced in [hexagon-server](hexagon-server). Both the CPU and Hexagon worker use this package. To use the default Mesa path, follow the [host setup](README.md), then run `./guard-build.sh`, `./server-build.sh` and select `--backend guard`. Vulkan uses `./vulkan-build.sh` and `--backend vulkan`. The experimental expert module requires `./lab-build.sh` and `--backend lab`.

## Request

In another terminal, set KEY_FILE to the printed path. This example passes the header through stdin so the key is absent from curl's command-line arguments.

```bash
printf 'Authorization: Bearer %s\n' "$(cat "$KEY_FILE")" | \
  curl --noproxy '*' --fail-with-body -H @- -H 'Content-Type: application/json' \
  http://127.0.0.1:8091/completion -d '{"prompt":"The capital of France is","n_predict":16}'
```

The maximum body size is 256 KiB. The service accepts 1–512 generated tokens, default 64, with an 18,432-token context. Use a small, single-file model that supports that context. The model path is fixed at startup. The server rejects sharded files and files over 4 GiB. Large-model compatibility tests are separate.

## Routing

| Worker | Cold threshold | Resident threshold |
|---|---:|---:|
| Hexagon | 2048 | 512 |
| Hexagon FP16 with CPU attention | 1536 | 512 |
| Guarded OpenCL | 8192 | 2048 |
| Experimental OpenCL | 8192 | 4096 |
| Vulkan | 2048 | 2048 |

Use `./serve.sh "$MODEL" --backend htp-fp16` to request FP16 HMX matrix operations and CPU attention for the accelerator worker. This uses the matched b12973 CPU worker. The service keeps prompts **over 2048 tokens on CPU** in this mode, including after a threshold override. The cap is based on the longest previously passing prompt. The tested lengths do not guarantee accuracy throughout that range. The 1536-token startup threshold is a heuristic between the short and long prompt measurements. The original `htp` mode remains available for unrestricted experiments within the service context.

These thresholds are heuristics from the 1B measurements. Override both with `--threshold N`. Below threshold or above the FP16 cap, CPU handles the request. Otherwise the selected worker processes the prompt, saves slot 0 to a private file and CPU imports it. The service validates the saved and restored lengths and checks that CPU prompt evaluation used one token. On an accelerator or transfer error it drops both workers and retries with a fresh CPU worker. That response reports fallback. The first successful accelerated request keeps both models loaded. For a lower-memory sequential run use [hybrid.sh](hybrid.sh) with `--serial`.

The response includes content, selected route, threshold, prompt and generation counts, transfer time and total request time in milliseconds. Total time includes generation and worker startup, excluding queueing. The [study](STUDY.md) measures first streamed content from the worker separately.

## Verify Hexagon output against the CPU

Run `./serve.sh "$MODEL" --backend htp-verified` for greedy decoding with an independent CPU check.
The same 1,536 cold, 512 warm and 2,048 maximum prompt lengths apply as in `htp-fp16`.
After the CPU generates from the imported cache, it clears the slot and evaluates the entire
prompt again. The service compares generated token IDs, count and text before returning the answer.

* `htp-verified` means both runs matched. The reported CPU prompt count describes the candidate.
* `cpu-reference` returns the fresh CPU answer on disagreement or missing token IDs.
* `fallback` restarts the CPU worker after a transfer or verification error.
* `cpu` skips the accelerator outside the routing window.

The response includes `verification` and total time including the second pass. This mode spends
extra time on verification and does not promise matching logits or a latency improvement.
