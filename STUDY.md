# Which processor should read a long prompt?

See the [follow-up controls](ISOLATION.md) before interpreting the GPU speedups below. The original 5ceda6d CPU build used a slow scalar matrix helper in flash attention.

This study measures prompt processing and transfer to CPU generation on one Snapdragon X2 Zenbook A16 under Linux. The model is Llama 3.2 1B Instruct Q4_0, SHA-256 `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8`. The [local completion service](SERVICE.md) implements the routing experiment.

## Hexagon with Oryon decode

Each row below uses the same prompt and the same b12973 package in both arms. Times are milliseconds to first nonempty streamed content with the workers already loaded. The accelerator column includes saving and restoring the sequence and evaluating the last prompt token on CPU. Each entry is a single observation. Lower is better.

| Tokens | Task | CPU | HTP0 then CPU | Transfer alone | Speedup |
|---:|---|---:|---:|---:|---:|
| 512 | Code | 316 | 59 | 4 | 5.38x |
| 1024 | Schedule | 688 | 142 | 7 | 4.83x |
| 2048 | Documentation | 1606 | 285 | 13 | 5.64x |
| 4096 | Code | 4070 | 703 | 76 | 5.79x |
| 8192 | Schedule | 13039 | 1942 | 86 | 6.71x |
| 16384 | Documentation | 46308 | 6447 | 217 | 7.18x |

[All twelve pairs](results/study/htp.jsonl) include each of the three tasks at 512, 1024 and 2048 tokens. Across those three tasks the median paired speedups were 5.38x, 5.68x and 7.10x respectively. Each pair used a seeded ordering of backends. These are variations across prompts, not repeated trials of one prompt. At 16384 tokens the faster first response still led into CPU generation at only 22.4 tokens/s.

A [separate repeat test](results/study/repeats.csv) used three additional pairs per fixed prompt. The 512-token code prompt had median first-content times of 348 ms on CPU and 60 ms on Hexagon. The median paired speedup was 5.83x. The 2048-token documentation prompt took 1763 ms and 253 ms respectively, with a median paired speedup of 6.60x. Each of the six pairs passed the requested answer check. All six continuations diverged after the common prefix.

## Answer checks

Every Hexagon pair chose the same first token as the corresponding CPU run. Only two of twelve greedy continuations were byte-identical. The first differing token changes all subsequent input histories. [The comparison script](analyze-study.py) reports mean absolute differences in the probability of the selected token only over the common prefix. This is a partial check of output scores.

Both paths passed eight of twelve simple answer checks. Both returned the expected clamp implementation in all four coding tasks and identified the slot persistence flag in all four documentation tasks. Neither got the four scheduling tasks right. The correct finish is 09:43, after 18 minutes of compilation, 20 minutes on the longer parallel test path and 5 minutes of packaging. The model can continue writing unrelated material after the requested answer. The scorer checks the initial flag or time, or the canonical function body before the closing code fence. It never executes generated code. These checks do not establish equivalence across models or conversations.

## Adreno with Oryon decode

First streamed content in milliseconds on the 5ceda6d host. Each row uses the task in the first table. Both GPU paths include the transfer to CPU. OpenCL uses the patched guard module.

| Tokens | CPU | OpenCL then CPU | Vulkan then CPU |
|---:|---:|---:|---:|
| 512 | 561 | 1005 | 808 |
| 1024 | 1602 | 1971 | 1527 |
| 2048 | 5339 | 4859 | 3084 |
| 4096 | 19582 | 10016 | 6930 |
| 8192 | 72135 | 23096 | 16680 |
| 16384 | 284100 | 63925 | 51372 |

On this sweep OpenCL first beat CPU at 2048 tokens. At 16384 tokens OpenCL was 4.44x faster than CPU and Vulkan was 5.53x faster. Vulkan beat OpenCL on every prompt. All three paths passed four of six answer checks. Both GPU paths matched their CPU control on the first token in every pair, and on the complete text in three of six pairs each. [Request measurements and completions](results/study/stock.jsonl) include prompt token hashes. The [paired table](results/study/pairs.csv) includes all 24 accelerator comparisons across builds.

The largest observed combined worker RSS was 3465 MiB with OpenCL, 2475 MiB with Vulkan and 2447 MiB with Hexagon. The highest CPU sensor reading across the main study was 96.5 °C during the b12973 CPU control. The highest GPU reading was 78.3 °C during an OpenCL request.

## Full vocabulary check

**Hexagon failed the existing accuracy gate.** The [direct state test](handoff.cpp) uses the [same package](results/study/htp-device.txt) for both contexts. It compares full prompt-end logits, copies the sequence state into CPU memory and evaluates one additional token on CPU. Both paths consume the CPU control's chosen token. This isolates one step without letting differences accumulate. It uses an in-memory transfer with a 4096-token context. The service instead restores a file and re-evaluates the prompt's final token.

| Prompt | Prompt-end NMSE | After import NMSE |
|---|---:|---:|
| 64 documentation | 0.006493 | 0.005039 |
| 512 code | 0.006084 | 0.002337 |
| 1024 schedule | 0.002462 | 0.001150 |
| 2048 documentation | 0.004585 | 0.015842 |

The [16 runs](results/study/htp-logits.csv) include four evaluations of each input with identical errors within each group. The legacy gpu_ms column measures HTP0 here. The highest-ranked token matched in all 32 comparisons, yet all 32 exceeded 0.001. NMSE divides the sum of squared logit differences by the sum of squared CPU logits. It is sensitive to a constant shift in logits, so this result alone cannot quantify answer quality. The prompt-end discrepancy was already present before the transfer. The test deliberately returns exit code 1 when the gate fails.

A [CPU-to-CPU control](results/study/control.csv) repeated the same in-memory transfer across two separate CPU contexts. All 32 comparisons had zero error. This rules out drift in that CPU control. It leaves accelerator arithmetic and cross-device state representation to investigate.

## Local service checks

The [integration run](results/study/service.jsonl) tested concurrent clients on a serialized endpoint. A 2256-token request started Hexagon and a 518-token request reused it. Both evaluated one prompt token on CPU after import. Guarded OpenCL also passed with the threshold forced to 512. A simulated subgroup mismatch caused a full 806-token CPU retry. The test checked authorization, malformed requests, an oversized body, separate short requests and cleanup of temporary state. The [unit tests](test_routing.py) cover the context limit and an incomplete restore. The service defaults to guarded OpenCL. Use Hexagon explicitly for experiments.

## OpenCL prompt throughput

On the original X2 module with flash attention, 2048 prompt tokens and no generation, changing the microbatch produced the following [three-sample means](results/study/ub.csv).

| Microbatch | Tokens/s |
|---:|---:|
| 256 | 453.61 |
| 512 | 439.43 |
| 1024 | 488.60 |
| 2048 | 483.24 |

The run order was 1024, 256, 512 and 2048, with other tests between the first two. These were single process starts per setting. The two largest sizes were close. No setting reached 700 tokens/s. Keep the defaults until a longer randomized comparison confirms a benefit.

## OpenCL expert reduction

The optional [fast build](fast-build.sh) substitutes a subgroup sum for the local-memory reduction only when the workgroup contains one subgroup. The module name is an experiment label. It [passed 676 cases with 25 unsupported](results/study/fast-ops.csv), matching coverage of the earlier scalar implementation.

| Model | Placement | pp64 tokens/s | tg16 tokens/s |
|---|---|---:|---:|
| Qwen4 | CPU | 105.10 | 25.76 |
| Qwen4 | Earlier OpenCL | 81.26 | 20.24 |
| Qwen4 | Subgroup sum | 96.70 | 22.42 |
| Cascade | CPU | 97.42 | 37.33 |
| Cascade | Earlier OpenCL | 99.17 | 32.41 |
| Cascade | Subgroup sum | 61.02 | 27.26 |

The [new samples](results/study/fast.csv) use the [earlier placements and controls](FOLLOWUP.md#model-placement-and-timing). Two trials per measurement in different sessions with scheduler logging enabled are insufficient to isolate a kernel speedup. Qwen4 improved over the earlier split, while Cascade regressed. Keep CPU generation for both.

[Scheduler traces](results/study/fast-placement.txt) confirm OpenCL expert execution. The 12-token [Qwen4](results/study/expert-qwen-fast.txt) and [Cascade](results/study/expert-cascade-fast.txt) continuations each matched their earlier CPU reference byte for byte on the geography prompt.

## Where Hexagon ran on the large models

The [final scheduler graphs](results/study/large-placement.txt) show why layer counts alone are misleading. With just one layer both models sent the output projection to HTP0 and left the last routed matmuls on CPU.

| Model | Requested layers | Observed placement |
|---|---:|---|
| Cascade 3 | 2 | HTP0 ran block 51 routed up and down projections and shared matmuls. The last flash attention remained on CPU. |
| Qwen4 | 2 | The model has an extra prediction layer. Block 39 still ran on CPU and the HTP0 model buffer stayed at 428.75 MiB. |
| Qwen4 | 3 | HTP0 ran block 39 flash attention, the routed down projection and shared matmuls. Routed gate and up stayed on CPU. |

These are [single pp32 compatibility runs](results/study/large-htp.csv) from b12973 with mmap, repacking disabled, verbose scheduler logging and a 29 GiB memory limit per process group. The backend list in llama-bench describes available modules. The selected accelerator was HTP0. The large variation between Qwen4 runs makes timing comparisons particularly unreliable. These checks demonstrate limited placement only. They establish neither model-wide acceleration nor accurate large-model generation after transfer.

## Method and limits

- The [prompt builder](study.py) tokenizes pinned llama.cpp source and server documentation and appends a fixed task. Documentation inputs begin near the relevant option. This makes them a straightforward lookup, not a hidden-needle test. The inputs are constructed workloads and contain no private chat history.
- Each worker gets a short warmup. The harness clears both active slots before each pair member. It requests up to 64 greedy tokens, records requested-versus-actual CPU evaluation counts, selected-token log probabilities, worker RSS, and CPU and GPU sensor maxima. Timing excludes tokenization, startup and slot clearing. Prompt-only duration comes from CPU server timing for the control and wall-clock completion of the no-generation request for accelerators. Use the uniformly measured first-content times for comparison.
- The package containing Hexagon is b12973. Mesa OpenCL, Vulkan and their CPU baseline share the 5ceda6d host. The two CPU builds differ substantially. Compare each device only against its own baseline. The scripts compare hashes of input token arrays across builds.
- The CPU worker and the one accelerator under test contribute to summed RSS. This snapshot can count mapped pages twice and omit processor-specific allocations outside the processes. The worker context was 18432 tokens, with CPU affinity 6–17 and 12 threads. Sensors sampled every 0.5 seconds report maxima across CPU and GPU zones during requests. Neither sensor measures NPU temperature directly. No external power meter was available.
- Runs resumed in fresh processes at 8192 tokens after the original scheduling document proved too short. Extra documentation filled the longer inputs. Build activity on cores 0–5 overlapped some runs. The laptop was on AC with no fixed clock or thermal control.

## Reproduction

Use the dependencies and builds in [the follow-up](FOLLOWUP.md). For the large prompts allow several minutes for CPU evaluation. Run the commands sequentially and keep local data under .lab.

```bash
./study.sh "$MODEL" htp-cpu htp >.lab/htp.jsonl
STUDY_REPEAT=1 ./study.sh "$MODEL" htp-cpu htp >.lab/repeats.jsonl
python3 analyze-study.py "$PWD/.lab/repeats.jsonl" >.lab/repeats.csv
./study.sh "$MODEL" cpu vulkan guard >.lab/stock.jsonl
python3 analyze-study.py "$PWD/.lab/htp.jsonl" "$PWD/.lab/stock.jsonl" >.lab/pairs.csv
./htp-logits.sh "$MODEL" cpu-control >.lab/control.csv
# Expected exit 1 on this HTP0 build
./htp-logits.sh "$MODEL" >.lab/htp-logits.csv
./large-htp.sh qwen
./large-htp.sh cascade
./large-htp.sh qwen 2
./large-htp.sh qwen 3
./large-htp.sh cascade 2
python3 large-placement.py .lab/large-htp-{qwen,cascade}*.log
./fast-build.sh
OPS=MUL_MAT_ID ./ops.sh fast
./expert-bench.sh qwen fast
./expert-bench.sh cascade fast
for name in qwen cascade; do
  ./expert-bench.sh "$name" cpu check
  ./expert-bench.sh "$name" fast check
done
for ub in 1024 256 512 2048; do
  ./measure.sh x2 "$MODEL" ".lab/ub$ub" -ub "$ub" -p 2048 -n 0 -r 3 -fa 1
done
python3 -m unittest test_routing
python3 test-service.py "$MODEL"
python3 verify-study.py
```

The last command verifies coverage of all saved pairs and summarizes the accuracy and performance results. The service integration test starts temporary loopback workers, runs two clients, simulates subgroup rejection and shuts down.
