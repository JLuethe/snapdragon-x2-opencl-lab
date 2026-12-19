# Where accelerator handoffs diverge on the X2-90

December 19, 2026 · Native Linux 7.3.8-25-omarchy-ssdtest on the Zenbook A16. This study uses the [earlier fixed token histories](results/handoff/README.md), Llama 3.2 1B Instruct Q4_0, a NEON CPU reference for OpenCL and the b12973 package CPU reference for Hexagon. The two prompt lengths and CPU builds differ. Compare each device with its own control.

## State transfer and layer isolation

The first measurable differences in the saved keys and values occur in layer 0 on both accelerators. A CPU import followed by an immediate export of the accelerator state was byte-exact for all four tested variants. That rules out a change to the exported bytes during the tested CPU round trip. It does not distinguish a difference in the original device calculations from a conversion during device export.

The test checks type, row length, metadata and layer boundaries for 16 layers of FP16 keys and values. For each tensor it compares every element with the corresponding CPU cache. The table reports normalized mean squared error (NMSE) for the first and last value tensors. These are cache errors. The output-logit tolerance applies separately.

| Prefill | Layer 0 values | Layer 15 values | CPU continuation steps missing the 0.001 logit limit |
|---|---:|---:|---|
| [OpenCL baseline](results/cache-study/guard-layers.csv) | 8.78e-5 | 2.59e-4 | 1, 2, 5 |
| [OpenCL tile48](results/cache-study/tile48-layers.csv) | 8.8e-05 | 0.000259 | 1, 2, 4 |
| [OpenCL with Q8 activation rounding](results/cache-study/q8match-layers.csv) | 3.99e-8 | 3.88e-4 | 3, 5 |
| [Hexagon FP16 and CPU attention](results/cache-study/htp-layers.csv) | 8.67e-5 | 2.72e-4 | 1, 2, 5 |

The [Q8 diagnostic](patches/q8match.patch) rounds the activation block using a 32-element absolute maximum and a half-precision scale to approximate the CPU's Q8_0 path. On the same OpenCL baseline this reduced the first key error about 517 times and the first value error about 2,200 times. The improvement largely vanished by layer 1. It demonstrates that the operands' precision matters. It does not establish a single cause for the final difference. The [Q8 continuation](results/cache-study/q8match.csv) still switched the preferred token at step 7. Keep this change experimental.

### Controlled replacements

Each trial starts from the accelerator cache, replaces only the indicated tensors with CPU data and replays the same eight CPU tokens. Entries show the number of steps exceeding or equal to 0.001 NMSE. Mixing caches is a diagnostic intervention. It would require computing both versions of the prompt in production.

| Original accelerator | CPU keys | CPU values | CPU layers 0–3 | 4–7 | 8–11 | 12–15 |
|---|---:|---:|---:|---:|---:|---:|
| [Baseline](results/cache-study/guard-swap.csv) | 1 | 1 | 1 | 2 | 2 | 1 |
| [tile48](results/cache-study/tile48-swap.csv) | 4 | 0 | 2 | 3 | 4 | 2 |
| [Q8 diagnostic](results/cache-study/q8match-swap.csv) | 1 | 2 | 3 | 2 | 0 | 1 |
| [Hexagon](results/cache-study/htp-swap.csv) | 5 | 2 | 2 | 4 | 4 | 2 |

No four-layer replacement consistently removed the error. Replacing all tile48 values cleared all eight NMSE checks but still changed one top token. Conversely, replacing only its keys preserved the top token on all eight steps while four missed the NMSE limit. Report both criteria.

### Placement experiments

[OpenCL with five layers offloaded](results/cache-study/split-tile48-5.csv) passed all nine numerical comparisons and matched the preferred token every time on the original 2K document. Its worst NMSE was 0.000621. The [same split on Hexagon](results/cache-study/split-htp-5.csv) preserved the top token but missed steps 1 and 5 at 16K. Five offloaded layers means the last four transformer layers plus the output layer. The scheduler can also move individual operations.

The OpenCL five-layer result depended on the prompt. The [2K code prompt](results/cache-study/split-tile48-5-code.csv) passed all nine checks. The [2K scheduling question](results/cache-study/split-tile48-5-reason.csv) missed step 6 with NMSE 0.001260. Across these three fixed histories the split passed 26 of 27 logit comparisons and matched all 27 preferred tokens. [Token hashes](results/cache-study/token-hashes.txt) identify the inputs. A few accuracy-only runs shared CPU resources and were then serialized. No latency conclusions are drawn from these traces.

The [two-layer Hexagon test](results/cache-study/split-htp-2-static.csv) offloaded only the final transformer layer and output layer and disabled opportunistic operation offload. All nine preferred tokens matched, but steps 1, 2 and 5 still missed tolerance. The peak error rose to 0.002546. Fewer accelerator layers did not reliably improve this sample. Keep the htp-fp16 service's 2K cap, with CPU handling longer requests.

The corresponding two-layer OpenCL trial used tile48 with opportunistic operation offload disabled. All 27 logit comparisons passed, and all 27 preferred tokens matched. Peak NMSE was 0.000395 on the [document](results/cache-study/split-tile48-2-static.csv), 0.000210 on the [code prompt](results/cache-study/split-tile48-2-code-static.csv) and 0.000260 on the [scheduling question](results/cache-study/split-tile48-2-reason-static.csv). Both placement and automatic offload changed. This is a limited accuracy workaround on the three 2K inputs. The [matched timing comparison](results/cache-study/limited.csv) used the same NEON CPU library in both arms with opportunistic offload disabled, three samples per phase and 12 threads. CPU alone averaged 1,514.69 prompt and 171.30 generation tokens/s. The two-layer configuration averaged 1,309.55 prompt and 84.09 generation tokens/s. Generation here retained the placement through decode. The accuracy test instead imported the state into a CPU context. The [benchmark](split-bench.sh) times each phase independently and excludes state transfer.

Keep CPU as the default on the tested 1B workload. The two-layer placement passed the sampled accuracy checks but lost throughput. The larger tile tested below uses full offload and a different kernel.

## Bandwidth

The [streaming probe](bandwidth.c) uses 128 MiB of input, three warmups and 15 measured trials. The read kernel computes strided sums over uint4 elements. The copy kernel writes one uint4 per work-item. Every output is checked and the CPU reduction is checked against an independently accumulated unsigned sum. [Medians from the samples](results/cache-study/bandwidth.csv) are in decimal GB/s.

| Path | Logical read | Logical copy |
|---|---:|---:|
| Adreno OpenCL | 138.951 | 175.174 |
| Oryon, 12 threads | 158.328 | 80.013 |

Read bandwidth counts only input bytes. Copy counts both the load and the store. GPU times are device event durations and exclude launch and transfer overhead. CPU times are wall-clock OpenMP loops. These are effective rates for different access patterns. Neither the copy figure nor the read test measures physical DRAM traffic or directly predicts decode speed.

## Matrix multiplication

The [initial 2,048-token screen](results/cache-study/speed.csv) compared three trials per variant. The two local arrays hold dequantized weights and activations. Keeping only the weights in half precision produced 452 tokens/s, only activations 505, both 578 and neither 479. The Q8 rounding experiment reached 520. Some preliminary runs shared CPU resources with builds. Use the alternating follow-up for performance decisions.

The [larger tile sweep](results/cache-study/large-screen.csv) tested 2048 × 2048 weights against 512 columns and compared 257 output elements of each candidate with a scalar calculation. The 128 × 64 tile with 4 × 8 outputs per work-item took 2.8217 ms versus 3.2102 ms for 64 × 64 in this screen. Both used FP16 local storage and FP32 accumulation. The synthetic inputs have exactly representable scales and activations. This is a screening test for the subsequent model run.

### Full-model tile trial

The [alternating 1B trial](results/cache-study/rates.csv) used four process launches in A–B–B–A order, each with three 2,048-token prompts, 12 CPU threads, flash attention and all 17 layers offloaded. The larger tile changes the number of output rows per workgroup from 64 to 128 and the workgroup size from 128 to 256. Each thread still computes 4 × 8 outputs. Both variants store local tiles in FP16 and accumulate in FP32.

| Variant | First process mean | Second process mean | Mean of six samples |
|---|---:|---:|---:|
| tile48 | 535.09 | 538.83 | 536.96 |
| tile128 | 652.52 | 657.80 | 655.16 |

The larger tile increased prompt throughput by 22.0% in this run. It fell 6.4% short of 700 tokens/s. The earlier 606 tokens/s was measured in another session. Use the matched 537 baseline for this comparison.

The [Q4_0 operation checks](results/cache-study/tile128-ops.csv) passed all 122 supported cases and skipped 42 unsupported cases. The [nine-point logit diagnostic](results/cache-study/tile128.csv) matched the tile48 CSV byte for byte, including misses at steps 1, 2 and 4 and a top-token change at step 7. Keep tile128 opt-in. No decode gain is claimed.

## Larger models

Rates below are tokens per second. Prompt processing and generation were measured independently, with 12 CPU threads and flash attention enabled. The [3B comparison](results/cache-study/3b.csv) uses three samples with repacking enabled. The [expert runs](results/cache-study/experts.csv) use two samples with mmap, repacking disabled and scheduler logging enabled. The stock CPU here is the matching 5ceda6d host. It is a different control from the NEON override used for handoff accuracy.

| Model and test | CPU prompt | OpenCL placement prompt | CPU generation | OpenCL placement generation |
|---|---:|---:|---:|---:|
| Llama 3.2 3B Q4_0, pp512 and tg32 | 285.18 | 197.81 | 68.97 | 30.99 |
| Nemotron Cascade 3 Q4_K_M, pp256 and tg16 | 110.53 | 93.75 | 47.65 | 31.48 |
| Qwen4 35B A3B IQ4_XS, pp256 and tg16 | 108.16 | 104.55 | 33.87 | 19.48 |

Llama offloaded all 29 layers on tile48. The MoE tests used the fast lab module with specific tensor overrides and zero whole GPU layers. The [scheduler traces](results/cache-study/placement.txt) confirm the Cascade layer 51 up projection and Qwen4 layer 39 gate ran on OpenCL. The [script](expert-bench.sh) also requests Qwen4 layer 39 up and down projections. CPU was faster in each comparison. The small [earlier Cascade pp64 gain](FOLLOWUP.md#model-placement-and-timing) did not carry over to pp256. These are short timing tests on selected placements.

## Sustained load and power

[Sixteen successive 2,048-token prompts](results/cache-study/sustained.csv) on the 1B tile48 build averaged 554.47 tokens/s. The first four averaged 567.66 and the final four 546.22. One sample dropped to 436.88. A single run does not establish thermal throttling.

The [75 sensor samples](results/cache-study/thermal.csv) cover startup through worker exit at about 1 Hz. The maximum observed gpuss temperature was 64.0 °C and the maximum CPU-zone reading was 72.9 °C. The GPU frequency sensor reached 1.85 GHz. These are sampled peaks.

USB was online and the battery reported Charging throughout. The battery power field ranged from 7.162 to 10.291 W. That measures the battery channel while charging. There was no readable system energy counter or separate GPU rail power reading in the exposed hwmon and powercap interfaces. System watts, energy per token and offload efficiency remain unmeasured. Use a metered supply or a verified discharging interval, matched runtime and an idle baseline for energy comparisons.

## Reproduction

Use [the pinned host and modules](README.md), the [NEON reference](ISOLATION.md), the [package-matched Hexagon runtime](SERVICE.md) and the original 1B model. The new tests are opt-in. They do not change service defaults. Keep the machine on the same power profile and avoid other loads during timing runs.

```bash
./run-cache-study.sh "$MODEL"
./measure.sh cpu "$MODEL_3B" .lab/expand-cpu -p 512 -n 32 -fa 1 -r 3
./measure.sh tile48 "$MODEL_3B" .lab/expand-tile48 -p 512 -n 32 -fa 1 -r 3
for name in cascade qwen; do
    for mode in cpu fast; do
        LAB_EXPERT_PP=256 ./expert-bench.sh "$name" "$mode"
    done
done
python3 verify-cache.py
```

[The driver script](run-cache-study.sh) regenerates the two prompt ID files and runs the diagnostic modules, [cache substitutions](isolate-cache.sh), [bandwidth probe](bandwidth.c), placement checks, tile trials and telemetry. It writes to .lab. The large-model script uses the lab's local model paths and bounded scopes. Compare measurements via collect.py. The verifier checks saved evidence, including completeness and finite values. Numerical failures in these data are intentional observations. In the original run, the extra model tests and thermal loop preceded the alternating tile trials. Each benchmark group used one resident model at a time.
