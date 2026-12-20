# Snapdragon X2 inference results · December 19, 2026

**OpenCL reached 731.5 tokens/s for a 2,048-token prompt.** Oryon still leads generation.
Use CPU generation with a fresh CPU prompt evaluation when output agreement matters.

## Four-backend leaderboard

Download the [interactive leaderboard](results/x2/leaderboard.html) and open it locally to switch workloads.
The [CSV](results/x2/league.csv) contains all 36 samples, timestamps, model hash and build IDs.

| Backend | 2,048 prompt tokens/s | 4,096 prompt tokens/s | Generation tokens/s (32) |
|---|---:|---:|---:|
| Hexagon FP16 with CPU attention | **2,875.49** | **1,808.80** | 89.07 |
| Oryon CPU | 1,406.46 | 983.87 | **172.49** |
| Adreno OpenCL tile128 | 731.50 | 640.71 | 61.43 |
| Adreno Vulkan | 686.03 | 612.09 | 98.94 |

One Zenbook A16, kernel `7.3.8-25-omarchy-ssdtest`, Llama 3.2 1B Q4_0, cores 6–17,
12 threads, batch and microbatch 2,048, flash attention on. Three repetitions per workload.
The four runs were serial in OpenCL, CPU, Vulkan, Hexagon order. Generation starts at depth zero.
Each accelerator reported 17/17 layers offloaded. Individual operations may still use the CPU.
Hexagon uses b12973 (`59b716523`) with MM_SELECT=2 and FA_SELECT=0. Its generation column
uses that backend directly. CPU, Vulkan and patched OpenCL use `5ceda6d`, with the tuned CPU
module for the CPU row. Different builds and clock variation limit the comparison.

### What got OpenCL past 700

The 128 × 64 Q4_0 tile with a full 2,048-token microbatch delivered 750.27, 739.94 and
704.28 tokens/s. The [exploratory sweep](results/x2/sweep.csv) averaged 657.79 at 512,
536.25 at 1,024 and 717.44 at 2,048. Some exploratory runs overlapped other lab work.
An earlier 2,048 microbatch trial averaged 610.80. This is a demonstrated peak configuration,
with no sustained throughput guarantee. [Unrolling and vector stores](results/x2/pipeline.csv)
only moved the best isolated Q4 kernel median from 2.571 to 2.558 ms. Keep the existing tile.

### Long-context flash attention

The [42-setting screen](results/x2/fa-sweep.csv) suggested storing K in row-major order.
In [eight isolated pairs](results/x2/paired.csv) with alternating order, this reduced median
kernel time from 6.983 to 6.598 ms (5.5%). All eight pairs favored row-major. Each measurement
uses five timed GPU events after two warmups. The test uses 512 queries over 8,192 keys,
eight query heads, two KV heads, width 64 and causal attention. The 64 × 32 tile uses two splits.
Full outputs had zero maximum absolute difference between layouts. Maximum error across
1,024 sampled values versus double precision was 9.8e-8.

Set `GGML_OPENCL_FA_K_LDS_T=0` for this experiment. The 4K model trial reached 639.36 tokens/s,
close to the default 640.71. Leave the full-model default unchanged. The microbenchmark tests
one kernel shape and excludes model loading, projections and cache transfer.

## Where the numbers diverge

For the first 512 document tokens we paired 279 contiguous FP32 outputs per path against
the corresponding CPU build. Each column is squared error divided by squared CPU norm.
The callback can change graph fusion. Buffer names indicate storage. Scheduled execution order
can differ, so compare the CPU index, operation and name.

| Operation | [OpenCL](results/x2/ops-tile128.csv) | [Q8 rounding experiment](results/x2/ops-q8match.csv) | [Hexagon](results/x2/ops-htp.csv) |
|---|---:|---:|---:|
| Embedding lookup | 0 | 0 | 0 |
| First RMS normalization | 2.15e-15 | 2.15e-15 | 7.40e-15 |
| First query projection | 2.81e-6 | 7.08e-10 | 2.85e-6 |
| First value projection | 8.52e-5 | 1.20e-8 | 8.53e-5 |
| First attention output | 1.35e-4 | 1.72e-8 | 1.35e-4 |
| Final logits | 2.80e-4 | 3.65e-4 | 2.78e-4 |

The first substantial difference appears in quantized matrix multiplication before attention.
Matching CPU activation rounding approximately reduces first-value error about 7,100-fold.
The error grows again at the first feed-forward output projection (2.86e-5), and final error
increases. This isolates one contributor. It leaves the cause of the later drift open.

In the [2,048-token handoff](results/x2/full.csv) at the fast microbatch size, CPU cache
round trips were exact at all eight steps. OpenCL exceeded the 0.001 limit at steps 1, 2 and 4.
At step 7 the preferred token changed from 765 to 36821 despite passing the error threshold.
The test feeds the same CPU-selected history to both paths. Rusticl warned that the installed
libclc lacks Mesa patches. We have no evidence attributing these differences to libclc.

## Checked Hexagon handoff

[htp-verified](SERVICE.md#verify-hexagon-output-against-the-cpu) imports a Hexagon prompt
cache, generates on CPU, then checks the complete answer with a clean CPU evaluation.
[Live tests](results/x2/verified.jsonl) matched all 12 generated tokens at both 1,756 and
518 prompt tokens. Prompts of 6 and 2,056 tokens stayed on CPU. Unit tests inject disagreement,
missing IDs and worker failures. The extra CPU pass costs time. Long-context Hexagon precision
remains unresolved and the service cap stays at 2,048.

## Reproduction

Use the [lab setup](README.md) and [tile and precision modules](CACHE-STUDY.md).
Set MODEL to the local GGUF and run from this checkout.

```bash
./league.sh "$MODEL"
python3 leaderboard.py .lab/league .lab/export
python3 trace-prompts.py "$MODEL"
./trace-operations.sh "$MODEL"
LAB_FULL_BATCH=1 ./trace-handoff.sh "$MODEL" tile128 .lab/document-2048.txt
# The preceding command returns 1 on the observed numerical misses.
./tune.sh pipeline
./attention-sweep.sh
LAB_PAIRED=1 ./attention-sweep.sh
python3 -m unittest test_routing
python3 test-service.py "$MODEL" htp-verified
```

## Automatic upstream checks

The [clean master check](results/x2/upstream.txt) at `f81a5a79` built the OpenCL module
and test-backend-ops. Rusticl exposed the X2-90. Stock llama.cpp rejected its subgroup
advertisement. Standalone compilation reproduced the argsort pointer and Q4_K address-space
errors. Operation execution was skipped because the device never registered.

Run `./upstream-check.sh` for a fresh test. It fetches master from ggml-org/llama.cpp and
builds an unpatched archive. Bubblewrap isolates build and execution from the network and
home directory. The probe needs the lab Mesa tree and /dev/dri/renderD128. Once GPUOpenCL
registers, it attempts filtered ARGSORT, MUL_MAT and MUL_MAT_ID tests. This branch is unverified
on stock upstream until registration succeeds.

`./install-upstream-timer.sh` enables a persistent user timer around 09:00 local time each day.
It checks the upstream hash and reuses completed reports on unchanged revisions. Force a manual
run after a local driver change. Check `.lab/upstream-ci/latest/report.txt` for measured
compatibility and `systemctl --user status x2-opencl-compat.service` for execution failures.
A completed report can record rejection. Check its SHA before relying on an older report after
a failed run. This job has no publishing or PR actions. Use `./install-upstream-timer.sh --remove`
to disable and remove the units.

## Cross-project timings

[Combined timing tables](results/x2/combined.md) include the independent HexEngine run alongside the historical backend measurements. The methods, token counts and generation depths differ, so the tables group compatible settings. Regenerate from the [companion results folder](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/tree/6132c4d/results) with `python3 combined.py ../snapdragon-x2-hexengine-lab/results/timing.csv`. The script checks comparability, excludes failed or unscored candidates from winning, and renders twice to verify stable output.

The paired streaming tables use the two paired JSON files alongside timing.csv. With just the CSV, the renderer retains the original throughput-only output. The streaming checks require both files if either is present, with three complete rounds, matching prompt hashes and identical greedy output. Run `python3 test_streaming.py` to check rejection of mismatches, nonfinite measurements and invalid temperatures.
