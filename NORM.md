# GPU normalization and Q4 activation packing on the X2-90

**Both 15-layer variants passed 108/108 checks and matched all 12 responses.**
The combined q4pack variant runs the tuned Q4 products, SwiGLU and RMS
normalization on the GPU. Its [2K results](results/norm/q4pack-15-mm-count-gate-norm.csv)
and [extended 2K–8K results](results/norm/q4pack-15-extra-mm-count-gate-norm.csv)
are identical to the recorded logit comparisons from q4gate, which keeps
normalization on the CPU.

## Control with GPU SwiGLU and CPU normalization

All 12 independently generated responses matched their CPU controls through
8K prompt length. The [original three histories](results/norm/q4gate-15-mm-count-gate.csv)
and [nine extended histories](results/norm/q4gate-15-extra-mm-count-gate.csv)
reproduced the earlier CPU-gated results exactly at the precision recorded.
Worst prefill NMSE was 0.000239. All 96 continuation checks had zero measured
error. This configuration kept RMS normalization on the CPU.

## What changed

The [previous four-layer experiment](OFFLOAD.md) moved SwiGLU onto the GPU. Moving
normalization there as well saved another 21 OpenCL event waits per 2K prompt,
but the document response changed at token 102. The short logit checks missed it.
We tested two opt-in variants using Llama 3.2 1B Q4_0 on the same Linux laptop.

* **q4norm** keeps the tuned integer matrix products and CPU-style SwiGLU. It adds
  [RMS normalization](rms-cpu.cl) compiled without relaxed math. The CPU rounds
  squares to FP32 and accumulates them in FP64. Rusticl on this GPU lacks FP64,
  so each addition retains a second float for the rounding residual. A local
  reduction combines pairs. Fused residual corrections refine the separately
  rounded square root and reciprocal. This approximates the CPU calculation.
  Agreement on these rows does not guarantee agreement for other widths or inputs.
* **q4pack** adds a [packing kernel](pack-q8.cl) that quantizes each activation
  block once per matrix product. Previously every 64-row tile repeated the work.
  The GEMM reads eight packed words and a half-precision scale and sum per block.
  The two kernels share an in-order queue. No host wait is needed between them.
  The prototype allocates 36 bytes of scratch per 32 input values per dispatch.
  That costs 18 MiB for a 2,048 × 8,192 activation matrix and adds a kernel launch.

Both use the `gate-norm` policy. RoPE, attention and the KV cache remain on the CPU.
Layer counts include the output layer. At two layers, only the last transformer
block and output are assigned to OpenCL. llama.cpp can prune the final feed-forward
work to the final token. This placement tests a CPU-heavy hybrid.

## Prefill and synchronization

| Layers | GPU kernels | Prompt tokens/s | Read + write MiB | Waits | Splits | Launches |
|---:|---|---:|---:|---:|---:|---:|
| 4 | [q4gate control](results/offload/runs.csv) | 546.86 | 312.5 | 43 | 28 | 41 |
| 4 | q4norm | 559.93 | 152.5 | 22 | 14 | 41 |
| 4 | q4pack | 627.70 | 152.5 | 22 | 14 | 59 |
| 15 | q4gate | 126.36 | 1,456.5 | 164 | 116 | 173 |
| 15 | q4pack | 181.05 | 592.5 | 77 | 58 | 268 |

Each row covers the same three 2K prompts, with 12 CPU threads on cores 6–17.
Rates are 6,144 tokens divided by total prefill time. Counters are per prompt.
The four-layer control comes from the prior study. New rows ran sequentially,
once per prompt. They all passed 27 checks and matched all three independent
responses. The document now matches through token 128, including token 102.

At four layers, moving RMS to the GPU cut the number of explicit waits while
packing raised throughput another 12.1% with the same transfer volume. The
combined change at 15 layers reduced waits by 53.0%, reduced transfer volume by
59.3% and increased observed throughput by 43.3%. We did not isolate the two
effects at 15 layers. Both variants still move activations to CPU attention.
Neither 15-layer variant reaches CPU throughput.

## CPU comparison

The [serial llama-bench measurements](results/norm/pp2048.csv) use the same tuned
CPU library, flash attention, 2,048-token batch and microbatch. For each core set
we ran CPU, hybrid, hybrid, CPU with three repetitions in each block. Values below
are arithmetic means of six pp2048 samples. They exclude cache handoff and decode.

| CPU threads | CPU tokens/s | q4pack, two layers | Hybrid deficit |
|---:|---:|---:|---:|
| 12 on cores 6–17 | 1,327.93 | 1,220.79 | 8.1% |
| 18 on cores 0–17 | 1,368.90 | 1,099.96 | 19.6% |

At fixed four-layer placement, a separate three-sample block per variant
measured 565.63 tokens/s for q4norm and 667.77 for q4pack, an 18.1% increase.
The small sample and fixed order limit the precision of that estimate.
The three real prompts above show the same direction.

The 18-thread hybrid also varied widely, from 908 to 1,314 tokens/s. The fastest
hybrid mean here trails the [historical CPU reference](ACCURACY.md#prompt-throughput)
of 1,384 tokens/s. The earlier tile128 three-layer mean of 1,302 remains higher,
though its accuracy coverage was narrower. Reducing GPU work improves throughput
without demonstrating a GPU advantage.

The [next matrix multiplication study](GEMM.md) addresses the remaining
single-token differences and measures scratch reuse and smaller tiles.

## Numerical isolation

The [standalone RMS comparison](results/norm/direct.csv) found zero numerical
differences in 33,554,432 output elements. It repeats 4,096 rows of width 2,048
with two epsilon values, both plain and fused with learned weights. The
[packed Q4 test](results/norm/pack-direct.csv) matched all 26,130 CPU outputs across
Q4_0 and Q4_1, including partial tiles, zero inputs, offsets and rounding ties.

In a 15-layer replay of the first 512 document tokens, the callback replaces each
observed result with its CPU reference before continuing. All 29 OpenCL RMS and
14 OpenCL SwiGLU operations matched. The four differences were the three final
single-token feed-forward projections and the Q6_K output projection. The Q4
prefill kernel handles matrices with at least 32 input columns, so those final
products use other kernels. The [original](results/norm/replay.csv) and
[packed](results/norm/pack-replay.csv) replay records agree across all 279 operations.
Replay can prevent fusion and cannot establish end-to-end accuracy.

## Test protocol

Each history starts with an empty cache. We require logit NMSE below 0.001 and
the same top token after prefill and at eight CPU continuation steps with fixed
history. CPU cache round trips must have zero measured error. A separate greedy
generation starts from each path's own initial logits and restored cache, using
its own tokens until EOS or 128 tokens. Both continuations run on the CPU.
[Run records](results/norm/runs.csv) include response lengths, common prefixes,
SHA-256 hashes of comma-separated token IDs, and OpenCL counters for prefill.
[Placement logs](results/norm/placement.txt) include the largest reserved graph
split count. Counts of explicit waits do not measure blocked time.

The separate four-layer [8K API run](results/norm/api.csv) used six CPU threads
on cores 0–5. It matched all nine checks and all 128 tokens of its own CPU
response. This run overlapped part of the extended 15-layer test on cores 6–17.
Other exploratory work overlapped part of the q4gate extended suite. Only the
isolated three-prompt runs and serial llama-bench runs enter the speed comparisons.
Rusticl still warns about the unpatched libclc build.

An initial short run used an empty extended-suite flag. The shell treated it as
disabled and the harness treated it as enabled. We fixed the wrapper and reran
the short suite. The first six-thread 8K wrapper also errored on exit after an
edit during execution. We repeated that run successfully. Only complete reruns
are included. We stopped the 18-thread CPU decode experiment after slow progress
during the first response. The all-core handoff test uses 18 prefill workers
and 12 for CPU generation on both paths. Both two-layer configurations passed
27 checks and matched three responses each. The pp2048 benchmarks have no decode.

## Reproduction

Use the [previous setup](OFFLOAD.md#reproduce-locally), including the pinned
CPU module, prompt sets and q4gate build. The local logs include generated IDs.
Run the following from the repository root in a clean shell.

```bash
mkdir -p .lab/norm
./variant-build.sh q4norm
./variant-build.sh q4pack
./check-rms.sh >.lab/norm/direct.csv
LAB_PREPACK=1 ./check-q4-cpu.sh >.lab/norm/pack-direct.csv
export LAB_CPU_NORM_ATTN=1 LAB_TIMEOUT=1400 LAB_ROUTE=gate-norm
for mode in q4norm q4pack; do
    name=replay
    if [[ $mode == q4pack ]]; then name=pack-replay; fi
    LAB_SIX_THREADS=1 LAB_TRACE_LAYERS=15 LAB_STATIC_SPLIT=1 LAB_OP_TRACE=1 LAB_REPLAY=1 \
        ./trace-handoff.sh "$MODEL" "$mode" .lab/document-2048.txt \
        >.lab/norm/$name.csv 2>.lab/norm/$name.log
done
export LAB_COUNT=1 LAB_GENERATE=1
LAB_EXTENDED=1 LAB_ROUTE=gate ./accuracy-check.sh "$MODEL" q4gate 15
LAB_ROUTE=gate ./accuracy-check.sh "$MODEL" q4gate 15
LAB_SIX_THREADS=1 LAB_API8K=1 LAB_STATIC_SPLIT=1 LAB_TRACE_LAYERS=4 LAB_FULL_BATCH=1 \
    ./trace-handoff.sh "$MODEL" q4pack >.lab/norm/api.csv 2>.lab/norm/api.log
./accuracy-check.sh "$MODEL" q4norm 4
./accuracy-check.sh "$MODEL" q4pack 4
./accuracy-check.sh "$MODEL" q4pack 15
LAB_EXTENDED=1 ./accuracy-check.sh "$MODEL" q4pack 15
./norm-bench.sh "$MODEL"
./accuracy-check.sh "$MODEL" q4pack 2
LAB_ALL_CORES=1 ./accuracy-check.sh "$MODEL" q4pack 2
python3 norm-results.py .lab/norm/export
```
