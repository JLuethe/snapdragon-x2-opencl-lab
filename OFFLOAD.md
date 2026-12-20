# Snapdragon X2 offload experiments

**15-layer offload passed all 108 fixed-history checks through 8K** with CPU attention,
normalization and gating. The [81 new checks](results/offload/q4cpu-15-extra-mm.csv) across
three lengths and three tasks reproduced the four-layer CSV exactly, including the first
token on the 8K API case that changed with tile128. All 72 new continuation comparisons
had zero measured NMSE. The 15-layer run used 144 graph splits and 662.51 MiB of OpenCL
model buffers. See the [original 27 checks](results/scaling/q4cpu-15-mm.csv) and the
[placement records](results/offload/placement.txt). This is a hybrid result, and independent
generation was evaluated separately with four offloaded layers.

The [next experiment](NORM.md) validates the tuned gate at 15 layers and revisits
the token 102 discrepancy with compensated GPU normalization.

## Which operations to offload

The four-layer control for the next experiment is **q4gate with the gate policy**.
This keeps RMS normalization, rotary embeddings, attention and KV storage on CPU.
It moves SwiGLU to the GPU alongside the revised integer matrix products. Use
`LAB_COUNT=1 LAB_GENERATE=1 LAB_CPU_NORM_ATTN=1 LAB_ROUTE=gate ./accuracy-check.sh "$MODEL" q4gate 4`
to run the comparison. This profile is opt-in. Full GPU inference remains unresolved.

| Four-layer profile | Prompt tokens/s | Read + write MiB | Event waits | Graph splits | Checks | Responses matched |
|---|---:|---:|---:|---:|---:|---:|
| Original integer kernel, CPU gate | 430.78 | 696.6 | 55 | 34 | 27/27 | 3/3 |
| Tuned integer kernel, CPU gate | 511.14 | 696.6 | 55 | 34 | 27/27 | 3/3 |
| Tuned kernel, standard GPU gate | 550.98 | 312.5 | 43 | 28 | 27/27 | 3/3 |
| Tuned kernel, CPU-style GPU gate | 546.86 | 312.5 | 43 | 28 | 27/27 | 3/3 |
| Also move RMS normalization to GPU | 567.37 | 152.5 | 22 | 14 | 27/27 | 2/3 |

[Per-prompt measurements and response hashes](results/offload/runs.csv) ·
[Kernel results](results/offload/paired.csv) · [Backend placement](results/offload/placement.txt)

Each rate is total prompt tokens divided by total measured prefill time over three
different 2K prompts. Counts and MiB are per prompt. The CPU-style GPU gate configuration
improved throughput by **26.9%** over the original four-layer profile, reduced OpenCL
read/write volume by **55.1%**, and cut explicit waits by **21.8%**. Kernel submissions
rose from 38 to 41. The tuned CPU alone remains faster in the [earlier study](ACCURACY.md).
These profiles were measured once per prompt. The small speed difference between GPU
gate variants is inconclusive.

The 12-thread document and code continuations reached 128 tokens each. The reasoning
prompt ended after six tokens including the end token. GPU normalization changed
the document at token 102 despite passing all nine short document checks.
The CPU-style GPU gate with CPU normalization reproduced the original profile's entire
[fixed-history record](results/offload/q4gate-4-mm-count-gate.csv), including zero
measured error at all 24 continuation checkpoints.

## Independent responses at 8K

On the API history, q4gate with the GPU gate and CPU normalization matched all
128 tokens of its CPU control in both the [six-thread run](results/offload/api.csv)
and [12-thread confirmation](results/offload/confirm.csv). The CPU controls themselves
first diverged at token 4 (2082 versus 734). Both thread count and core placement
changed. Use a matched CPU control for each comparison. One response per configuration
cannot establish equivalence on unseen prompts.

The standard GPU gate diverged at token 102 on the six-thread document case in both
the exploratory run and the isolated repeat, despite matching on 12 threads.
The CPU-style gate matched all 128 tokens in the isolated six-thread document repeat.
The published `runs.csv` names the exploratory run `smoke` and the isolated
repeats `q4fast-six` and `q4gate-six`. Common-prefix lengths count tokens before
the first disagreement.

## Test design

We used the [same Llama 3.2 1B Q4_0 weights and pinned CPU module](SCALING.md) on
the Zenbook A16. CPU generation always uses the matched llama.cpp build. The layer
count describes GPU weight placement and includes the output layer. CPU normalization
and attention remain active. The service defaults have not changed.

* **Fixed histories.** Compare initial logits and eight CPU continuation steps against
  CPU-only inference. Every step must have normalized mean squared error below 0.001
  and the same highest-ranked token. CPU cache round trips must be exact.
* **Independent continuations.** Restore each path's own prompt state. Choose the first
  token from that path's prefill logits. Continue greedily on CPU using only that path's
  preceding choices, stopping at an end token or 128 tokens. Compare complete token
  sequences. The hashes in the results use comma-separated decimal token IDs without
  a trailing newline. An end token, if reached, counts toward the length.
* **Transfers.** The [counter library](cl-count.cpp) records OpenCL buffer read and write
  calls, byte counts, explicit event waits, finishes and kernel submissions during prompt
  evaluation only. These count API traffic on shared memory. They do not measure physical
  DRAM traffic, driver-internal work or time spent waiting. Model loading, state export,
  generation and the reference CPU pass are outside the counters.
* **Workloads.** The four-layer comparison uses the original 2K document, code and reasoning
  histories, cores 6–17 and 12 threads. It runs serially, in the order listed, with a fresh
  process for each profile. The first prefill can include lazy compilation. Timings here
  include the instrumentation, which is absent from earlier llama-bench results.

## Kernel changes

The [integer kernel](q4-cpu.cl) uses 64×64 output tiles. A thread now handles 4×4
outputs rather than 4×8. That halves the per-thread accumulator count and increases
the workgroup from 128 to 256 threads. Where OpenCL exposes packed integer dot products,
the tuned path uses four signed bytes packed into a word. The original `q4cpu` module
retains its existing geometry. The new `q4fast` and `q4gate` modules select the tuned path.

**Median kernel time fell by 32.4%**, from 22.887 to 15.479 ms.
All eight tuned measurements were faster than the fastest baseline measurement.
This is a single matrix shape. The advantage depends on context, scheduling and
how much of the overall workload executes in this kernel.

The [screen](results/offload/screen.csv) varied tile shape and dot-product representation
on a 2,048 × 512 output with inner dimension 2,048. It overlapped other work, so use the
[isolated comparison](results/offload/paired.csv) for timing. Four ABBA rounds give eight
measurements per configuration. Each measurement is the median of five timed OpenCL events
after two warmups. All 1,048,576 output values are checked against the original tile.
The [standalone checks](results/offload/direct.csv) also compare Q4_0 and Q4_1 to CPU
block arithmetic with zero inputs, rounding ties, offsets and partial tiles.

## Moving SwiGLU onto the GPU

Keeping SwiGLU on the CPU requires reading the two feed-forward projections back to the
host and sending the gated activation to OpenCL. The `gate` policy lets OpenCL keep
those intermediates on the device. We compare the standard GPU implementation with
[a separate approximation](silu-neon.cl) based on the Arm NEON exponential in
llama.cpp. The latter follows the CPU polynomial evaluation order, corrects approximate
division with a fused residual and disables relaxed math for the GLU compilation unit.
Extreme values outside the normal exponent range use the OpenCL exponential. Exact
agreement for arbitrary inputs is not guaranteed.

## Reproduce locally

Start from the [scaling setup](SCALING.md#reproduction), including both prompt sets
and the original `q4cpu` module. Use the same local GGUF. Local logs contain token IDs.
The exporter retains counts and hashes only for independent responses.

```bash
mkdir -p .lab/offload
./variant-build.sh q4fast
./variant-build.sh q4gate
LAB_PACKED=1 ./check-q4-cpu.sh >.lab/offload/direct.csv
./integer-sweep.sh >.lab/offload/screen.csv
LAB_TIMEOUT=1200 LAB_EXTENDED=1 LAB_CPU_NORM_ATTN=1 ./accuracy-check.sh "$MODEL" q4cpu 15
LAB_SIX_THREADS=1 LAB_API8K=1 LAB_ROUTE=gate LAB_CPU_NORM_ATTN=1 LAB_STATIC_SPLIT=1 \
    LAB_TRACE_LAYERS=4 LAB_COUNT=1 LAB_GENERATE=1 LAB_FULL_BATCH=1 \
    ./trace-handoff.sh "$MODEL" q4gate >.lab/offload/api.csv 2>.lab/offload/api.log
./offload-study.sh "$MODEL"
./gate-repeat.sh "$MODEL"
python3 offload-results.py .lab/offload/export
```

The study retains completed numerical or generation disagreements for comparison.
An incomplete run is an error. The 15-layer run overlapped some exploratory work and the first 8K run.
The 8K launches lost their parent shells, but the systemd workers finished and logged
both complete token sequences, all 17 comparison rows and normal context teardown.
The exporter validates these records. Neither 8K timing enters the performance table.
The isolated 2K comparisons ran sequentially. Rusticl reported the earlier warning
about the unpatched libclc build.
