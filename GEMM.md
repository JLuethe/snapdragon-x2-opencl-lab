# X2 matrix multiplication and scratch reuse

**At both 15 and 17 offloaded layers, each configuration passed 108 logit
checks with zero measured error and matched all 12 independent CPU responses
through 8K.** The earlier q4pack
profile passed the same tolerance checks with worst prefill NMSE 0.000239.
The tuned CPU remains faster.

We tested Llama 3.2 1B Q4_0 on the Adreno X2-90 under native Linux, using
the [same model and CPU control](NORM.md) as the activation packing experiment.
Everything here is opt-in. Rusticl still reports the warning about unpatched
libclc. No upstream code, system driver or service defaults were changed.

## The four differences

The [previous operation replay](results/norm/pack-replay.csv) showed four
differences on the first 512 document tokens. Those products have only one
activation column. The CPU quantizes that column before the dot product.
The old OpenCL dispatch sent it through floating-point matrix-vector kernels
even though the batched Q4 path already used the CPU's block arithmetic.

| Operation | Original differing elements | Original NMSE | New differing elements |
|---|---:|---:|---:|
| Final FFN gate, Q4_0 | 8,192 | 0.00001366 | 0 |
| Final FFN up, Q4_0 | 8,192 | 0.00001018 | 0 |
| Final FFN down, Q4_0 | 2,048 | 0.00005078 | 0 |
| Vocabulary projection, Q6_K | 128,256 | 0.00006708 | 0 |

The [single-column Q4 kernel](gemv-q4.cl) uses the same Q8_0 activation packer
as the batched products, accumulates 32-element integer dots and applies block
scales in order. The [Q6 kernel](gemv-q6.cl) reproduces Q8_K activation blocks
of 256 elements using the signed first maximum, signed sub-block weights and
ordered scale accumulation. Its specialization is restricted to the tested
2,048-input, 128,256-output single-column shape on the lab path. Other shapes
retain the existing Q6 kernel.

Each of the [initial](results/gemm/replay.csv), [retiled](results/gemm/tile-replay.csv)
and [vectorized](results/gemm/vec-replay.csv) replays matched all 279 observed
operations, including 99 OpenCL matrix products. The callback restores each
CPU output before continuing, which can prevent fusion. We separately tested
normal execution with the callback off. [Standalone Q4 checks](results/gemm/direct.csv)
matched 26,331 CPU outputs across both Q4 formats. These include 67-row tails,
nonzero offsets, zero rows, tie rounding and three single-column Q4_0 cases.

## What changed at 17 layers

The two additional blocks use Q4_1 for their FFN down projections. With the
fused accumulator, the [q4vec control](results/gemm/q4vec-17-mm-count-gate-norm.csv)
passed only 19 of 27 comparisons. The document response diverged at token 8.
The earlier [17-layer replay](results/scaling/q4cpu-02.csv) had already found
small differences at exactly those two Q4_1 operations.

Disassembly of the tuned CPU library's two-row `ggml_vec_dot_q4_1_q8_1`
loop showed separate FMUL and FADD instructions on the scaled integer-dot
path. The GPU had an explicit FMA. [q4exact](install-affine.py) disables
contraction, uses separate operations and compiles that Q4_1 unit with strict
options. Because the compiler flags also changed, this comparison tests the
combination. The [standalone comparison](results/gemm/affine.csv) uses a
separately rounded product for the reference. In the [17-layer replay](results/gemm/exact-replay.csv),
all 113 GPU matrix products matched, including both Q4_1 operations. The
[three short prompts](results/gemm/q4exact-17-mm-count-gate-norm.csv) then
passed 27 of 27 comparisons with zero measured logit error and three matching
independent responses. The [extended 17-layer suite](results/gemm/q4exact-17-extra-mm-count-gate-norm.csv)
added 81 checks and nine independent responses, all matching the CPU.
Use q4exact to reproduce the deepest validated hybrid, or q4tile at three
layers to reproduce the fastest placement in this study. CPU-only inference
remains the faster option for this model.

## What consumed GPU time

In the original four-layer 2K document profile, Q4_0 products took 1,648 ms
of 1,707 ms of summed GPU kernel events. Activation packing took 26 ms.
The [event records](results/gemm/events.csv) measure start to end of individual
OpenCL kernels. Their sum excludes CPU execution, host scheduling, queue gaps
and transfers. Some profiling runs overlapped separate correctness tests
or compilation. The serial benchmark below is the speed comparison.

1. **q4reuse** keeps a growing scratch buffer and one pack kernel per active
   format on the backend context. The [implementation](install-reuse.py)
   verifies in-order queue execution before sharing scratch between submissions.
   Enqueued consumers retain their allocation when a larger one replaces it.
   The context destructor releases the cached objects.
2. **q4gemv** adds the two single-column paths above. It restores numerical
   agreement at the cost of extra work, especially for the vocabulary projection.
3. **q4tile** changes the Q4_0 block from 64 by 64 outputs to 32 by 32, uses
   128 threads instead of 256, and computes two rows by four columns per thread.
   A 16-byte vector load supplies each packed weight block. Q4_1 keeps the
   earlier batched geometry.
4. **q4vec** splits each vocabulary row across eight lanes and shares the
   activation quantization across the group. [The code](gemv-q6-vec.cl)
   preserves the order of the final eight block contributions. At four layers,
   the median Q6 event across three 2K prompts fell from 68.53 to 4.63 ms.
5. **q4exact** adds the Q4_1 rounding correction needed by the first two
   transformer blocks. Its name identifies this lab build. Other hardware,
   CPU libraries and tensor shapes can require different arithmetic.

The [buffer counters](results/gemm/allocations.csv) cover calls from the
submission thread during prefill. For a four-layer 2K document, q4pack created
18 buffers totaling 108 MiB and 18 pack kernels. q4reuse created two buffers
totaling 22.5 MiB and one kernel. The two allocations are 4.5 and 18 MiB,
with the larger one retained. The next two 2K prompts in the same q4tile
context required zero new buffers or kernels. Cumulative allocation bytes
do not measure peak device memory or physical memory bandwidth.

## Kernel timing

The [first sweep](results/gemm/sweep.csv) and [wider sweep](results/gemm/wide.csv)
screened tile sizes and memory layouts on a 2,048 by 512 output with inner
dimension 2,048. Each trial compares all 1,048,576 outputs to the original
packed kernel. The [isolated repeat](results/gemm/paired.csv) ran three
original, candidate, candidate, original rounds. Each sample is the median
of five GPU events after two warmups, with prepacked input. The median of
six samples per variant fell from **16.27 to 8.04 ms**. The roughly 2.02x
kernel speedup applies to this matrix shape.

## End-to-end prompt throughput

The [raw pp2048 samples](results/gemm/pp2048.csv) use llama-bench with the same
12 CPU workers on cores 6–17, 2,048-token batch and microbatch, flash attention,
CPU KV storage and no opportunistic offload. Each GPU row averages three
repetitions in a separate process without event profiling. CPU controls
bracket the first series. They averaged 1,435.84 and 1,341.45 tokens/s.
A fixed order and small sample make small differences inconclusive.

| Profile | Offloaded layers | Prompt tokens/s |
|---|---:|---:|
| CPU, first series | 0 | 1,388.64 |
| q4pack | 4 | 597.12 |
| q4reuse | 4 | 659.38 |
| q4gemv | 4 | 534.43 |
| q4tile | 3 | 925.14 |
| q4tile | 4 | 710.39 |
| q4tile | 15 | 239.27 |
| q4vec, second series | 4 | 761.50 |
| q4vec, second series | 17 | 190.41 |
| CPU, second series | 0 | 1,358.48 |
| q4exact, follow-up | 17 | 216.36 |

Four-layer q4tile averaged **19.0% faster than q4pack** in the first series.
The fastest tested configuration in that series with three or more offloaded
layers was still 33.4% below the matched CPU. At 15 layers Q4_0 products
still dominate GPU time. The next performance experiment should examine
weight layout and memory access in those products.

The second series ran after the longer correctness suite. It tested four
layers, 17 layers and a fresh CPU control. The four-layer average was higher
than the first series, but timing ranges overlapped. At 17 layers llama.cpp
reported 729.80 MiB in OpenCL model buffers and 205.49 MiB in CPU model
buffers. Increasing placement to 17 layers widened the performance gap.
The separate q4exact run used the same benchmark settings after the rounding
change. Its three samples ranged from 207 to 222 tokens/s. The q4vec 17-layer
timing failed the accuracy gate and is retained as a diagnostic only.

## Accuracy protocol

Layer counts include the output projection. A 17-layer placement means
16 transformer blocks and the output layer. The `gate-norm` filter keeps
RoPE, flash attention and KV storage on the CPU. Generation runs on the CPU
from the corresponding cache. See [placement records](results/gemm/placement.txt).

We compare prefill logits and eight fixed-history continuation steps, require
NMSE below 0.001 and the same top token, and verify exact CPU cache round trips.
Independent responses use each path's own greedy tokens until EOS or 128 tokens.
[Response lengths and hashes](results/gemm/runs.csv) use the same protocol as
the [normalization study](NORM.md#test-protocol). A finite set of histories
cannot establish numerical equivalence on other prompts or models.

The 15-layer q4tile records cover [three original 2K prompts](results/gemm/q4tile-15-mm-count-gate-norm.csv)
and [nine extended histories](results/gemm/q4tile-15-extra-mm-count-gate-norm.csv)
at 2K, 4K and 8K. Three and four layers passed 27 checks and matched three
responses each on the original prompts. The new single-token paths already
reduced measured error to zero before changing the tile, as shown by the
[15-layer q4gemv control](results/gemm/q4gemv-15-mm-count-gate-norm.csv).
This is agreement on the measured logits. It does not imply that every stored
cache byte or unobserved intermediate was identical.

## Reproduction

Start with the [normalization setup](NORM.md#reproduction), including both
prompt sets and q4pack. Run the study on the X2-90 from a clean shell.

```bash
./gemm-study.sh "$MODEL"
diff -qr results/gemm .lab/gemm/export
python3 -m unittest discover
```

The script runs the experiments sequentially. Timing samples and timestamps
will vary. Inspect the exported data under `.lab/gemm/export` before replacing
the tracked measurements. The tests check the published data. The event
profiler is opt-in via `LAB_EVENTS=1 LAB_COUNT=1` and assumes a single
submission thread. It retains profiling events until the end of each prefill.
