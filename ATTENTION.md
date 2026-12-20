# CPU-compatible attention on the Adreno X2-90

**GPU rotary embeddings and flash attention now match the CPU on the tested
Llama 3.2 1B Q4_0 prompts.** In the [previous GPU run](LAYOUT.md), 20 of
27 logit checks passed and one independent response changed. The new
implementation passed 27 of 27 and reproduced all three responses.
It also matched one 8K response after two GPU watchdog recoveries led
to [smaller dispatches](#long-context-dispatch). This
is a local accuracy experiment. The CPU remains faster.

The experiment used one Zenbook A16 on Linux 7.3.8-25-omarchy-ssdtest with
Mesa Rusticl and the [same pinned CPU build and model](GEMM.md). The
unpatched libclc warning remains. The backend and kernels are private lab
variants. No system or upstream defaults changed.

## Two different tests

* **Operation replay** compared the first 512 document tokens. After each
  operation, the harness restored the CPU result so later operations saw
  matching inputs. All 279 observed nodes matched, including 32 rotations,
  16 attention operations and 113 matrix products. Two initial lookups ran
  on CPU. [Replay output](results/attention/precise.csv)
* **End-to-end prefill** requested 17 layers and kept RoPE, attention and
  the KV cache on GPU, with no intermediate CPU corrections. The comparison
  covers the prefill logits plus eight continuation steps on each of three
  2,048-token histories. The harness then compared independent greedy CPU
  generation from the two states. The document and code responses each
  reached the 128-token cap. Reasoning ended after six tokens.
  [Measurements and response hashes](results/attention/runs.csv)

The gate requires normalized mean squared error below 0.001 and the
same highest-scoring token. A passing gate alone does not ensure matching
responses. The exporter also compares CPU response hashes with the previous
study, checks device placement and counts actual kernel launches.

## Rotary embeddings

The original GPU path evaluated a power for each pair. The NEON reference
advances the angle by repeated FP32 multiplication, divides by a per-pair
frequency factor, then evaluates sine and cosine. The [lab installer](install-attention.py)
builds those coefficients once on the host using the same order and libm
calls, uploads 4 MiB plus 128 bytes of factors, and performs the pair rotations
on the GPU with explicit fused multiply-adds. No query or key vectors need
to come back to the host for rotation.

This path covers normal 64-dimensional F32 rotations, base 500,000,
unit frequency and attention scaling, no extension and positions 0–16,383.
The kernel checks each factor against the cached value and uses the generic
formula outside the supported cases. No claim of exactness extends to that
fallback. With the original attention kernel still active, differing rotary
values fell from 9,946,611 to zero in replay.

## Isolating flash-attention rounding

The [OpenCL implementation](attention-neon.cl) processes one query and
head per checked 64-lane subgroup. Each lane accumulates a score in
dimension order and one output component in key order. It handles 64-key
tiles, applies the mask and rescales when a new maximum is found. The
softmax follows the CPU vector exponential polynomial, adds adjacent pairs
in groups of four and retains a residual during the tile sum to approximate
the wider CPU sum. The reciprocal uses a fused residual correction.

Each row below counts differing output elements across 16,777,216 attention
values. For the four arithmetic experiments we changed one operation at a
time relative to the 57,596-element control. Each kept the OpenCL scalar
exponential for rescaling. The counts overlap and cannot be added.

| [Replay variant](results/attention/replay.csv) | Changed attention values |
|---|---:|
| Original GPU attention with corrected RoPE | 15,759,898 |
| Ordered kernel with OpenCL rescaling | 57,596 |
| Split score dot product into even and odd sums | 15,145,605 |
| OpenCL exponential for softmax weights | 9,168,992 |
| Discard residual in the denominator sum | 10,865,276 |
| Add the value tile as a separate partial sum | 9,978,866 |
| Ordered kernel with corrected rescaling | 0 |

The last discrepancy was the scalar exponential applied to the old
accumulator when the maximum increases. The CPU uses a different approximation
here than for the vector softmax weights. The lab uses [split constants](rescale.py)
and [paired FP32 arithmetic](rescale.cl) for the 32-interval approximation
observed in the local AArch64 libm. Agreement on these inputs is not a proof
of correctly rounded exponentials for every input. The kernel falls back to
OpenCL exp for very small arguments below −87.

The specialization targets F32 queries and output, F16 keys, values and mask,
32 query heads, eight KV heads, width 64, scale 0.125, one batch and a
multiple of 64 keys. It excludes sinks, soft caps and extra bias inputs.
It is a prefill kernel. CPU generation and other attention shapes remain
outside this result.

## Integer matrix multiplication and runtime

Each 2K prefill still executed 110 batched Q4_0 products, two Q4_1 products
and the Q6_K output projection. The [input sharing change](install-share.py)
reuses packed Q8_0 data across consecutive Q4_0 products consuming the
same activation tensor in a single in-order graph. The cache is cleared
at graph entry. A different tensor, intervening computation or single-column
input prevents reuse. The final build permits intervening metadata views
that do not write data. This assumes the lab's single submission thread
and immutable inputs for the duration of consecutive operations.

| Build | Packs per prompt | Total kernel launches | Packing ms | Attention s | Prefill s |
|---|---:|---:|---:|---:|---:|
| q4attn, ordered arithmetic | 112 | 628 | 162.6 | 20.95 | 34.94 |
| q4share, adjacent nodes | 97 | 613 | 153.0 | 20.97 | 34.69 |
| q4stream, allow views and widen attention loads | 81 | 597 | 133.0 | 21.02 | 35.22 |

All three builds passed 27/27 checks with zero measured logit error and
matched three independent CPU responses. Each 2K prefill used two graph splits,
two explicit event waits and 272 queue finishes. The queue finishes add
synchronization to limit the duration of individual GPU submissions. [Kernel events](results/attention/events.csv)
and [KV placement](results/attention/placement.txt) record the device work.

Times are means of three profiled histories per build. The builds ran in
sequence, some alongside compilation on separate cores. The 31 fewer packs
are repeatable across all three prompts. The final build cut packing time by 18%, saving
about 30 milliseconds per prompt. Total prefill time was essentially
unchanged. Q4_0 event time alone varied from 12.32 seconds on q4attn to
12.55 on q4stream with the same dot kernel. The [earlier CPU-attention hybrid](results/layout/runs.csv) took about
10 seconds with the same number of offloaded layers. Prefer CPU attention
for throughput. The corrected GPU version is useful as a numerical reference.

A [separate Q4_0 sweep](results/attention/nibbles.csv) tested 2,048 rows,
512 columns and inner dimension 2,048 using 32 × 32 output tiles. All
1,048,576 outputs per run matched the original kernel. Each timing takes
the median of five events after two warmups. The median across six trials
was 8.07 ms for the original unpacker, 8.09 ms for a packed byte bias,
8.09 ms for distributing the unpack across four lanes and 8.12 ms with
padded local arrays. The sweep overlapped a host build. No alternative
showed a clear advantage, so the existing unpacker remains active.

## Long-context dispatch

The [original 8K attempt](results/attention/unsplit.txt) completed the first
2,048 tokens. During the next batch Linux reported two GPU hang checks
and recovery for the Rusticl queue. The process aborted with OpenCL event
error −14. The device subsequently passed the three integer dot probes.
The error identifies the failed queue, not the exact instruction or cause.
Do not use the unsliced implementation for long contexts.

A [second attempt](results/attention/partial.txt) limited dispatches only
above 2,048 keys. It failed during the first batch, before that limit took
effect. The GPU recovered and passed all three integer dot probes. Both
failed attempts are excluded from timing and accuracy results.

The revised dispatch splits attention over query rows from the first batch.
It bounds each launch to floor(262,144 / keys) query rows and drains the
queue before each attention call and at the end of each slice. For 2,048,
4,096, 6,144 and 8,192 keys this gives 128, 64, 42 and 32 query rows per
launch, with a shorter last slice when necessary. Slicing leaves each
query's key order intact. The driver and watchdog settings are unchanged.

The [8K API history](results/attention/long.csv) completed in four batches.
All nine logit checks had zero measured error. The independently generated
128-token response matched the CPU and the earlier reference hash.
The lab recorded 2,576 attention launches, 2,640 queue finishes and four
explicit event waits. GPU prefill took **380.36 seconds**, including 323.25
seconds in attention. The [earlier 17-layer run with CPU attention](results/layout/runs.csv)
took 43.80 seconds on the same history. These are separate measurements.
No additional watchdog events appeared during the revised 8K run.
One successful run is insufficient to establish driver stability.

## Reproduction

Use the environment and prompt sets from [the layout study](LAYOUT.md).
The [study script](attention-study.sh) builds the three lab variants and
runs replay, integer timing, independent CPU continuations and the long
test serially. It needs the prior CPU reference hashes in results/layout.
The published measurements were collected in stages. The 512-token replay
experiments preceded the dispatch change. A 512-token replay still uses one
slice. The 2K profiles and completed 8K test use the revised dispatch. The script selects
the earlier arithmetic experiments via diagnostic flags in the final source.

```bash
./attention-study.sh "$MODEL"
python3 -m unittest discover -q
```

The numerical controls are specific to this CPU build, model and driver.
The 8K test covers one API history. Other contexts, models, head dimensions,
drivers and CPU math implementations need independent validation.
