# How far can OpenCL offload go without changing the answer?

**The four- and 15-layer hybrids each passed all 108 numerical and preferred-token checks.**
All 96 continuation comparisons had zero measured error. The 12 prefill comparisons
had small differences with a peak NMSE of 0.000239. The threshold remained 0.001.
This is an opt-in diagnostic profile. The existing service defaults are unchanged.

| Profile | Original 2K | New 2K | New 4K | New 8K |
|---|---:|---:|---:|---:|
| tile128 · 3 layers | [27/27](results/accuracy/tile128-3.csv) | 27/27 | 27/27 | 26/27 |
| tile128 · 4 layers | [26/27](results/accuracy/tile128-4.csv) | 27/27 | 27/27 | 25/27 |
| q4cpu hybrid · 4 layers | [27/27](results/scaling/q4cpu-4-mm.csv) | 27/27 | 27/27 | [27/27](results/scaling/q4cpu-4-extra-mm.csv) |
| q4cpu hybrid · 15 layers | [27/27](results/scaling/q4cpu-15-mm.csv) | 27/27 | 27/27 | [27/27](results/offload/q4cpu-15-extra-mm.csv) |

[Initial counts and maximum errors](results/scaling/summary.csv) · [Placement logs](results/scaling/placement.txt)

The four layers include the final three transformer blocks and output. OpenCL handles
matrix products and some auxiliary operations. The CPU handles normalization, rotary
embeddings, attention, gating, and subsequent generation. The original configuration
used a different routing policy and different kernels. The comparison measures their
combined effect. The API token change and graph error on 8K both disappeared.

The 15-layer trial starts offload at transformer block 2, after the two Q4_1 down
projections. Its recorded metrics matched the four-layer trial on all three original
prompts and in the [extended study](OFFLOAD.md). This placement used 662.51 MiB of OpenCL model buffers and 144 graph splits,
compared with 303.43 MiB and 34 splits at four layers. The layer count refers to weight
placement. The graph still uses both processors.

**Speed remains a limitation.** The four-layer hybrid averaged [428.83 prompt tokens/s](results/scaling/profile.json)
over three 2K trials, versus [1,384.01 on CPU](results/accuracy/speed.csv) in the earlier run.
The test excludes handoff and generation. Both the kernel and placement changed, so this
does not isolate transfer cost. Use the tuned CPU for speed. Independent response tests for the revised four-layer hybrid are in the [follow-up study](OFFLOAD.md).

## Accuracy criteria and controls

The [previous three-layer result](ACCURACY.md) covered three 2,048-token prompts.
We added three prompt families based on the llama.cpp API, benchmark documentation and
graph implementation. Each uses a fixed question and increasing amounts of source material
at 2,048, 4,096 and 8,192 tokens. [Input hashes](results/scaling/input.txt) identify the
nine new histories. Different lengths within each family share text.

We kept the Llama 3.2 1B Q4_0 model, 12 threads, 2,048-token microbatches, flash attention
and the [original accuracy threshold](ACCURACY.md). Each history starts with empty caches.
One check compares the prefill logits and eight compare CPU continuation logits after
state transfer. The history follows CPU-selected tokens. A pass requires both NMSE below
0.001 and the same preferred token. An independent CPU cache round trip must match exactly.
These are fixed-history checks, with no claim about longer free-running generations.

On the new prompts, [three-layer tile128](results/scaling/tile128-3-extra.csv) passed 80/81.
At 8,192 tokens on the API prompt, step 3 changed from token 734 to 2082 even though
NMSE was only 0.000142. The [four-layer baseline](results/scaling/tile128-4-extra.csv) also
missed that token and exceeded the error threshold on graph step 6.

## What causes the drift?

![Layer-by-layer residual error and the effect of restoring CPU outputs](results/scaling/layers.svg)

The [layer measurements](results/scaling/layers.csv) use the first 512 document tokens.
The ordinary run measures error propagated through the graph. The intervention measures
each residual before replacing the output of layers 3, 7 and 11 with the CPU value.
Each following group of four layers starts from the CPU residual. Graph callbacks can
change fusion. These results are diagnostic and separate from the handoff suite.

* CPU-style Q4 reduced first-layer residual NMSE from 4.86e-5 to 8.38e-6. By layer 7,
  its cumulative error exceeded tile128 on this input.
* Resetting the residual after layer 11 reduced layer 12 NMSE from 3.27e-5 to 1.51e-7.
  The next two layers reached 2.97e-6 and 1.21e-5. Both incoming drift and fresh differences
  within each group matter. Rounding can move an activation across a quantization boundary.
* Layer 15 retains only the selected token, so its residual covers 2,048 values versus
  1,048,576 in earlier layers. The chart omits it. The traces include an inactive embedding
  placeholder (`node_1`) whose storage varies across passes. Use the selected `embd` row.

## CPU-compatible block arithmetic

The [OpenCL kernel](q4-cpu.cl) replaces the lab's batched Q4_0 and Q4_1 prefill kernels.
It quantizes activations in groups of 32 with nearest-even rounding, forms an integer dot
per block, then applies the half-precision scales with a fused multiply-add. Q4_1 stores
the rounded scaled sum separately for its offset term. It uses four-component dot products
and the existing 128-thread workgroup.

The [standalone test](results/scaling/vector.csv) matched all 26,130 scalar outputs using
the actual Arm CPU Q8 quantizers and a C++ block reference. Cases include zero blocks,
rounding ties, offsets, partial 64×64 tiles and inner dimensions 32, 2,048 and 8,192.
This checks the implemented arithmetic on finite inputs in the tested range.

In model replay, the harness restores CPU values after each observed operation and verifies
every matrix multiplication's activation input byte for byte. All 107 batched Q4_0
projections matched CPU output exactly with the new kernel. The two Q4_1 projections
retained small differences (NMSE 4.63e-14 and 1.80e-14). Three final single-row Q4 operations
and the Q6_K output use other kernels. Initial logits can still differ.

| Module | Ordinary | Restore every four layers | Identical-input replay |
|---|---|---|---|
| tile128 | [trace](results/scaling/tile128-00.csv) | [trace](results/scaling/tile128-01.csv) | [trace](results/scaling/tile128-02.csv) |
| q4cpu | [trace](results/scaling/q4cpu-00.csv) | [trace](results/scaling/q4cpu-01.csv) | [trace](results/scaling/q4cpu-02.csv) |

## Reproduction

Use the pinned [lab setup](X2-RESULTS.md), tuned CPU, guard and tile128 builds, and package
tokenizer. Run sequentially with MODEL set to the same local GGUF.

```bash
python3 trace-prompts.py "$MODEL" --extra
python3 extra-prompts.py "$MODEL"
./variant-build.sh q4cpu
./check-q4-cpu.sh
./trace-blocks.sh "$MODEL" tile128
./trace-blocks.sh "$MODEL" q4cpu
# These two controls return 1 for measured misses.
LAB_EXTENDED=1 ./accuracy-check.sh "$MODEL" tile128 3
LAB_EXTENDED=1 ./accuracy-check.sh "$MODEL" tile128 4
LAB_CPU_NORM_ATTN=1 ./accuracy-check.sh "$MODEL" q4cpu 4
LAB_CPU_NORM_ATTN=1 LAB_EXTENDED=1 ./accuracy-check.sh "$MODEL" q4cpu 4
LAB_CPU_NORM_ATTN=1 ./accuracy-check.sh "$MODEL" q4cpu 15
./split-profile.sh "$MODEL"
python3 scaling-report.py
```

Raw local runs go under `.lab/accuracy` and `.lab/scaling`. The last command checks and
regenerates summaries from the published data. The `-mm` suffix denotes the selective
OpenCL filter. It excludes RMS normalization, rotary embeddings, flash attention and
the listed gating operations. KV storage stays on CPU and automatic operation offload is
disabled. Matrix multiplication and supported auxiliary operations can still run on GPU.
An initial filter that rejected all non-matrix operations also rejected required views
and triggered a scheduler assertion. That incomplete trial is excluded.
