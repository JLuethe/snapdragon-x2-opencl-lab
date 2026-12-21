# X2 weight layout, synchronization and attention

The [follow-up study](ATTENTION.md) corrected the two sources of GPU drift identified here.

**Keep the original weight layout and CPU attention.** The useful change in this
round was skipping redundant OpenCL waits. On Llama 3.2 1B Q4_0, the count fell
from 85 to 33 per 2,048-token prompt with unchanged logits on the three histories.
Moving attention to the GPU reduced data transfers much further, but changed
the generated text on one of the three histories.

These are private builds of the [corrected arithmetic backend](GEMM.md) on
one Zenbook A16 with Adreno X2-90, native Linux (7.3.8-25-omarchy-ssdtest) and Mesa Rusticl. The unpatched
libclc warning remains. The stock backend still needs the compatibility fixes.
No system driver or default model configuration changed.

## Where the answers diverge

All rows request 17 layers (16 transformer blocks and output). The scheduler
can still route operations to the CPU. We compared document, code and reasoning
prompts with a 12-thread CPU reference, restored the prefill state on CPU,
then checked the prefill logits and eight continuation steps per prompt.
Each check requires normalized mean squared error below 0.001 and the same
highest-scoring token. We also generated independently on CPU from each
state until end of generation or 128 tokens.

| RoPE | Flash attention and KV | Module | Graph splits | Explicit waits | Checks | Identical responses |
|---|---|---|---:|---:|---:|---:|
| CPU | CPU | q4exact | 66 | 85 | 27/27 | 3/3 |
| CPU | CPU | q4idle | 66 | 33 | 27/27 | 3/3 |
| CPU | CPU | q4layout | 66 | 33 | 27/27 | 3/3 |
| CPU | CPU | q4mixed | 66 | 33 | 27/27 | 3/3 |
| GPU | CPU | q4exact | 34 | 86 | 21/27 | 2/3 |
| CPU | GPU | q4exact | 66 | 104 | 18/27 | 2/3 |
| GPU | GPU | q4exact | 2 | 9 | 20/27 | 2/3 |

[Per-prompt results and response hashes](results/layout/runs.csv) ·
[Kernel events](results/layout/events.csv) · [Placement](results/layout/placement.txt)

The combined GPU path reduced OpenCL buffer reads plus writes from
688,378,884 to 25,719,812 bytes per prompt. These counts measure API payloads
on a shared-memory machine. They exclude CPU state restoration and generation.
The document responses shared 101 tokens before diverging. With only one
of the two stages on GPU they shared seven. The reasoning response ended
after six tokens, so these three cases offer limited evidence.

In a [separate replay](results/layout/gpu-replay.csv) on the first 512 document
tokens, each observed output was compared and replaced with its CPU reference
before downstream use. Of 279 operations, all 113 matrix products matched
with byte-checked activations. The only differences were 32 rotary embeddings
(maximum NMSE 2.36 × 10⁻¹¹) and 16 flash-attention operations (1.16 × 10⁻¹²).
The first was the layer-zero query rotation. Replay isolates small local
differences. The placement tests show that either GPU route can fail the
end-to-end check. They do not isolate a specific compiler or math function.

## Reducing synchronization

[q4idle](queue-idle.h) remembers a completed in-order queue after a successful
blocking read, blocking write or explicit fence. A new submission invalidates
the record. A generation counter prevents an older completion from overwriting
a newer submission. The [installer](install-idle.py) wraps the direct enqueue
sites in the pinned lab module. This experiment assumes private queues and a
single submission thread. External submissions, concurrency and out-of-order
queues need separate handling before wider use.

The optimization removed 52 of 85 explicit clWaitForEvents calls (61%).
It left 49 reads, 18 writes and 308 kernel launches per prompt. Blocking
transfers still synchronize. Fewer waits alone cannot establish a speedup.

At 8,192 tokens on the API history, [q4idle](results/layout/confirm.csv)
and [q4mixed](results/layout/mixed8k.csv) each
passed all nine logit checks with zero measured error and matched the
128-token reference response. Waits fell from 340 in the
[prior q4exact run](results/gemm/runs.csv) to 132 with the same transfer
counts. This is one long-context check.

## Integer instructions and weight access

The [device probe](dot-probe.cpp) found cl_khr_integer_dot_product. Rusticl
reported acceleration for signed, unsigned and mixed packed 4×8-bit dots,
and no acceleration flags for the vector forms. It did not advertise
cl_qcom_kernel_cooperative_matrix. That limits what this OpenCL stack exposes.
It does not settle what the silicon can do with a different driver.

All 65,536 comparisons in each of three deterministic probes matched the host.
Mesa's IR3 disassembly contained dp4acc in the [signed packed](results/layout/packed.txt),
[signed vector](results/layout/vector.txt) and [unsigned × signed](results/layout/mixed.txt)
programs. This verifies code generation for those probes only.

* **q4layout** stages a [16 × 16 transpose](weight-order.cl) of Q4_0 blocks
  and scales at load time so adjacent output rows can read adjacent blocks.
  It retains the original layout for vectors and fallback paths. Four layers
  reordered 21 tensors (97.875 MiB extra, 21–22 ms in the reorder calls).
  At 17 layers that grew to 110 tensors (504 MiB extra, 136 ms).
  These are extra buffers and load-time calls, excluded from prompt timing.
* **q4mixed** keeps one copy. The [kernel transformation](install-mixed.py)
  leaves nibbles unsigned, uses a packed mixed-sign dot and subtracts eight
  times the activation sum once per block. The signed sum fits in the unused
  16 bits beside the activation scale. This changes only batched Q4_0.
  [Direct tests](results/layout/direct.csv) matched 26,331 scalar outputs
  including Q4_1 and single-column controls.

## Prompt throughput

The [unprofiled benchmark](results/layout/bench.csv) uses 2,048 tokens in
one batch, 12 CPU threads pinned to cores 6–17, CPU attention and three timed
samples per invocation. Values below are mean tokens/s. Each comparison uses
the control runs listed alongside it.

| Experiment | Layers | Original layout with q4idle | Alternative |
|---|---:|---:|---:|
| Transpose, ABBA | 4 | 796.9 | 775.9 |
| Transpose, one pair | 17 | 197.2 | 197.2 |
| Mixed sign, separate rounds | 4 | 796.9 | 765.6 |
| Mixed sign, two alternating pairs | 17 | 202.9 | 217.8 |

The transpose consumed memory without a repeatable gain. For mixed sign
the 17-layer run means were 224.9 vs 189.4 and 210.7 vs 216.4.
The direction reversed. At four layers both mixed runs had a slow middle
sample near 640 among samples above 820. Keep all samples and treat the
apparent gain at full depth as provisional.

The separate [synchronization comparison](layout-control.sh) ran CPU,
q4exact, q4idle, q4exact, CPU in that order. The two CPU runs averaged
1,318 tokens/s. At four layers q4idle reached 755, between the two q4exact
runs at 786 and 696. This is insufficient evidence of a throughput gain.

## Additional architectures

We used the same CPU library and 12 cores for both sides, mmap, no repacking,
CPU KV, no opportunistic offloading, two timing samples per test and a
separate greedy continuation of “The capital of France is” capped at 32 tokens.
Rates are CPU → hybrid tokens/s. The timing runs include scheduler logging.

| Model | Verified placement | Prompt 128 | Generation 16 | Same text |
|---|---|---:|---:|---|
| Qwen3-VL 8B Q4_K_M, text only | q4idle, four layers | 99.4 → 90.3 | 29.1 → 7.3 | No |
| Qwen4 35B-A3B IQ4_XS | fast, block 39 gate/up/down experts | 105.8 → 110.6 | 33.0 → 20.4 | Yes |
| Nemotron Cascade 3 Q4_K_M | fast, block 51 up experts | 124.6 → 108.2 | 47.5 → 33.3 | Yes |

[Scheduler nodes and output hashes](results/layout/models.csv) confirm execution
in both completion and benchmark processes. For the MoE models, requesting
the same tensor placement with q4idle left expert products on CPU. Those
attempts are excluded. The separate [fast module](fast-build.sh) supports the
selected expert types. Neither MoE test validates the new dense Q4_0 kernel.
Qwen4 prompt samples overlap. The small mean advantage needs replication.
Qwen3-VL outputs first differed at byte nine. A single different continuation
does not measure answer quality or establish which operation caused it.

## Reproduction

Use the [GEMM study environment](GEMM.md), its prompt sets, the fast expert
module and local model locations in [layout-models.sh](layout-models.sh).
Run serially on the lab machine. The model checks require 32 GiB available,
a user systemd session and cores 6–17. The exporter replaces the tracked
measurements. A missing GPU node, incomplete run or changed CPU control
within the handoff suite stops export.

```bash
./layout-study.sh "$MODEL"
python3 -m unittest discover -q
```

The [driver](layout-study.sh) groups the experiments for reproduction.
The original runs were launched in stages and reused the previous q4exact
control and the model CPU runs. Some profiling overlapped compilation.
Use the dedicated benchmark samples for throughput comparisons.

## Explicit events and integer dot timing

Run bash dot-events.sh with the lab guard and staged headers. This focused test accumulates 32 signed four-byte dot products per output at 65,536 independent locations. It checks one dispatch against a CPU oracle before running twelve dependent dispatches per condition. Both policies use a single profiled in-order queue. One drains after each dispatch. The other supplies a predecessor event and waits once on the final event. The in-order queue already preserves ordering, so the comparison measures batched waiting including event overhead.

[Six warm rounds](results/dot-events.csv) alternate forward and reverse condition order. Median duration for twelve commands in µs follows. Host timing excludes result download. Device time sums profiled command intervals.

| Input | Wait policy | Host | Device |
|---|---|---:|---:|
| Vector | Each |2022.7|290.1|
| Vector | Final |681.3|268.0|
| Packed | Each |1853.4|336.6|
| Packed | Final |738.6|313.2|

All outputs matched. The packed form had no consistent advantage on this workload. Event chaining shortened median host elapsed time by 60–66% here. This cannot establish actual instruction utilization, model speedup or permission to skip CPU reads and buffer-lifetime fences. Peak 37.0°C for execution and 43.2°C for compilation.
