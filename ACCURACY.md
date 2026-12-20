# OpenCL accuracy on Snapdragon X2

The original 2K document failed three of nine numerical comparisons at full offload. The
[three-layer split](results/accuracy/tile128-3.csv) passed all nine on that document and
all 18 on the code and reasoning prompts. This is a bounded workaround. Full OpenCL
offload still changes the model's output.

## Reproduction and controls

Llama 3.2 1B Q4_0, same [model and pinned build](X2-RESULTS.md), flash attention enabled,
batch and microbatch both 2,048. Each prompt starts with an empty cache. Compare logits
after prefill, then at eight steps of CPU generation from the imported cache using a fixed
CPU-selected history. Require NMSE below 0.001 **and** the same highest-ranked token.
Each run also requires exact CPU cache round trips for all 24 continuation steps.

| Path | Numerical passes | Top token matches | Both | Worst NMSE |
|---|---:|---:|---:|---:|
| [tile128 full](results/accuracy/tile128-17.csv) | 20/27 | 26/27 | 19/27 | 0.004539 |
| [Q8 rounding on both Q4 formats](results/accuracy/q8both-17.csv) | 19/27 | 27/27 | 19/27 | 0.003437 |
| [Also round Q8_1 block sums](results/accuracy/q8sum-17.csv) | 21/27 | 26/27 | 20/27 | 0.004348 |
| [tile128 four layers](results/accuracy/tile128-4.csv) | 26/27 | 27/27 | 26/27 | 0.001156 |
| [tile128 three layers](results/accuracy/tile128-3.csv) | 27/27 | 27/27 | 27/27 | 0.000548 |
| [tile128 two layers](results/accuracy/tile128-2.csv) | 27/27 | 27/27 | 27/27 | 0.000395 |

The original document again failed NMSE at steps 1, 2 and 4. At step 7 the preferred
token changed even though NMSE passed. With three layers offloaded the worst document
NMSE was 0.000469 and step 7 matched. Four layers missed step 6 on the reasoning prompt.
Partial runs disable opportunistic operation offload. Three layers here means the last
two transformer blocks and output layer. Earlier blocks execute on the CPU. Three prompts
cannot establish general accuracy. We retained the existing service defaults.

One early overlapping Q8 run aborted with OpenCL event error -14 after a process pause.
The cause is unconfirmed. The table uses complete runs only. We ran the full-offload
comparisons sequentially after the abort.

## Prompt throughput

A separate [three-repetition pp2048 benchmark](results/accuracy/speed.csv) averaged 1,302.04 tokens/s
with three layers offloaded and 1,384.01 on the tuned CPU. The split was 5.9% slower.
A full-layer timing control with automatic operation offload disabled reached 746.16.
These timings exclude cache transfer and generation. The full-layer accuracy runs above
had automatic operation offload enabled. For the split use `-dev GPUOpenCL -ngl 3 -nopo 1
-b 2048 -ub 2048 -fa 1` with the tile128 module and tuned CPU backend in llama-bench.

## Identical-input replay

For the first 512 document tokens, read each observed device result, measure the difference,
then replace it with its CPU reference before downstream operations run. All 113 matrix
multiplications per path had byte-identical FP32 activation inputs and matching weight types.
The callback changes scheduling and may prevent fusion. This diagnostic runs separately
from the unmodified evaluation graphs used in the table above.

| Local error (NMSE) | First value projection | First feed-forward output |
|---|---:|---:|
| [tile128](results/accuracy/replay-tile128.csv) | 8.52e-5 | 2.66e-5 |
| [Q4_0 rounding](results/accuracy/replay-q8match.csv) | 6.63e-9 | 2.66e-5 |
| [Both Q4 formats](results/accuracy/replay-q8both.csv) | 6.63e-9 | 1.95e-7 |
| [Rounded block sums](results/accuracy/replay-q8sum.csv) | 6.63e-9 | 2.29e-11 |

The first attention output fell from 1.35e-4 in the [ordinary trace](results/x2/ops-tile128.csv)
to 7.08e-13 after restoring preceding CPU outputs. Much of the discrepancy was already present
before attention. The first two feed-forward down projections use Q4_1. The CPU stores the
scaled Q8_1 activation sum separately in half precision. Reproducing that rounding cut
first-layer down-projection error by over a million times in isolation. The end-to-end
result still failed. The remaining drift may involve many small differences feeding later
quantization decisions. This evidence does not establish a single faulty kernel.
Both rounding patches are diagnostic only.

## Run locally

Use the lab setup and CPU module from [the previous study](X2-RESULTS.md).

```bash
python3 trace-prompts.py "$MODEL" --extra
./accuracy-check.sh "$MODEL" tile128 3
./accuracy-check.sh "$MODEL" tile128 2
# Full offload and the four-layer split currently return 1 for accuracy misses.
./accuracy-check.sh "$MODEL" tile128 17
./accuracy-check.sh "$MODEL" tile128 4
for mode in q8both q8sum; do
    ./variant-build.sh "$mode"
    ./accuracy-check.sh "$MODEL" "$mode" 17
done
for mode in tile128 q8match q8both q8sum; do
    LAB_REPLAY=1 LAB_OP_TRACE=1 ./trace-handoff.sh "$MODEL" "$mode" .lab/document-2048.txt >".lab/accuracy/replay-$mode.csv"
done
python3 check-accuracy.py .lab/accuracy
```

The shell check returns 0 on a clean suite, 1 on measured disagreements and 2 on
incomplete device runs. Run `python3 check-accuracy.py` to audit the published data.
