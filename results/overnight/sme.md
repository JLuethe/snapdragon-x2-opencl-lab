# Oryon integer block experiment

[sme-block.c](../../sme-block.c) computes a 32 × 32 output from two 32 × 32 signed byte inputs on this device. The left operand uses values from −8 through 7, as in unpacked Q4_0, and the right from −127 through 127. The test checks every signed 32-bit sum against a scalar expression. No quantization scales, weight unpacking, accumulation across blocks or model weights are involved.

Build with Clang using the flags at the top of the file. First run with no arguments under the guard for correctness. Then pass the argument time, pinning the process to one core at a time with taskset. Each row below is a median of six warm rounds with 2,000 calls each. Order reverses between rounds. The cold single invocation is included only in the CSV.

| ns per block | [Core 0](sme-0.csv) | [Core 6](sme-6.csv) |
|---|---:|---:|
| NEON SDOT | 881.26 | 392.91 |
| SME one tile, prepacked | 131.69 | 82.20 |
| SME four tiles, prepacked | 116.09 | 88.49 |
| SME four tiles with scalar packing | 887.91 | 450.02 |
| SME four tiles with NEON transpose | 128.54 | 107.48 |

The NEON transpose packs both sides in groups of four adjacent bytes for SMOPA. Relative to simple packing this reduced the combined median by 85.5% on core 0 and 76.1% on core 6. Four tiles alone did not consistently beat the one-tile loop. These warm-cache timings include streaming-mode transitions, with no frequency lock. The NEON baseline is a direct row dot product, without specialized multirow blocking. This experiment cannot establish a model throughput improvement. Before integration, measure unpacking and per-block scale application on actual tensors.
