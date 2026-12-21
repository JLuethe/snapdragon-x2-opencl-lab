# SME Q4_K and IQ4_XS with Q8_K inputs

The tile consumes real Q8_K superblocks including the FP32 scale and 16 signed partial sums. It reconstructs the six-bit scaling fields from Q4_K or IQ4_XS, uses four ZA tiles for 32 by 32 integer products and accumulates integer scale and minimum contributions over 256 values. For Q4_K the minimum term must be subtracted **before** adding the dot term in each superblock to match the ARM single-row kernel.

The initial reference test omitted ggml_cpu_init and produced invalid comparisons. After initialization, applying the dot term first still changed 463 of 1,024 outputs on the first tile. Reversing those two operations gave zero differing values across [24,576 outputs](results/sme-k.csv) including zero rows, four seeded trials at each inner dimension 256, 1280 and 2304, both formats. This is numerical equality on these inputs, without a signed-zero bit comparison.

The isolated b12973 Qwen2.5 1.5B Q4_K_M run dispatched Q4_K in the model and produced matching eight greedy IDs on a 64-ID fixture against the unrepacked control. The IQ4_XS path has tile coverage only.

| CPU mode | Mean prompt tokens/s |
|---|---:|
| Unrepacked |44.97|
| SME Q4_K |53.15|
| Upstream repacking |76.02|

[Three repetitions per mode](results/sme-k-model.csv), pp128 on cores 0–3, utilization clamp 380. Fixed order, generation disabled. SME improved unrepacked throughput by 18.2% but trailed repacking by 30.1%. Retain the upstream default. The module changes only contiguous aligned 2D matmuls. It leaves single-token decoding on the regular path.

## Reproduction

Use the original b12973 environment, V1 build and H HexEngine lab. The model path in the wrapper points to the local Qwen2.5 fixture. The build creates a new module directory and refuses to overwrite one.

```sh
bash sme-k-module.sh build
bash sme-k-module.sh gate
bash sme-k-module.sh bench
python3 sme-k-report.py
```
