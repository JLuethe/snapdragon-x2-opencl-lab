# Snapdragon X2 timing ledger

Compare only within a table. Rates are tokens/s. The December 19 group spans different builds.
The throughput tables use separate quality checks. The streaming tables require matching continuations.

## Qwen2.5 1.5B Q4_K_M · pp512 · depth 0 · local token IDs · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| HexEngine | 9ce915e+cleanup | 3309.90 | 3309.2 3317.9 3302.6 | 62/64 diagnostic |

## Qwen2.5 1.5B Q4_K_M · tg64 · depth 64 · local token IDs · new process

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| HexEngine | 9ce915e+cleanup | 182.63 | 183.5 182.0 182.4 | 62/64 diagnostic |

## Llama 3.2 1B Q4_0 · pp2048 · depth 0 · Dec 19 · llama-bench · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| Hexagon · CPU attention | 59b716523 | 2875.49 | 2877.63 2879.18 2869.67 | unscored |
| OpenCL · tile128 | 5ceda6d | 731.50 | 750.27 739.938 704.284 | unscored |
| Oryon CPU | 5ceda6d | 1406.46 | 1442.7 1408.87 1367.82 | unscored |
| Vulkan | 5ceda6d | 686.03 | 698.983 675.594 683.524 | unscored |

## Llama 3.2 1B Q4_0 · pp4096 · depth 0 · Dec 19 · llama-bench · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| Hexagon · CPU attention | 59b716523 | 1808.80 | 1847.4 1809 1770 | unscored |
| OpenCL · tile128 | 5ceda6d | 640.71 | 642.047 648.254 631.822 | unscored |
| Oryon CPU | 5ceda6d | 983.87 | 999.251 978.521 973.832 | unscored |
| Vulkan | 5ceda6d | 612.09 | 618.236 623.579 594.452 | unscored |

## Llama 3.2 1B Q4_0 · pp512 · depth 0 · llama-bench 12 threads · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| CPU stock | 5ceda6d | 924.05 | 923.953 922.89 925.32 | unscored |
| CPU tuned | 5ceda6d | 1989.68 | 1988.72 1997.79 1995.93 1976.17 1990.38 1989.09 | unscored |

## Llama 3.2 1B Q4_0 · pp512 · depth 0 · local token IDs · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| HexEngine | 9ce915e+cleanup | 5155.47 | 5153.5 5141.6 5171.3 | 62/64 diagnostic |

## Llama 3.2 1B Q4_0 · tg32 · depth 0 · Dec 19 · llama-bench · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| Hexagon · CPU attention | 59b716523 | 89.07 | 80.0893 93.3602 93.7678 | unscored |
| OpenCL · tile128 | 5ceda6d | 61.43 | 62.4116 61.3499 60.5163 | unscored |
| Oryon CPU | 5ceda6d | 172.49 | 172.498 172.377 172.587 | unscored |
| Vulkan | 5ceda6d | 98.94 | 113.667 91.614 91.5414 | unscored |

## Llama 3.2 1B Q4_0 · tg64 · depth 0 · llama-bench 12 threads · warm

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| CPU stock | 5ceda6d | 174.49 | 174.118 174.364 175 | unscored |
| CPU tuned | 5ceda6d | 172.87 | 174.215 174.043 163.89 175.083 174.884 175.079 | unscored |

## Llama 3.2 1B Q4_0 · tg64 · depth 64 · local token IDs · new process

| Backend | Build | Mean | Samples | Accuracy |
|---|---|---:|---|---|
| HexEngine | 9ce915e+cleanup | 259.73 | 257.3 260.7 261.2 | 62/64 diagnostic |

## Paired streaming after a 512-token prompt

The first 65 generated tokens matched across all three rounds for each structured prompt. These are scoped continuation checks. Separate fixed-history tests found numerical differences.

Each process warmed up once. Ready and first-token latencies are medians in ms. Streaming covers the next 64 tokens. CPU and HTP used 12 host threads with a utilization clamp. HexEngine used native scheduling. CPU variability makes peak-speed comparisons unreliable.

[Inputs, measurements and scheduling](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/ebd0437/results/paired.md) · [Accuracy investigation](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/6132c4d/results/precision.md)

### Llama 3.2 1B Q4_0

| Configuration | Ready | First token | Median tokens/s | Range |
|---|---:|---:|---:|---:|
| HexEngine sketch | 268.2 | 99.6 | 210.1 | 199.1–211.4 |
| HexEngine full INT8 | 126.9 | 101.0 | 164.5 | 163.7–164.9 |
| CPU Q8 KV | 389.1 | 853.3 | 96.0 | 7.9–98.7 |
| HTP0, CPU attention | 451.0 | 156.8 | 44.1 | 42.3–46.6 |
| CPU F16 KV | 397.5 | 698.5 | 34.2 | 22.5–90.3 |

### Qwen2.5 1.5B Q4_K_M

| Configuration | Ready | First token | Median tokens/s | Range |
|---|---:|---:|---:|---:|
| HexEngine sketch | 310.2 | 155.4 | 158.2 | 158.0–158.6 |
| HexEngine full INT8 | 167.3 | 156.7 | 132.1 | 128.2–132.6 |
| CPU Q8 KV | 769.8 | 1344.8 | 74.0 | 73.2–75.6 |
| CPU F16 KV | 775.3 | 1178.4 | 46.3 | 12.6–69.7 |
| HTP0, CPU attention | 622.2 | 194.8 | 32.1 | 31.0–32.3 |
