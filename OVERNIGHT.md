# X2 overnight results · December 19–20, 2026

**Neither CPU sweep completed its reverse pass.** The samples below
document partial runs on Llama 3.2 1B Q4_0. They cannot establish a winning
build or thread count.

| Sweep | Saved runs | Stop condition |
|---|---:|---|
| [Original](results/overnight/original.csv) | 13 of 82 | A CPU sensor reached 95.4°C, above the 95°C cutoff. |
| [450% CPU quota](results/overnight/quota.csv) | 35 of 82 | The 18-thread, 16,384-token run stopped at 00:50 PST after ten minutes. Peak temperature was 76°C. |

The second stop coincided with the per-run timeout. The original error message
combined power, temperature and time in one check. Both CSVs contain three
prompt samples per completed run in tokens/s and sampled peak temperatures.
Only 512-token jobs include a separate 64-token generation test at zero depth.
Blank generation cells mean the test was omitted. Interrupted runs are excluded.

## Upstream compatibility

The December 20 [stock check](results/overnight/upstream.txt) at
[3b72f5d](https://github.com/ggml-org/llama.cpp/commit/3b72f5d9390999bf31b2484505f71a2c08d704c5)
built the host module. The argsort pointer casts and Q4_K address space
still failed OpenCL compilation. Subgroup detection rejected the X2-90,
so the operation tests were skipped. All four [queued patches](UPSTREAM.md)
applied independently in a temporary Git index on the same revision.
That check does not exercise the patched kernels.

## CPU experiment design

This is a targeted sweep of 41 configurations, not a full factorial design.
The first sweep stopped at 95.4°C after 13 runs. Its files are in
.lab/night-original. A fresh 82-run comparison runs under a 450% CPU
service quota with a 25-second break and a starting temperature below 58°C.
The quota caps aggregate CPU time at 4.5 cores. Thread counts describe
workers, not unrestricted performance. Do not pool the two sweeps.
Each benchmark stops on loss of external power, a sample of 95°C or more,
or its ten-minute timeout. The transient CPU unit expires after five hours.
These are local experiment limits. The laptop must stay awake.

## Supporting checks

- [x] Run all 31 existing tests.
- [x] Check saved CPU and GPU response hashes and launch counts for the final attention build.
- [x] Calculate attention and Q4 matrix shares at 2K and 8K.
- [x] Estimate throughput with 2×, 4× and zero-cost attention, holding other times constant.
- [x] Verify the existing PR and compatibility timers are scheduled.

## Overnight stretch goals

Run `python3 stretch.py` to regenerate the offline checks. The [results](results/overnight/stretch.md)
use saved measurements. Live accelerator work remains supervised after the
watchdog recoveries and thermal stop.

1. Share KV across four query heads. Host loop-order prototype passed 32 synthetic cases (python3 kv-sharing.py). GPU validation remains open.
2. Optimize flash-attention tiling. Compare query rows and launch counts.
3. Reduce the 2,640 finishes at 8K. Separate pre-launch drains from slice finishes.
4. Investigate GPU memory bandwidth utilization against the streaming baselines.
5. Optimize integer matrix multiplication. Compare unpacker timing and correctness.
6. Expand GPU accuracy to more 8K histories. Validate the three token fixtures first.
7. Isolate Qwen3-VL divergence. Check the first changed byte and collect logit margins next.
8. Repeat Qwen4 expert benchmarks. Use CPU/GPU/GPU/CPU order and verify placement.
9. Extend Hexagon precision tests beyond the earlier 16K and 32K checks.
10. Prepare upstream contributions. Check each pending patch against the cached upstream tree.

## Cascade follow-on

The [GGUF Precision Lab fix](https://github.com/JLuethe/gguf-precision-lab/commit/b99918cc305c81e0bfbbce112fbf1de5cc4278d4)
recognizes trailing unit axes on key and value projections. Three local
Cascade GGUF headers yielded six attention layers and 6,144 FP16 KV bytes
per token. The [54 memory scenarios](results/overnight/cascade-fit.csv)
cover three files, three context lengths, three RAM budgets and two
repacking settings. They estimate fit. Recurrent state and runtime buffers
still need headroom.

The automatic reference check was deferred when the CPU sweep stopped.
On December 20 both saved V1 reference files (code and wiki) matched the
SHA-256 values in the local manifest during a separate manual check.
The V2 preview and five offline tests ran without a conversion or new inference.

## Local commands

The scripts assume the lab machine’s CPU sensor and power-supply paths,
18 cores, systemd user services, local model files and existing .lab builds.
The optional Cascade scripts use a sibling GGUF Precision Lab checkout
and the existing V1 and V2 research directories. Raw logs remain local.
The published CSV files contain selected measurements only.

```bash
systemctl --user status x2-night-cpu x2-night-report x2-night-cascade
python3 morning.py
systemctl --user stop x2-night-cpu
```

Resume a stopped CPU sweep with `./overnight.sh "$MODEL"` using the same
GGUF. Completed runs are skipped. Start `./night-report.sh` separately to
refresh the summary file, or run `python3 morning.py` on demand.

The Cascade cache fix and 54 memory scenarios were checked locally.
The x2-night-cascade service waits for both CPU passes to finish, then
checks the two saved V1 reference files against their manifest. It skips
the disk-intensive step if the CPU sweep stops early. No conversion or
new accelerator launches are part of these stretch jobs.

## Recovery audit and proposed shorter sweep

The [reconstructed schedule](results/overnight/recovery.csv) has zero duplicate IDs and zero matched forward/reverse pairs in either sweep. There are 69 missing runs in the original sweep and 47 under the quota. The [timestamps](results/overnight/recovery.json) come from the original local checkpoint files, the incomplete output and the final report. The quota report was written 600 seconds after the incomplete file opened. That supports the timeout explanation.

The [original](results/overnight/original.svg) and [quota](results/overnight/quota.svg) plots show sensor peaks and prompt speed against elapsed minutes. Multiple settings change together, so neither trace isolates throttling. Ten original and eleven quota samples reached at least 80°C. These historical runs predate the lower cutoff.

The longest observed sums for three timed prompt passes under quota were 6.37, 46.20, 124.68, 186.45 and 388.48 seconds for 512 through 16384 tokens. These are lower bounds for planning wall time. They exclude startup, warm-up, generation and cooling. No estimate is available for the interrupted 18-thread configuration. For 512 and 2048 only, budget 120 and 240 seconds per job and stop on timeout. The [proposed order](results/overnight/paired-order.json) pairs six and eight threads at each length before moving on. It is a schedule, with no new measurements.

Run `python3 recover_sweeps.py` from this directory with the original .lab/night and .lab/night-original files to recreate the audit.
