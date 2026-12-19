# Rusticl compatibility and inference experiments

Tested on the same Zenbook A16, Adreno X2-90 and Linux 7.3.8-25-omarchy-ssdtest as the [first study](FINDINGS.md). All rates below are tokens/s. This is a single-machine lab. The regular host uses llama.cpp 5ceda6d and flash attention with 12 threads on CPUs 6–17. The small model is Llama 3.2 1B Instruct Q4_0.

## Upstream

The [clean build](results/followup/stock.txt) of [517de4b](https://github.com/ggml-org/llama.cpp/tree/517de4be6d22b2a9d6612a384d8d4520ba519cd5) still rejected the GPU at subgroup detection. Its OpenCL subtree was identical to the 5ceda6d baseline. [PR #35252](https://github.com/ggml-org/llama.cpp/pull/35252) addresses a separate compiler failure in Q4_K. On Rusticl the original source fails to compile with generic address spaces disabled and the changed source [creates the kernel](results/followup/compiler.txt). This one change does not enable the backend on its own.

The lab module adds a maximum subgroup count check alongside OpenCL C feature detection. It checks for Rusticl, the tested GPU and shuffle support, then queries a compiled probe at 64, 128 and 256 work-items before device registration. A [registration check](results/followup/width.txt) verifies the normal and negative paths. The [simulated rejection](results/followup/fallback.jsonl) completed on CPU. The preflight probe cannot guarantee the width of every specialized kernel. The shared dispatch helper retains a hard assertion on mismatched geometry. In the controller an isolated GPU worker failure before transfer can trigger a retry on CPU. Standalone applications still need a general fallback for failures after placement.

## Prompt processing

[Profiling](results/followup/prefill.csv) at 2048 tokens attributed 85.7% of summed device event time to the Q4_0 matrix multiply. These event totals span warmup and measured work. The first [strided layout experiment](results/followup/strided.csv) fell to 345 tokens/s at 2048. The [microbenchmark](results/followup/tune.csv) compares 16 combinations of workgroup size, tile dimensions, memory layout and local storage precision. It uses a 2048 by 2048 weight matrix, 512 prompt columns and FP32 accumulation. Each row gives the median of five GPU timings after one warmup. Each variant matched 257 CPU reference elements on exactly representable synthetic data. These values do not establish accuracy with arbitrary activations.

The [model sweep](results/followup/tiles.csv) used a 4 by 4 output tile per thread and 256 threads per workgroup, with the original indexing. The baseline uses 4 by 8 and 128 threads. Each tuned value is a mean of three samples from one process. The historical baseline is the median of three process means.

| Local storage | 512 tokens | 2048 tokens |
|---|---:|---:|
| Baseline FP32 | 494.64 | 465.35 |
| 4 by 4 FP32 | 469.08 | 433.76 |
| 4 by 4 FP16 | 527.17 | 460.77 |

Both [FP32](results/followup/tile32.csv) and [FP16](results/followup/tile16.csv) passed 122 supported Q4_0 matmul cases. Both matched the [CPU](results/followup/cpu.txt) text on one 24-token smoke check. That short prompt alone cannot validate the tiled kernel on long prompts. The FP16 variant rounds local operands before FP32 accumulation. Neither variant improved on the baseline at 2048 or reached 700 tokens/s. They remain optional.

[Longer contexts](results/followup/context.csv) used two repetitions per GPU and a separate CPU run with one sample per size and warmup disabled. A previous CPU run overlapped other work and timed out, so it is excluded. Builds ran during part of the GPU sweep. Use these as exploratory results.

| Backend | 4096 tokens | 8192 tokens |
|---|---:|---:|
| CPU | 217.34 | 111.7 |
| OpenCL, original X2 module | 427.41 | 349.34 |
| Vulkan | 603.82 | 464.60 |

The [sustained run](results/followup/sustained.csv) used the original X2 module. Across 16 consecutive 2048-token prompts the mean was 458.71. The first four averaged 462.62 and the last four 459.80. The maximum observed GPU sensor temperature was 62.0 C. The [one-second samples](results/followup/thermal.csv) cover startup and inference, about 87 seconds. The battery reported charging throughout. Battery power is net battery flow, so system watts and energy per token remain unmeasured. This duration does not establish thermal equilibrium.

## Server handoff

[hybrid.py](hybrid.py) runs local authenticated llama-server workers on loopback. It uses the existing completion and slot save/restore endpoints and removes the private state directory at exit. It handles one session at a time. Pass each turn as the full prompt. The controller uses CPU for short inputs or requests with a reusable prefix longer than one token. For independent prompts with at least 2048 new tokens it starts the selected accelerator on demand, transfers prompt state, then generates on CPU. The cutoff comes from the earlier state-transfer tests. Worker startup can outweigh a warm speedup. The default keeps both workers resident after first use. The optional serial mode stops one before loading the other.

[OpenCL](results/followup/turns-guard-2048.jsonl) and [CPU](results/followup/turns-guard-10000.jsonl) produced identical greedy text in all four requests. These are separate process starts with one observation per prompt. The long prompts use repeated words followed by a geography question. The fourth appends a fixed follow-up to the third prompt, independent of generated text. Timing starts after tokenization with the initial CPU worker already running and ends at the first nonempty streamed content. Worker RSS is the sum of process resident sets and can double count shared pages. Module builds on cores 0–5 overlapped part of this exploratory comparison.

| Request | CPU first token, ms | Guarded OpenCL policy, ms | CPU prompt tokens after routing |
|---|---:|---:|---:|
| Short, 6 tokens | 13 | 10 | 6 |
| Cold accelerator, 2054 tokens | 5429 | 16627 | 1 |
| Warm accelerator, 2054 tokens | 5805 | 4683 | 1 |
| Follow-up, 2061 tokens | 24 | 49 | 2 |

The first long prompt included 11.85 seconds to start the GPU worker. The second transfer took 46 ms. The warm improvement applies to this request with its model already resident. CPU decode following warm transfer ran at 98.6 tokens/s over 32 tokens. The controller is an external harness, without concurrent slot management or a public inference endpoint.

## Routed experts

The [lab kernel](lab-kernels/routed.cl) decodes existing split buffers using plain OpenCL operations and reduces partial sums in local memory. It avoids vendor-only instructions. Only supported contiguous weight layouts and FP32 activations are eligible. The [reference tests](results/followup/routed.csv) passed 676 cases with 25 unsupported, including 17 unsupported Q4_K cases. Coverage gained over the initial module includes 161 Q4_K, 21 Q5_K, 21 Q6_K and 38 IQ4_XS cases. Seven Q5_0 cases also passed. [Ordinary matmul checks](results/followup/mat.csv) passed 1235 cases before the later Q5_0 and argsort additions.

[Qualcomm #34622](https://github.com/ggml-org/llama.cpp/pull/34622) already proposes IQ expert kernels upstream. Our scalar implementation is an independent reference experiment. [#30181](https://github.com/ggml-org/llama.cpp/pull/30181) uses the Adreno-specific expert path. Its original dp4a timings do not transfer to this generic path. [#35161](https://github.com/ggml-org/llama.cpp/pull/35161) includes vendor binary GEMMs and a Windows MTP configuration. The original Gemma target and drafter, vendor runtime and compatible kernel library are absent. Neither published improvement was reproduced. See the [earlier #34503 experiment](FINDINGS.md) for a portable change that did work.

### Model placement and timing

[Scheduler excerpts](results/followup/placement.txt) confirm execution of MUL_MAT_ID on OpenCL. The override placed Qwen4 block 39 gate/up IQ4_XS and down Q4_K weights on the GPU. Cascade's actual block 51 up weights are Q5_0, so that experiment moves only the up projection. Both use zero whole GPU layers. The first attempts exposed two incompatible pointer casts in [argsort](patches/argsort.patch). After correction, 49 supported [sorting checks](results/followup/argsort.csv) passed and 52 cases were unsupported.

| Model | Placement | pp64 | tg16 |
|---|---|---:|---:|
| Qwen4 35B | CPU | 105.10 | 25.76 |
| Qwen4 35B | Selected experts on OpenCL | 81.26 | 20.24 |
| Cascade 3 | CPU | 97.42 | 37.33 |
| Cascade 3 | Selected experts on OpenCL | 99.17 | 32.41 |

[Two samples per case](results/followup/experts.csv) with repacking disabled and scheduler logging enabled. These are timing smoke tests. Both splits lost on generation. Cascade's small prompt gain needs replication. Earlier tuned CPU runs used different workloads and settings. For orientation, Qwen4's local CPU matrix with BF16, i8mm and sparse prefix bypass reached 108.0 prompt and 31.1 reply tokens/s. The [Cascade CPU control](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/main/ACCELERATORS.md) reached 101.91 and 44.74. Use the matched controls above for attribution.

The [Qwen4](results/followup/expert-qwen-lab.txt) and [Cascade](results/followup/expert-cascade-lab.txt) 12-token greedy continuations each matched their [Qwen4 CPU](results/followup/expert-qwen-cpu.txt) and [Cascade CPU](results/followup/expert-cascade-cpu.txt) controls byte for byte on one prompt. Automatic loading chose a full read for the first Qwen4 hybrid check. That run was stopped near the memory cap. The successful check explicitly selected mmap. The expert overrides were confirmed in the check traces.

### Memory and Hexagon

[Serial mode](results/followup/serial.jsonl) transferred 2054 tokens with only one loaded worker at a time. After handoff the CPU worker reported 1.78 GiB RSS, versus approximately 2.93 GiB summed worker RSS for the resident OpenCL experiment. This is a snapshot after generation. It excludes completed processes, device allocations outside RSS and peak transfer memory. First content arrived in 17.71 seconds, including accelerator startup and reloading CPU weights.

[Hexagon HTP0](results/followup/turns-htp-2048.jsonl) and [CPU](results/followup/turns-htp-10000.jsonl) used the same b12973 package for both workers. All four 32-token outputs matched their same-package controls. The first long prompt took 873 ms to first content including 608 ms of startup, versus 1707 ms on CPU. The warm long prompt took 275 ms including 11 ms of transfer, versus 1778 ms on CPU. CPU processed one prompt token after restore and generated 116 tokens/s. The repeated-word prompt and single observation limit the conclusion. The b12973 CPU control itself was faster than the 5ceda6d CPU build. Cross-package text differed and comparing the two accelerator timings directly would conflate backend and build effects.
## Reproduce

Start from the [runtime and host build](README.md). Run these sequentially on the lab machine. The build scripts use disposable trees. Only the lab modules contain the experimental changes. Rebuilding the host via stock-build.sh disables the server target until server-build.sh runs again.

```bash
model=/absolute/path/to/small.gguf
./guard-build.sh
./lab-build.sh
./width-check.sh
./server-build.sh
./tile-build.sh tile32
./tile-build.sh tile16
./tune.sh
OPS=MUL_MAT_ID ./ops.sh lab
./stock-run lab test-backend-ops test -b GPUOpenCL -o ARGSORT --output csv
for variant in tile32 tile16; do
    ./stock-run "$variant" test-backend-ops test -b GPUOpenCL -o MUL_MAT -p 'type_a=q4_0,' --output csv
    ./measure.sh "$variant" "$model" ".lab/bench-$variant" -p 512,2048 -n 0 -fa 1 -r 3
    LAB_MODULE="$variant" ./stock-check.sh "$model"
done
for mode in x2 vulkan; do
    ./measure.sh "$mode" "$model" ".lab/context-$mode" -p 4096,8192 -n 0 -r 2 -fa 1
done
./measure.sh cpu "$model" .lab/isolated-cpu --no-warmup -p 4096,8192 -n 0 -r 1 -fa 1
python3 thermal.py x2 "$model"
./server-check.sh "$model" guard
LAB_SIMULATE_WIDTH_MISMATCH=1 ./hybrid.sh "$model" --threshold 1 --backend lab --tokens 8 "The capital of France is"
./hybrid.sh "$model" --serial --tokens 12 "$(printf 'Hello %.0s' {1..2048})The capital of France is"
```

Hexagon requires the local b12973 package and FastRPC paths in hexagon-server. Run `./server-check.sh "$model" htp` only with that stack installed. The MoE benchmarks use paths in expert-bench.sh, one job at a time with a 29 GiB memory cap and no additional swap. For each of qwen and cascade, run the CPU benchmark, the lab benchmark, then both again with the final argument check.

```bash
for m in qwen cascade; do
    ./expert-bench.sh "$m" cpu
    ./expert-bench.sh "$m" lab
    ./expert-bench.sh "$m" cpu check
    ./expert-bench.sh "$m" lab check
done
python3 verify-followup.py
```

The final verification reads the saved sample tables. Running new experiments writes under .lab and leaves published measurements intact.
