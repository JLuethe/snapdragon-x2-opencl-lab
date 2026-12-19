# OpenCL on Snapdragon X2 under native Linux

These results are from one ASUS Zenbook A16, kernel `7.3.8-25-omarchy-ssdtest`, Mesa 26.3.1 and the Adreno X2-90. The [SSD experiment](https://github.com/JLuethe/A16-Snapdragon-SSD-Fix) changed IOMMU behavior. We have no kernel A/B for GPU performance. The data below measures this installation only.

## Can a published optimization work on Mesa?

Yes for the GQA-3 decode path in [llama.cpp #34503](https://github.com/ggml-org/llama.cpp/pull/34503). The [verified GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/tree/5ab33fa94d1d04e903623ae72c95d1696f09f9e8) is Llama 3.2 3B Instruct Q4_0. The PR reports the family and quantization. The exact original GGUF hash is unknown.

| Round | Lab baseline | With #34503 |
|---|---:|---:|
| 1 | 13.03 | 20.45 |
| 2 | 11.53 | 20.37 |
| 3 | 12.76 | 20.62 |
| Median of all nine samples | 12.81 | 20.43 |

Each round reports the mean of three tg64 samples in tokens/s at depth 4096 and FA on. Order AB, BA, AB. The median improved by 59.5%. All 29 layers offloaded. [Raw JSON](results/pr34503). The control also requires the Rusticl compatibility changes. This is a Linux adaptation on 5ceda6d, with the PR diff applied locally. Upstream reported 2.12x on a different base. The image path excludes head size 128, so this targets the ratio-three change. Other builds ran during some samples and power and clocks were uncontrolled. The result is exploratory.

[PR #30181](https://github.com/ggml-org/llama.cpp/pull/30181) measures an Adreno MoE path for Qwen3.5 35B Q4_K_M. The generic module rejects Q4_K MUL_MAT_ID. [PR #35161](https://github.com/ggml-org/llama.cpp/pull/35161) used a Windows ARM vendor runtime, kernel library 0.0.15, Gemma 4 31B QAT and its MTP drafter. The vendor kernels require unsupported extensions, including Qualcomm extra vector types. Neither workload is reproducible on the current generic module. This does not imply their techniques are impossible to port.

## Correctness findings

- The stock backend checks extension names and misses the advertised OpenCL C feature. Core subgroup support alone cannot guarantee shuffle support or a kernel's execution width.
- [Isolated compiler test](results/validation/address.txt) reproduces the address-space error with no llama.cpp runtime changes. The input is global unsigned bytes. The [one-line fix](patches/address-space.patch) preserves that type, and the scale reads mask each byte before shifting.
- The FP16 probe uses 128 work-items per group. The Q4_0 kernel [reported](results/validation/subgroups.txt) 64 lanes and 1, 2 and 4 subgroups for 64, 128 and 256 work-items. This says nothing about arbitrary other kernels. The guard module checks width and count at the shared dispatch helper for groups whose first dimension is at least 64. A mismatch stops that experiment. Automatic CPU fallback would require checking eligibility before graph placement.
- Rusticl does not support non-uniform workgroups on this installation. A block count indivisible by 64 triggered CL_INVALID_WORK_GROUP_SIZE at repack.cpp. [Exact-size conversion](patches/uniform.patch) lets the implementation choose the local size on these tails without padding the buffer.
- With repacking fixed, the [filtered reference comparison](results/validation/before-moe.csv) found 60 Q4_0 routed matmul failures. Short batches can yield a zero integer quotient for tokens divided by experts. The generic expert kernel already offsets its weights but still divides by that quotient. [Clamping it to at least one](patches/moe.patch) eliminated all 60 failures in the [targeted rerun](results/validation/after-moe.csv). Q4_0 passed 143 supported cases. Three were unsupported.
- The first one-layer Qwen4 and Cascade tests were output comparisons. [Both references and outputs](results/validation) are retained. Those checks cannot identify the device that executed each operation. The generic module supports IQ4_XS, Q4_K, Q5_K and Q6_K ordinary matmuls but rejects the corresponding routed matmuls. A CPU expert override can still change weight residency and copying.

[Scheduler traces](results/validation/placement.txt) from successful 16-token tests of Inkling, Qwen4 and Cascade show the output projection on OpenCL (displayed as OpenC) and routed matmuls on CPU. These runs explicitly placed experts on CPU, used one GPU layer and disabled CPU repacking. The traces verify this placement only. The operation tests above establish the limits of the generic module independently.

## Short generation and profiling

Llama 3.2 1B Instruct Q4_0 with flash attention, 12 threads on CPUs 6-17. Each number is a mean over three runs from a single start. [Samples](results/bench/short.csv).

| Backend | pp64 | tg16 |
|---|---:|---:|
| CPU | 1675.19 | 175.68 |
| OpenCL | 364.04 | 62.06 |
| Vulkan | 646.51 | 132.01 |
| Hexagon v81 | 4400.69 | 137.87 |

Hexagon required the earlier b12973 package and the local FastRPC stack. It is a cross-build smoke test. These are throughput results, without an output quality check for Hexagon or Vulkan. Model bytes times tokens/s is a rough proxy for weight traffic. It cannot establish a hardware bandwidth ceiling.

[OpenCL event profiling](results/bench/profile.csv) on a separate tg16 run put 51.3% of the summed kernel durations in the Q4_0 matvec and 31.2% in the Q6_K output projection. These percentages exclude host scheduling, transfer gaps and other work outside profiled events. Profiling itself reduced throughput. Unified memory was reported, but no SVM modes and no working OpenCL buffer-from-host-pointer implementation were found.

## Where prompt processing crosses over

Llama 3.2 1B Instruct Q4_0, SHA-256 `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8`. All four arms used the same 5ceda6d host, CPU repacking enabled, flash attention on, 12 threads pinned to CPUs 6–17. The table shows the median of three process means, two samples per process, with [order varied](long-prompts.sh) across rounds. [Individual samples](results/bench/long.csv) are in tokens/s.

| Placement | 512 tokens | 2,048 tokens |
|---|---:|---:|
| CPU | 868.90 | 359.67 |
| OpenCL, all layers | 494.64 | 465.35 |
| Vulkan, all layers | 732.63 | 672.67 |
| Vulkan, zero GPU layers with operation offload | 657.83 | 598.51 |

At 2,048 tokens OpenCL led CPU by 29.4%. Vulkan led both. These prompt-only measurements exclude model loading and subsequent generation. No crossover length between the two tested sizes was established.

## Correctness scope and upstream priorities

The [guarded run](results/validation/guard.csv) covered 6,014 cases in three operation families. All 4,505 supported cases passed. The 1,509 unsupported cases include 72 marked OpenCL plus CPU. This is a focused test. Rusticl still warns about the installed libclc. The 3B module with #34503 also matched a [24-token CPU sample](results/pr34503/cpu.txt) [byte for byte](results/pr34503/pr34503.txt).

1. Start with the [address-space fix](patches/address-space.patch) and isolated reproducer. It is already included in kernels.patch. Apply it separately only on the original source.
2. Treat nonzero maximum subgroup count as evidence of subgroup support. Check shuffle and width independently. Preserve the Qualcomm shuffle when advertised.
3. Separate the GPU family from the runtime capabilities. The [guard experiment](patches/guard.patch) narrowly recognizes this Rusticl device. A general solution needs checks before scheduling and coverage of dispatches outside the shared helper.
4. Keep the workgroup tail and routed matmul fixes independently testable. Prioritize these over the experimental scheduler hook.

## Two ways to split prefill and decode

The [scheduler experiment](patches/prefill.patch) offers contiguous Q4_0 matrix multiplies with at least 128 columns to OpenCL. Default CPU weight repacking left the OpenCL compute buffer empty. Disabling CPU repacking exposed a second problem. The second write to a converted tensor treated its split storage as a plain OpenCL buffer, causing CL_INVALID_MEM_OBJECT. The lab prototype reuses the subbuffers while uploading fresh weights.

The [CPU](results/validation/hook-cpu.txt) and [hook](results/validation/hook-opencl.txt) greedy completions matched on one prompt exceeding the threshold. With repacking disabled across all three arms, the [two-sample means](results/bench/hook.csv) were as follows. These exploratory runs used a single start each.

| Zero GPU layers | pp512 | pp2048 | tg16 |
|---|---:|---:|---:|
| CPU only | 497.44 | 268.31 | 170.80 |
| OpenCL offload_op | 307.47 | 299.13 | 175.94 |
| Vulkan operation offload | 662.15 | 602.73 | 171.44 |

The hook lost to the regular repacked CPU at both lengths. Its tg16 result measures CPU generation. A zero GPU layer count alone cannot identify which backend performed the prompt work.

The [second approach](handoff.cpp) keeps two copies of the model resident, processes a synthetic prompt entirely on OpenCL, then exports the sequence state and restores it into the CPU context. The control processes the same tokens on CPU. Both paths evaluate one more token using the CPU control's choice. This checks the imported state with identical input. It does not measure a long conversation or the cost of loading a second model.

[Timings](results/validation/handoff.csv) in milliseconds, median of three rounds after one warmup per length, CPU first. Each hybrid total includes its own transfer before taking the median. Run `python3 report.py` to recalculate both tables from the saved samples.

| Prompt tokens | CPU prefill | OpenCL prefill + transfer | Transfer alone |
|---|---:|---:|---:|
| 64 | 43.97 | 188.98 | 2.25 |
| 512 | 560.67 | 1022.86 | 12.40 |
| 1024 | 1651.78 | 1991.18 | 21.27 |
| 2048 | 5423.90 | 4462.94 | 36.48 |

At 2,048 tokens this saved 961 ms (17.7%) before CPU decoding. The next CPU evaluation took 10.36 ms after import versus 9.65 ms on the CPU control. Top logits agreed at both checkpoints in all 12 measured pairs. Normalized squared logit error remained below 0.001. The test used fixed synthetic tokens and an already loaded 1B model. The larger MoE models would require a separate memory budget and placement study.

## Decode tuning

[Reducing the Q6_K matvec rows per subgroup](patches/q6-rows.patch) from 16 to 4 took Llama 3.2 1B Q4_0 tg64 from 61.06 to 63.59 tokens/s in [one three-sample comparison](results/bench/q6.csv). The [matrix multiplication check](results/validation/q6.csv) passed 1,235 supported cases, including 72 Q6_K cases. A further 195 were unsupported. The change remains optional pending more shapes and repeated starts.

## Reproduction

Use the runtime and stock build instructions in README.md. Keep the working directory on a filesystem with room for multiple build trees. The scripts use user systemd scopes for the heavier jobs, and require taskset, Python 3 and a working Mesa display GPU. The scope limits are per job. Run them sequentially.

```bash
./address-test.sh
./vulkan-build.sh
./guard-build.sh
./ops.sh guard
./variants.sh
./pr34503.sh
./long-prompts.sh /absolute/path/to/small.gguf
./handoff.sh /absolute/path/to/small.gguf
./prefill-build.sh
./prefill-check.sh /absolute/path/to/small.gguf
./measure.sh prefill /absolute/path/to/small.gguf .lab/hook-raw --repack 0 -p 512,2048 -n 16 -r 2 -fa 1
./measure.sh profile /absolute/path/to/small.gguf .lab/profile -p 0 -n 16 -r 1 -fa 1
python3 profile.py .lab/cache/cl_profiling.csv
./q6-build.sh
OPS=MUL_MAT ./ops.sh q6-rows
./expert-placement.sh inkling
./expert-placement.sh qwen
./expert-placement.sh cascade
python3 placement.py .lab/placement-*.log
```

The PR diff is pinned by checksum. If the live diff changes, inspect it before using a different hash. The upstream checkout stays clean. Patches, per-run logs and results here are local experiments. No upstream submission has been made.
