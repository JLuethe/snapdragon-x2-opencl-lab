# Pinned source and build checks

[PR 35275](https://github.com/ggml-org/llama.cpp/pull/35275) has three commits. Its first parent is a537792, independent of later changes to master. Both modules compiled with the same native Make/Release settings, two build workers and the existing Vulkan headers. The serial build took 738.68 seconds including fetching sources, with a sampled peak of 57.4°C.

| Module | SHA-256 |
|---|---|
| a537792 baseline | 2abb34210294ad279b6714110de247990ddfbe7f17b98c56587494576671286e |
| d5e0eb6 PR head | 551d6dac0ee3c01a7a14739edd62d9319488e2d52802896c5f44089532677565 |

The PR changes the integer-dot build and caps submissions at four billion operations when the Vulkan vendor ID is Qualcomm. The indexed tile change also requires cooperative matrix support. Check dispatch and placement on Turnip before interpreting throughput. Compiling the libraries does not measure speed or numerical correctness.

For OpenCL, [master a1b437e](https://github.com/ggml-org/llama.cpp/commit/a1b437e1217a3452d2dcfd073f135da3ca791fa6) accepted all eight independent source checks, including alternative discovery patches. Do not stack both discovery implementations. Run check-source.sh with the full revision for this source-only check.

## Turnip on X2-90

Both modules passed the 11 supported Q4_0 × F32 cases selected by small-vulkan.py. Three other rows explicitly returned unsupported in each run. The first harness treated skips as errors. The revised check counts skips separately and requires at least one supported pass.

The Llama 3.2 1B control reported 17/17 layers offloaded with flash attention enabled. These are arithmetic means in prompt tokens/s from [all samples](vulkan.csv). Four host threads, batch and microbatch 512, no generation.

| Prompt | Base | PR | Samples per build |
|---|---:|---:|---:|
| 32 | 489.75 | 499.40 | 3 |
| 128 | 652.88 | 660.06 | 3 |
| 512 | 725.25 | 729.35 | 6 |

At 512 tokens the change was +0.57% in base / PR / PR / base order. The sample ranges overlap. Turnip reported no integer dot or matrix cores, so this run gives little evidence for a speedup on Linux. These checks establish placement and limited operator correctness. They do not reproduce the Windows Qwen3 workload or validate whole-model logits.

## OpenCL after the merges

On a1b437e the stock and portable builds used identical generic kernel settings, without Qualcomm-specific Adreno source or binary optimizations. The ggml.h, ggml-backend.h and ggml-backend-impl.h headers matched the existing host snapshot. Build peak was 47.1°C.

| Variant | Module SHA-256 | Device test |
|---|---|---|
| Stock | 24f6e4975ae371a2c5a8835a193db45160e20200872a04d697182fc14faa8e6a | Dropped X2-90 for missing subgroup extensions, CPU only |
| Portable | 65856325ec99caa3dd10c8ce17eb32af0f7713d2c927559aa8b419236c8f175b | [14/14 small Q4_0 cases passed](portable.csv), peak 54.0°C |

Run merged-opencl.sh and then small-opencl.sh with stock and portable separately under the lab guard. The portable build applies discovery, shuffle, driver selection, argsort, workgroup, MoE and two selected kernel compatibility changes. Rusticl still warns about unpatched libclc. This check verifies small matrix multiplication only. No inference speedup or numerical equivalence for merged attention and speculative decoding follows from it.
