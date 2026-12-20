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

## Operation and state transfer checks

On the same portable build, [eight additional cases](short-ops.csv) passed against the CPU. They cover argsort, routed Q4_0 and FP16 flash attention with 113 KV positions, four heads, bias 0 or 8 and 1, 3 or 32 queries. Use small-opencl.sh portable with argsort, experts, 1, 3 or 32 as its second argument, one process at a time. The Rusticl log shows a lazy flash attention build. These narrow tests cannot attribute a performance effect to any individual merged PR.

[The first diagnostic](new-control.csv) confirmed both winners and the NMSE limit before the repeat test. The state comparison uses the Llama 1B fixture with 64 input IDs, 256 context slots, two host threads pinned to cores 0 and 1 and all 17 layers offloaded. The CPU continuation consumes the CPU reference winner after transferring 2,098,336 state bytes. Warm values below are medians of rounds 1–3 in a single process. The CPU comparison uses the build corresponding to each device.

| Path | First prefill ms | Warm prefill ms | CPU prefill ms | State copy ms | Prefill NMSE | Next CPU NMSE |
|---|---:|---:|---:|---:|---:|---:|
| [OpenCL](new-warm.csv) | 2360.730 | 215.157 | 464.067 | 2.676 | 0.000387 | 0.000565 |
| [llama.cpp Hexagon](short-htp.csv) | 29.340 | 27.148 | 501.295 | 0.210 | 0.000490 | 0.000701 |

All eight prefill winners and all eight next-token winners matched. Peaks were 54°C for OpenCL and 42°C for Hexagon. The CPU timings reflect the two-core control. Do not extrapolate to a tuned twelve-thread CPU. The CSV column gpu_ms denotes device prefill on either backend.

Run small-control.sh under the guard with the Llama model and a file of 64 IDs. The fixture's SHA-256 is 7337b8430005ef5e795aea62c1af73c8c43331a6c8157832bf4363c317f72dd7. For Hexagon build handoff.cpp against the b12973 Snapdragon package and run with LAB_SHORT_CONTROL=1, LAB_BACKEND_DIR set to the package libraries, GGML_HEXAGON_MM_SELECT=2, GGML_HEXAGON_FA_SELECT=0, device HTP0 and the same IDs. The generic OpenCL build still requires the local portability changes.
