# Pinned source and build checks

[PR 35275](https://github.com/ggml-org/llama.cpp/pull/35275) has three commits. Its first parent is a537792, independent of later changes to master. Both modules compiled with the same native Make/Release settings, two build workers and the existing Vulkan headers. The serial build took 738.68 seconds including fetching sources, with a sampled peak of 57.4°C.

| Module | SHA-256 |
|---|---|
| a537792 baseline | 2abb34210294ad279b6714110de247990ddfbe7f17b98c56587494576671286e |
| d5e0eb6 PR head | 551d6dac0ee3c01a7a14739edd62d9319488e2d52802896c5f44089532677565 |

The PR changes the integer-dot build and caps submissions at four billion operations when the Vulkan vendor ID is Qualcomm. The indexed tile change also requires cooperative matrix support. Check dispatch and placement on Turnip before interpreting throughput. Compiling the libraries does not measure speed or numerical correctness.

For OpenCL, [master a1b437e](https://github.com/ggml-org/llama.cpp/commit/a1b437e1217a3452d2dcfd073f135da3ca791fa6) accepted all eight independent source checks, including alternative discovery patches. Do not stack both discovery implementations. Run check-source.sh with the full revision for this source-only check.
