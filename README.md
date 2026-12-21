# Snapdragon X2 OpenCL lab

Can the Zenbook A16's Adreno X2-90 beat Oryon for local LLMs under native Linux?

**OpenCL works on the X2-90 with local patches.** The patched backend offloaded [all 17 layers](results/modules/placement.txt) of Llama 3.2 1B Q4_0. The tuned CPU still processed prompts faster in our tests.

[Four-backend leaderboard and operation traces](X2-RESULTS.md) · [Interactive HTML](results/x2/leaderboard.html) · [Raw samples](results/x2/league.csv)

[GPU attention accuracy study](ATTENTION.md) · All 279 replayed operations matched the CPU. With GPU attention and KV storage, the new prefill path passed 27/27 checks on three 2K prompts. One 8K history also passed 9/9 after [two watchdog recoveries and a dispatch change](ATTENTION.md#long-context-dispatch). CPU attention remains faster.

[Weight layout and synchronization](LAYOUT.md) · [Qwen3-VL, Qwen4 and Cascade samples](results/layout/bench.csv)

## Project status · December 20, 2026

[Overnight results](OVERNIGHT.md) · The two CPU sweeps stopped early. Neither completed the reverse pass. [Stock llama.cpp at 3b72f5d](results/overnight/upstream.txt) built successfully but rejected the X2-90 during device registration.

These results come from one Zenbook A16 running native Linux. “Fixed locally” means the fix works in the lab configuration. Stock llama.cpp still needs changes for this GPU.

| Area | Status | What we verified |
|---|---|---|
| OpenCL runtime | ✅ Fixed locally | [Mesa Rusticl](results/clinfo.txt) exposes the Adreno X2-90 through the lab launcher. |
| GPU detection | ✅ Fixed locally | The [stock module](results/modules/upstream.devices) rejected the device at subgroup detection. The [patched module](results/followup/width.txt) recognized it. |
| Kernel compilation | ✅ Fixed locally | Fixed the [Q4_K address space](results/followup/compiler.txt) and two [argsort pointer casts](results/study/argsort-compiler.txt) that Rusticl rejected. |
| CPU performance | ✅ Fixed locally | Avoiding a scalar [flash-attention path](ISOLATION.md#cpu-flash-attention) cut time to first text on the same 16K document from 284.1 to 42.7 seconds. All [3,160 checks](results/isolation/cpu-fa.csv) passed. |
| GPU performance | 🟢 700 target reached | [731.5 tokens/s](X2-RESULTS.md) on pp2048 using tile128 and a 2,048-token microbatch. The CPU averaged 1,406.5. |
| GPU accuracy | 🟡 Hybrid validated on 12 histories | [15- and 17-layer hybrids](GEMM.md#what-changed-at-17-layers) each passed 108 logit checks with zero measured error and matched 12 responses through 8K. Those runs used CPU attention and generation. |
| GPU-resident attention | 🟡 Experimental | [Corrected RoPE and flash attention](ATTENTION.md) reproduced all three 2K responses with CPU generation. |
| Matrix multiplication | 🟢 Corrected on tested inputs | [All 279 replayed operations matched](GEMM.md). Four-layer prefill rose from 597 to 710 tokens/s. The CPU averaged 1,389 in this comparison. |
| GPU normalization | 🟢 Fixed on tested prompts | [Compensated RMS normalization](NORM.md#numerical-isolation) restored the document response at four layers and reduced event waits from 43 to 22 per 2K prompt. |
| Hexagon precision | 🟡 Mixed results | FP16 matrix operations with CPU attention passed [32 short checks](results/isolation/htp20.csv). The [16K handoff missed one tolerance, while 32K passed both](SPRINT.md#hexagon-at-16k-and-32k). |
| Qwen4 and Nemotron Cascade 3 | 🟡 Partial | [Selected experts ran on OpenCL](FOLLOWUP.md#model-placement-and-timing). CPU generation was faster for both models. [Hexagon placement](STUDY.md#where-hexagon-ran-on-the-large-models) also varied by operation. |

## Upstream status

- **Submitted** — [Our Q4_K fix, #35252](https://github.com/ggml-org/llama.cpp/pull/35252), is open with one approval and [another review requested](https://github.com/ggml-org/llama.cpp/pull/35252#issuecomment-7874013211). This patch alone does not enable GPU detection.
- **Queued** — The [argsort fix](patches/argsort.patch) is next after #35252 merges. See the [OpenCL patch queue](UPSTREAM.md) for the remaining candidates.
- **Benchmarked locally** — We tested the matrix headers from [#33924](https://github.com/ggml-org/llama.cpp/pull/33924) and [#21958](https://github.com/ggml-org/llama.cpp/pull/21958) against our NEON control. See [CPU throughput and numerical checks](SPRINT.md#cpu-comparison).

[Eight-step handoff tests](results/handoff/README.md) reproduced both accuracy discrepancies. Both OpenCL builds changed the top token at step 7. All 24 CPU-only continuation checks matched exactly. The [two-layer OpenCL configuration](CACHE-STUDY.md#placement-experiments) passed 27/27 logit checks across three 2K prompts. It processed prompts at 1,310 tokens/s versus 1,515 for the matched CPU control. The 655 tokens/s full-offload configuration still misses the accuracy gate. See the [active plan](PLAN.md) and [three prepared upstream fixes](submissions/README.md).

[Work plan](PLAN.md) · [Local service](SERVICE.md) · [Benchmark methods and results](ISOLATION.md) · [Acknowledgments](#acknowledgments)

![OpenCL and Vulkan on Snapdragon X2](opencl-vulkan-whiteboard.png)

The [initial benchmarks](FINDINGS.md) used the slower CPU build. For current comparisons, use the [corrected CPU baseline](ISOLATION.md#cpu-flash-attention).

## Stock application compatibility

Tested [llama.cpp 5ceda6d](https://github.com/ggml-org/llama.cpp/tree/5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5) with the same unmodified llama-completion and llama-bench programs throughout.
The host build links CPU support and loads a separate OpenCL module via GGML_BACKEND_PATH.

| Module | X2-90 result |
|---|---|
| [Upstream OpenCL](results/modules/upstream.devices) | Loads, then rejects the device at subgroup detection |
| [Experimental X2 OpenCL](results/modules/placement.txt) | 17/17 layers offloaded, 729.80 MiB GPU model buffer, flash attention enabled automatically |

The application source stays clean. The X2 module still requires the lab's backend patches.
The build extracts a disposable copy under .lab/x2-src and applies only the ggml-opencl parts of
the patches. Both modules use generic kernels. Rebuild the modules with the matching host revision.

On the lab machine, with the dependencies listed below, run from this checkout:

```bash
./setup.sh --runtime-only
./stock-build.sh
./stock-run upstream llama-bench --list-devices
./stock-run x2 llama-bench --list-devices
./stock-check.sh /absolute/path/to/Llama-3.2-1B-Instruct-Q4_0.gguf
```

The check treats rejection by the upstream module as a recorded limitation. A successful
check requires the X2 module to offload all layers and match the greedy CPU completion.
Set STOCK_ONLY=1 for a strict check that fails when upstream rejects the device.
Use FA=off to repeat with flash attention disabled. The [CPU](results/modules/cpu.txt) and
[X2](results/modules/x2.txt) outputs matched on one 24-token completion in both modes.
This small check cannot validate every kernel or subgroup width.

With flash attention on, 12 threads pinned to CPUs 6–17, three repetitions of pp64 and tg16
on Llama 3.2 1B Instruct Q4_0 gave these means in tokens/s.

| Placement | pp64 | tg16 |
|---|---:|---:|
| [CPU](results/modules/cpu.json) | 1685.39 | 174.86 |
| [X2 module](results/modules/x2.json) | 361.75 | 60.01 |

## Bring-up on 19 December 2026

Kernel 7.3.8-25-omarchy-ssdtest, aarch64, Mesa 26.3.1, ocl-icd 2.3.5.
[Mesa Rusticl](https://docs.mesa3d.org/rusticl.html) over Freedreno exposes one GPU.
See [device properties](results/clinfo.txt). OpenCL 3.1, FP16, images, integer dot product,
8 reported compute units, maximum workgroup 1024, maximum allocation 2,147,483,647 bytes.
The reported 23.27 GiB is a driver limit on shared memory. The lab uses no proprietary runtime.

1. [Stock upstream](results/stock.txt) rejects the GPU. Rusticl advertises
   __opencl_c_subgroups in the feature list and omits cl_khr_subgroups.
2. [Feature detection patch](rusticl.patch) exposes GPUOpenCL. Kernel loading then
   [fails](results/subgroup-only.log) because the Adreno macros depend on cl_qcom_reqd_sub_group_size.
3. [Probe](results/probe.txt) checks 4,096 FP16 squares with subgroup reductions and an upstream
   Q4_0 x F32 kernel against an independent scalar reference. That kernel uses one verified
   subgroup per 64-work-item group, synthetic packed weights and exactly representable values.
4. [Experimental patch](kernels.patch) selects Adreno source branches without Qualcomm width attributes,
   keeps KHR shuffle, fixes a pointer address space and loads a previously skipped Q4_0 kernel.
   The generic build avoids vendor MoE kernels using float32 vectors. llama-simple disables
   flash attention here to match the smoke test. Other kernels may assume a subgroup width
   the driver does not guarantee. Rusticl warns about the distro libclc. Validate each workload.

## Reproduce the original patched build

From a clean checkout on the tested Omarchy ARM64 system with pacman, ocl-icd, bubblewrap,
bsdtar, curl, Git, CMake, GCC and Make. Setup uses current pacman metadata and checks SHA-256.
[Original package list](results/packages.txt). Pin Mesa to the installed version if repeating.
The wrapper mounts a private /usr/share with libclc and a project-local /tmp for each run.
It uses the real display GPU. Save work before testing as a GPU hang could require a reboot.

```bash
./setup.sh
./rusticl clinfo
./rusticl .lab/probe
git -C .lab/llama apply ../../rusticl.patch ../../kernels.patch
./build.sh
./rusticl .lab/build/bin/llama-bench --list-devices
./compare.sh /absolute/path/to/Llama-3.2-1B-Instruct-Q4_0.gguf
./smoke.sh /absolute/path/to/Llama-3.2-1B-Instruct-Q4_0.gguf
./cpu.sh   # local Qwen4 and Cascade paths, or pass GGUF paths
```

## Prior experiments

Reviewed the 33 visible repository listings and focused on the local hardware projects.

- [Qwen4](https://github.com/JLuethe/S16-Qwen4-35B-A3B) measured 68.48 s CPU, 77.68 s Vulkan and 98.88 s tiled GPU to first text on 7,020 tokens.
- [Inkling](https://github.com/JLuethe/a16-inkling-2-mini-base) lost time handing prompts back to CPU at all three sizes. Hexagon divergence makes output checks essential.
- [Cascade](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/main/ACCELERATORS.md) Vulkan CPU-MoE reached 131.46 prompt and 11.55 decode vs 101.91 and 44.74 on its CPU control. The 512+128 estimate rose from 7.91 to 14.99 s.
- [Ideogram](https://github.com/JLuethe/A16-Ideogram-4.6-dev-snapdragon) cut edit time from 89.8 to 66.2 s with 64-lane Vulkan tuning. Check GPU counters and output parity again.
- [SSD](https://github.com/JLuethe/A16-Snapdragon-SSD-Fix) motivates separate cold-load timing. [QVAC](https://github.com/JLuethe/S16-QVAC-Stable-Diffusion) and [Cohere](https://github.com/JLuethe/cohere-transcribe-2.0-Nano) document the separate Hexagon stack.

## Upstream reproduction targets

| Change | Reported workload | Measure |
|---|---|---|
| [#34503](https://github.com/ggml-org/llama.cpp/pull/34503) | Llama 3.2 3B Q4_0, FA on, depth 4096 | tg64 17.87 to 37.81 |
| [#35161](https://github.com/ggml-org/llama.cpp/pull/35161) | Windows ARM, Gemma 4 31B QAT Q4_0 MTP, n_max 6, p_min 0 | 9 agentic prompts, ~1.58x |
| [#30181](https://github.com/ggml-org/llama.cpp/pull/30181) | Qwen3.5 35B A3B Q4_K_M | pp512 606 to 641, tg64 flat |

The [Linux adaptation of #34503](FINDINGS.md) improved 3B decode by 59.5% over the patched baseline. The two other workloads require vendor features missing here.
Compare matched CPU, Vulkan, OpenCL and Hexagon builds with fixed affinity, randomized pairs,
first text, output checks, peak memory and 512/pp + 128/tg. Test one layer before scaling.
Measure CPU experts separately from GPU prefill with CPU decode, including KV handoff time.

## First local measurements

llama.cpp ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2, CPUs 6–17, 12 threads, separate prompt and generation tests, mean tokens/s.

| Model | Placement | pp64 | tg16 | pp512 | tg128 |
|---|---|---:|---:|---:|---:|
| Llama 3.2 1B Instruct Q4_0 | CPU | 1390.23 | 161.03 | — | — |
| same | OpenCL 17/17 layers | 361.02 | 61.19 | — | — |
| Qwen4 35B A3B UD-IQ4_XS | CPU | — | — | 151.37 | 27.39 |
| Cascade 3 Q4_K_M | CPU | — | — | 110.50 | 37.90 |

[Raw results](results/). Two repetitions on 1B and three on the larger models.
The first 1B timings preceded the short-prompt kernel fix. A subsequent greedy 24-token
completion matched CPU byte for byte after that fix. No speedup on this test.
This is a smoke test, with no thermal controls or repeated paired starts. Avoid comparing
these numbers directly to tuned server measurements. Existing services were left alone.

[One-layer checks](results/one-layer.txt) used LAYERS=1 TOKENS=8 with compare.sh.
Both greedy continuations matched their respective CPU controls on this single prompt.
This does not validate quality or throughput. During Cascade loading, swap nearly filled
and the kernel reported a page allocation failure. Available RAM recovered to 39 GiB
after exit. Avoid scaling offload until memory pressure is controlled.

## Acknowledgments

Thanks to the [Mesa](https://www.mesa3d.org/) contributors, especially the people working on [Rusticl](https://docs.mesa3d.org/rusticl.html) and [Freedreno](https://docs.mesa3d.org/drivers/freedreno.html), and to the [llama.cpp](https://github.com/ggml-org/llama.cpp) contributors who built the inference engine, OpenCL backend and benchmark tools.

On this laptop, llama.cpp sends OpenCL work to Rusticl, Mesa’s OpenCL implementation. Rusticl uses Freedreno, Mesa’s driver for Qualcomm Adreno GPUs, to run that work on the X2-90. The [lab launcher](rusticl) selects this driver with `RUSTICL_ENABLE=freedreno`.

## License

The original lab code and documentation are available under the [MIT License](LICENSE).
For material derived from llama.cpp, see the [ggml authors’ MIT notice](LICENSE.llama.cpp).
Third-party dependencies and models retain their own licenses.

[Q4_K SME with upstream weight repacking](SME-REPACK.md)

[SME, portable subgroup and Vulkan controls](results/overnight/panels.md)
