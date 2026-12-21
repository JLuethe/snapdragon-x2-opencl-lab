# OpenCL patch queue

[PR #35252](https://github.com/ggml-org/llama.cpp/pull/35252) contains the Q4_K address-space fix alone. Check the live PR for review status. The project limits contributors without a merged change to one open PR. No other PR has been posted by this lab.

All four candidates below apply independently to [a537792](https://github.com/ggml-org/llama.cpp/tree/a5377922fc65d365f423e58a6999dbbfddbda2bd), which includes #35146. [check-patches.sh](check-patches.sh) checked each against a fresh archive and built the combined C++ module. [Build result](results/study/patches.txt). Runtime evidence comes from the earlier patched 5ceda6d host. A successful module build does not compile every OpenCL program. Runtime tests are required.

| Candidate | Reproducer and evidence | Review boundary |
|---|---|---|
| [argsort pointer types](patches/argsort.patch) | [Standalone compiler test](results/study/argsort-compiler.txt) reproduced both incompatible assignments and created the corrected kernel. [49 checks passed, 52 unsupported](results/followup/argsort.csv). Qwen4 and Cascade both reached routed execution. | Pointer cast types only. Run ARGSORT on a vendor driver before generalizing. |
| [Uniform workgroups](patches/uniform.patch) | Repacking a block count indivisible by 64 failed with CL_INVALID_WORK_GROUP_SIZE. [Matmul checks](results/followup/mat.csv) cover short shapes. | The driver selects the local size on tails. Keep the 64-thread launch on divisible counts. Review each conversion and test other runtimes. |
| [Routed broadcast divisor](patches/moe.patch) | Short batches allowed a zero quotient. Compare [60 failing Q4_0 cases](results/validation/before-moe.csv) with the [targeted rerun](results/validation/after-moe.csv). | The proposed host clamp is shared by other quant types. Verify the other dispatches and check whether the already-offset Q4_0 kernel alone should change. |
| [OpenCL C subgroup discovery](rusticl.patch) | The X2 advertises core subgroups without the legacy extension. [Probe evidence](results/validation/subgroups.txt). | Discovery alone does not guarantee shuffle support or a required width. Keep the lab's driver-specific checks separate and prevent unsupported device selection before proposing a general change. |

## Recheck

Run `./argsort-test.sh` after building the lab module to compare both kernel sources. Run `./check-patches.sh` from the lab with the runtime headers installed. Pass a full upstream commit hash to test a newer revision. The directory .lab/upstream-check is a fetch-only repository. Builds use disposable archives. No command in this script publishes anything.

Before submission, check the current contribution rules, existing issues and PRs again. Keep the scalar routed extensions local while [#34622](https://github.com/ggml-org/llama.cpp/pull/34622) is under review. The recent Adreno 850 vendor optimizations in [#35146](https://github.com/ggml-org/llama.cpp/pull/35146) have different runtime requirements.

## X2-90 on 6a72ead8

The [stock audit](results/overnight/current-patches.json) uses a temporary Git index to check each diff separately. The driver candidate needed rebasing to preserve the upstream 850 fallback. Stock compiles the host module but rejects Rusticl and fails the isolated argsort and Q4_K compiler probes.

Run `bash upstream-check.sh --portable-check` once under the HexEngine guard to test the pinned archive with seven candidates. Its separate output directory protects the stock record. The [portable report](results/overnight/portable.txt) shows registration and both probes passing on Rusticl 26.3.1. Full kernel initialization fails before any operation rows. The Q4_0 matrix-vector path lacks N_SIMDGROUP, N_DST and N_SIMDWIDTH when neither vendor's required-subgroup-size extension is available. Do not infer a width from device name or force the Qualcomm attribute. The next implementation needs a variable-width fallback or verified dispatch constraints. No compatibility patch retired.

## Bounded matrix experiments

The [SME harness](sme-scaled.c) multiplies packed signed Q4 weights (32 by 256) by Q8 activations (256 by 32). It includes FP16-rounded block scales and FP32 accumulation. Build with the command in its header and run with argument `bench` pinned to one core under the guard. All 1,024 results matched the scalar reference bitwise in every round. Times below are warm medians in ns over nine rotating rounds of 500 calls.

| Core | NEON | SME including unpack | SME with prepared weights |
|---|---:|---:|---:|
| [0](results/overnight/scaled-0.csv) | 8,349.93 | 3,058.07 | 2,924.01 |
| [6](results/overnight/scaled-6.csv) | 3,589.64 | 2,009.93 | 1,965.76 |

The simple NEON control includes an activation copy. Prepared weights double the weight payload and exclude one-time preparation. These warm tiles do not establish a model throughput gain.

For OpenCL, run `LAB_PACKED=1 LAB_TIME=1 bash check-q4-cpu.sh` under the guard, then add `LAB_PAD=1` to change the local stride from 64 to 65. All four runs gave identical [checks](results/overnight/q4-padding-checks.csv) across 26,130 outputs each. [Timings](results/overnight/q4-padding.csv) include a queue finish per eight launches at 67 × 65 × 2048. Warm Q4_0 medians in control, padded, padded, control order were 1308, 1321, 1295 and 1297 µs. Q4_1 medians were 1387, 1445, 1363 and 1389 µs. Neither format showed a consistent gain. Keep the original stride. The latest [matched 1B record](results/x2/league.csv) has pp2048 medians of 740 OpenCL and 1,409 CPU tokens/s. Parity remains open.
