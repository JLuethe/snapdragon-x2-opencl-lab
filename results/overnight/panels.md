# X2 panel, subgroup and handoff controls

## CPU

Llama 3.2 1B Q4_0, b12973, four cores 0–3, utilization clamp 380, pp128. Each figure is a three-sample median in tok/s. [Samples](paired.csv).

| Backend | Run 1 | Run 2 |
|---|---:|---:|
| Repack disabled | 72.35 | 72.27 |
| SME 32×32 | 157.81 | 146.78 |
| SME sharing weights across 64 columns | 163.94 | 150.44 |
| Default repack | 188.84 | — |

Keep upstream repacking. The paired panel has promising weight reuse but both runs trail the default. Both SME builds matched eight generated IDs after 64 input tokens. [Single](panel.csv) and [paired](pair.csv) microbenchmarks cover Q4_0, Q8_0, Q4_K and IQ4_NL against scalar dequantization at 1/2/4 threads. Q4_K uses Q8_0 activations in the microbenchmark and stays outside model dispatch until it supports Q8_K. The experimental CPU library is for one inference context.

Use H for the HexEngine lab, V1 for the Cascade b12973 CMake build with compile_commands.json and M for the 773025920-byte control. Run bash sme-run.sh build then bash sme-gate.sh and bash sme-run.sh c-stock c-sme d-sme d-stock e-repack. For the second build export PANEL_DIR=.lab/pair and X2_PANEL_PAIR=1 and repeat build and gate with labels a-sme b-sme. See panel-report.py for checks and exports.

## OpenCL and Vulkan

The [portable GEMV patch](../../candidates/portable-mv.patch) targets 6a72ead8. A local size of 16 and K=2080 produced NMSE 0.7471 with the reported width. Reducing the maximum active lane index inside the converged subgroup fixed this case. The [12 checks](portable-mv.csv) cover 9,648 outputs including row tails and batches. The device reported a maximum width of 64. Other devices and other kernels still need testing. This single-kernel candidate cannot enable stock Rusticl by itself.

Run bash portable-mv.sh and LAB_TIME=1 bash check-q4-cpu.sh inside the external guard. Compare the latter with LAB_SWAP=1 and LAB_PACKED=1 separately. [Nine timing batches](tiles.csv) for 67×65×2048 gave median microseconds below. All six checks per mode were exact. The packed run also changes workgroup size.

| Tile | Q4_0 | Q4_1 |
|---|---:|---:|
| 4×8 |1731|2003|
| 8×4 |1819|2013|
| 4×4 packed |1393|1384|

The [64-token control](handoff-new.csv) used the merged portable module a1b437e1. Warm prompt medians were 216.1 ms CPU and 212.5 ms GPU. Copying 2,098,336 bytes took 1.96 ms. The next-token top choice matched but NMSE was 0.000565. Warm [host timings](sync-new.csv) show 9 event waits occupying about 211 ms, zero finishes and 292 launches per round. These waits include device computation. Slot order is read, write, wait, finish, launch. Peak 62.5°C.

The unchanged Vulkan #35275 head d5e0eb68 scored 724.56 vs 727.08 tok/s for its base on Turnip at pp512. The earlier [two pairs](vulkan.csv) also show small fluctuations. Different contexts and control settings preclude a speed ratio against the OpenCL handoff. No long-context GPU runs.

## Follow-up on the same 64 IDs

[Raw handoffs](hybrid64.csv) include a cold round and three warm rounds for each test. Same control model, CPU state transfer and thresholds. Use the lab guard around each command, with the control model and token IDs as the two script arguments.

| Mode | Warm GPU ms | Prompt NMSE | CPU next NMSE | Peak °C |
|---|---:|---:|---:|---:|
| vkh · Vulkan #35275 |144.675|0.00117241|0.00099571|54.8|
| vk32 · disable Vulkan FP16 |200.843|0.00038291|0.00094740|60.2|
| alloc2 · portable OpenCL |197.942|0.00038732|0.00056543|60.2|
| mask · reuse OpenCL block mask |214.694|0.00038732|0.00056543|57.9|

Run bash vulkan-handoff.sh, then set GGML_VK_DISABLE_F16=1 for the separate precision control. Default Vulkan failed the 0.001 prompt gate even with both top choices correct. Disabling FP16 passed narrowly. Its median CPU prompt was 211.734 ms and median state transfer 2.349 ms. A single history cannot establish general accuracy.

Run bash sync-control.sh for alloc2. Build the isolated module using python3 mask-cache.py and use LAB_MASK_CACHE=1 for mask. The instrumented clCreateBuffer count fell from 16 allocations totaling 128 bytes each round to one eight-byte allocation on the first round and zero warm allocations. This failed to produce a timing win. The prototype retains the first in-order queue until thread exit. Only use it in a disposable single-model process.

## Fused RMS and Q8 packing

Run bash fuse-pack.sh under the guard. The [six shapes](fusion.csv) use 3 or 64 input rows, widths 1024, 2048 or 4096, a zero row and deterministic signed gains. Each shape compares the packed input to the integer matrix kernel byte for byte against separate RMS, gain and packing. All matched. Six alternating batches of 12 iterations per variant gave medians of 40.84 → 31.25 μs for 64×2048 and 70.70 → 50.34 μs for 64×4096. Peak 50.2°C. This removes an intermediate FP32 write and read. Downstream GEMM and model execution are outside this timing.

## Qualcomm shader control

[Upstream #30821](https://github.com/ggml-org/llama.cpp/pull/30821) gates its vector workaround on the proprietary driver. On Turnip with the #35275 head, set LAB_VK_TYPE=q8_0 and run python3 small-vulkan.py tip under the guard with GGML_VK_AVOID_8BIT_VECTORS set to 0 and 1 separately. Both [operation checks](vk8.json) passed 12 supported cases with three unsupported. Forcing 1 in vulkan-handoff.sh (vk8) left both NMSEs identical to default at recorded precision. Median prefill 148.515 ms, peak 56.7°C. The prompt gate still failed.

## Independent museum history

[Second 64-ID control](museum.csv) built with handoff-fixture.py and the Llama 3.2 1B tokenizer. All three passed both NMSE checks and both top choices. Median warm GPU prefill was 128.36 ms with default Vulkan (default), 224.62 ms with Vulkan FP16 disabled (vk) and 214.33 ms with portable OpenCL (cl). CPU medians were 210.82, 209.24 and 215.69 ms respectively. Peak 59.8°C. The FP16-disabled variant reduced numerical error on both histories but lost its speed advantage here. Default Vulkan timing ranged from 114 to 160 ms and its earlier prompt failure remains unresolved.
