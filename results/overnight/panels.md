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
