# Full-model fusion and streaming SME follow-up

## OpenCL

The [model control](fused-model.csv) runs the complete Llama 3.2 1B Q4_0 graph with 15 layers on Rusticl, RoPE and attention on CPU and two CPU threads. The experimental path produces both the ordinary FP32 normalization output and a packed Q8 input for the adjacent Q4 matrix product. It keeps the original output because later projections may still need it. The graph clears temporary state before another consumer can see it.

| 64-token history | Median off, ms | Median on, ms | Prompt NMSE in both | CPU next NMSE |
|---|---:|---:|---:|---:|
| First |648.610|514.679|0.00015096|0|
| Museum |557.480|590.752|0.00002989|0|

Each row uses the last three of four passes. The CPU and device top choices agreed throughout. The instrumented path logged the first eight fused consumers in both enabled processes. The on/off order was reversed on the second history. The mixed timing result and overhead of allocating one temporary per projection merit a larger test before changing the default. Peak 63.3°C.

Build the existing q4pack variant first. From the lab root run bash probe-guard.sh taskset -c 0 python3 build-fusion.py. Use bash fusion-test.sh build followed by the 64-ID filename, then use the same command with labels ending in -on and -off. Use the original token fixture and the output of handoff-fixture.py separately. The private module links the original q4pack objects and requires a single in-order queue. Only width 2048 and 32–512 input rows are eligible. The measured runs used 64.

## SME

[Hardware and model results](stream.csv) include both [stripe](stream-test.csv) and [16-block](group-test.csv) correctness checks. Both matched eight generated IDs after a 64-ID prompt. The 256×64×256 Q4_0 one-thread test improved from approximately 50 μs in the original panel to 34 μs with activation stripes and 28 μs with grouped accumulation. At pp128 on four capped small cores, stripes delivered 21–25 tok/s, grouping 65.6 tok/s and upstream repacking 179–194 tok/s. A smaller kernel time did not carry over to full inference.

On cores 6–9, the earlier paired panel reached 164–174 tok/s vs 246–251 tok/s with upstream repacking. The PMU counted 289 million bus events for paired execution versus 334–341 million with repacking, measured across the whole process including load and warm-up. Per-thread running and enabled time matched. Counts cannot be converted to DRAM bytes or joules. Keep the upstream default.

For each isolated build use PANEL_DIR=.lab/stream with X2_STREAM=1 or PANEL_DIR=.lab/group with X2_GROUPED=1. Export these variables before running sme-run.sh build, sme-gate.sh and the corresponding labels in stream.csv. The performance-core comparison uses bash sme-count.sh i-default i-paired i-grouped j-paired j-default with H/local/bus-counter compiled from the HexEngine lab. Export H, V1 and M as described in panels.md. No global changes are required.

## Vulkan selective FP32

[Trace](vk-trace.csv) with 279 paired observations at 64 IDs shows rounding already at the first RMSNorm (NMSE 2.24e-15). The first query projection rises to 2.81e-5 with defaults vs 2.74e-6 with FP16 disabled. The first residual after the feed-forward block differs by 0.000440 vs 0.0000113. Trace callbacks can change fusion. The final prompt measurements agree closely with the untraced controls.

A separate callback sets GGML_PREC_F32 for accumulation on MUL_MAT weights in blocks 0–15. It returns false to avoid reading back intermediate tensors. The [handoff runs](vk-acc.csv) passed both 0.001 gates without disabling all FP16. On the failing history, prompt error fell from 0.001172 to 0.000386 and the next-token error from 0.000996 to 0.000688. Median warm GPU prefill was 152.3 ms against the earlier 144.7 ms default. Peak 67.9°C. A capped repeat reproduced both errors. The capped museum run gave 0.000082 and 0.000213. These are two histories and a single continuation token each. The workaround does not provide exact arithmetic parity.

Run bash vk-precision.sh build with the path to the original 64-ID fixture, then replace build with trace, trace32 or fp-capped-16. Pass the second fixture to fp-museum-16. The first uncapped fp-first-16 run approached the guard limit. Prefer capped runs. Changing flash attention only on the device caused an incompatible V-cache transposition during CPU restoration. That separate failed diagnostic was excluded from timing comparisons.

## Width and reuse control

An additional full build did not start because preflight measured 61.4°C. After cooling, a separate two-core test (sme-width.sh) covered 2,304 inputs, including a partial last stripe. All 80 observations across the two modes passed the scalar NMSE check. Q4_0 one-thread medians were 571.86 μs [baseline](width-baseline.csv) and 583.15 μs [with reuse](width-reuse.csv). Two threads gave 453.67 and 419.83 μs respectively. Peak 54.0°C. X2_REUSE remains opt-in and has no model speed claim.
