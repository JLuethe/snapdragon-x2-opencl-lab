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
