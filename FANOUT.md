# Sharing packed OpenCL inputs

The isolated module retains a grow-only activation buffer on one thread and one in-order queue. Each consumer takes its own OpenCL reference. Reuse is limited to three adjacent Q4_0 matrix projections with the identical normalized input tensor. A different node or graph invalidates the association. The original floating-point output remains available. Changing queues disables this path. This experiment does not enable attention offload.

After preparing the q4pack build, host library and original 64-token fixture, set H to the HexEngine lab and M to the small Llama 3.2 Q4_0 model.

```sh
bash probe-guard.sh taskset -c 0 python3 build-fusion.py
bash fusion-test.sh build "$H/local/64.ids"
bash fusion-test.sh seed-off "$H/local/64.ids"
bash fusion-test.sh seed-on "$H/local/64.ids"
python3 fanout-report.py
```

On this prompt at 15 layers, each of four rounds consumed the packed inputs at 14 Q projections and 13 gate/up pairs. Up reused gate 52 times in total. K and V did not follow Q through this path. The graph needs a separate eligibility study before expanding the lifetime further.

[Measurements](results/fanout.csv) show the same reported prefill and next-step NMSE with both top choices preserved. Warm median prompt time fell from 524.913 to 498.741 ms across rounds 1–3, about 128 tokens/s with sharing. The first round increased from 638 to 775 ms. Fixed execution order, cold compilation, instrumentation and the CPU handoff configuration limit comparisons. Keep this opt-in pending repeated end-to-end tests.
