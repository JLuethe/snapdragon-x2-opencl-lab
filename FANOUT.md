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

## December 21 lifetime audit

One early run loaded both the original module next to the executable and the candidate. Discard that run. The new fusion-audit.sh points automatic discovery at an empty directory, explicitly loads a single module and checks the log. It uses a private N directory and a prebuilt 15-layer control with KQV and operation offload disabled. Build control without changing the existing host libraries. Run verify-audit.py on the completed case directory through the same guard.

On the [64-ID control](results/qkv-scores.csv), all four prompt and following-token winners matched. Prompt NMSE was 0.000151, following NMSE zero, peak 57.7°C. The [graph log](results/qkv-audit.csv) has 168 projections over 14 layers and four rounds. Q, V and K had the same input tensor identity within each group, an RMS normalization followed by multiplication, shape 2048 by 64 and Q4_0 weights. V and K ran in the next graph after Q. Their producer index is −1 because it is outside the graph. Pointer identity cannot establish unchanged contents across graph submissions. Continue invalidating there. The fused path served 160 consumers, including adjacent gate and up reuse. No performance claim from diagnostic logging.

The slot checks the normalized tensor, device storage, offset, extent, dimensions and separate output range before reuse. It invalidates on graph entry, intervening nodes or exhausted uses. It relies on a single in-order queue, immutable inputs within the adjacent group and the lab allocator's shared backing handle for views. fusion-check.cpp tests shape changes, changed buffers, stale nodes, overlap, overflow, empty state and out-of-order refusal.

The optional X2_UPLOAD_EVENT path chains a nonblocking full Q8_0 write of at most 32 MiB to its conversion with an explicit event. A final wait protects the source lifetime and the conversion buffer. Partial updates use the original path. The experiment fails on an allocation error and does not replace the stock retry policy by default. Buffer clearing, host reads, inter-backend synchronization and recycling remain synchronous. Three 11,698,176-byte uploads used the dependency on the [V2a projection](results/upload-event.csv), matching baseline NMSE at widths 1, 16 and 64. Peak 53.6°C. The timed section excludes weight upload.

[Subgroup source inventory](results/subgroups.csv) from subgroup-inventory.py lists 186 entries in 120 files, including inactive vendor branches. Line numbers are for the private q4pack source. For loader-only rows the gated delta launch is ops/gated_delta_net.cpp line 327 and the Q6 macro resolves at ops/mul_mat_adreno.cpp lines 9024–9025. The two MXFP4 handles only have creation references in this checkout. The RMS mul_add_scale entry has no corresponding host creation. This scan covers named width macros and required-width annotations. It cannot prove dynamic execution. The Linux perf event-source list exposed ARM PMU, breakpoint, ETM, kprobe, software, tracepoint and uprobe only. No GPU instruction event source or render-node counter interface was visible. Device event times give no integer-unit utilization.
