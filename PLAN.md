# X2 OpenCL work plan

## Overnight follow-up

The [December 20 report](OVERNIGHT.md) records two interrupted CPU sweeps.
Keep their data separate. Before repeating the 16K benchmark, isolate the
18-thread case under the CPU quota. The runner now distinguishes timeouts,
power loss and thermal stops.
Complete matched passes before ranking builds or changing thread defaults.

## Weight layout and attention

The [layout and attention study](LAYOUT.md) measured two alternative Q4
paths, verified Adreno integer dot instructions, reduced redundant waits,
tested three more architectures and compared all four CPU/GPU placements
of rotary embeddings and attention. Keep the CPU route for both stages.

The [GPU attention follow-up](ATTENTION.md) resolved the observed rotary
and attention differences on the three original prompts. All 279 replayed
nodes matched. Reusing packed activations reduced the number of packing
launches from 112 to 81 per 2K prompt. Keep CPU attention for speed.

1. Share keys and values across the four query heads in each KV group.
   Preserve the measured FMA order and rerun the arithmetic controls.
2. Expand GPU attention validation to the full API, benchmark and graph
   histories at 2K, 4K and 8K before changing routing.
3. Reproduce the Qwen3-VL text change with per-token logit margins.
   Repeat Qwen4 prompt tests in alternating order before inferring a speedup.

## Extended accuracy study

[Layer replay and offloading](SCALING.md) found a preferred-token change with the earlier
three-layer workaround at 8K. The new q4cpu hybrid cleared 108 checks with four layers.
The [follow-up](OFFLOAD.md) extends 15 layers to 108 checks through 8K.
[GPU SwiGLU at 15 layers](NORM.md) now passes the same checks and matches all
12 independent CPU responses. Compensated GPU normalization resolves the
four-layer document mismatch at token 102. Combined with activation packing
it cuts 15-layer waits from 164 to 77 per 2K prompt.

The combined q4pack profile also passed 108 checks and matched 12 independent
responses through 8K. The tuned CPU remains faster.

## Matrix multiplication

The [GEMM study](GEMM.md) resolved the three Q4 and one Q6_K single-token
differences in replay. Reusing per-context scratch eliminated buffer allocations
on the next two 2K prompts. Changing the tile geometry halved standalone kernel
time on the tested shape. At four layers the combined profile reached 710
tokens/s compared with 597 for q4pack in the same benchmark series.
At 17 layers, separate Q4_1 multiply and add rounding restored agreement.
Both 15 and 17 layers passed all 108 checks with zero measured error through
8K. The corrected 17-layer hybrid reached 216 tokens/s with CPU attention.

1. Profile Q4_0 weight reads and test a layout that stores adjacent output rows
   together. Include model upload cost and additional memory use.
2. Compare repeated matched CPU controls at each offload depth and keep the
   accuracy gate separate from timing. The CPU still leads.
3. Test different model widths and longer independent generations. The Q6_K
   specialization currently targets the Llama 1B output shape only.

## Previous measurements

[Six-workstream report](X2-RESULTS.md) covers 279 operation comparisons per path, the 731.5 tokens/s OpenCL run, 8K flash attention, verified Hexagon handoff, the four-backend leaderboard and automatic upstream testing.

[Identical-input replay](ACCURACY.md) isolated a Q4_1 rounding discrepancy and validated a three-layer workaround on 27 checkpoints. Next, test unseen prompts and longer continuations, check whether the 8K kernel improvement survives a full 8K prompt, and measure sustained OpenCL throughput. Keep the Hexagon cap and CPU verification until longer-context accuracy is established.

## Earlier backlog · December 19, 2026

The next decision is whether a device can shorten time to first text without compromising the CPU continuation. Start with the two accuracy failures, then profile, tune and compare against the faster CPU control. Work below can proceed during upstream review. Earlier plans and outcomes follow this tracker.

[First eight-step traces](results/handoff/README.md) reproduced both discrepancies. CPU state round trips matched at all 24 checkpoints. Both OpenCL builds changed the top token at step 7. Keep current routing limits and inspect layer outputs next.

[Layer isolation and performance study](CACHE-STUDY.md) covers the eight requested engineering workstreams. The baseline and tuned device handoffs still have numerical misses. OpenCL passed 26 of 27 checks with five layers and 27 of 27 with two layers and automatic operation offload disabled. Keep the service defaults unchanged. See the [three further portability experiments](candidates/README.md) before considering upstream submissions.

### Upstream queue and monitoring

[Q4_K #35252](https://github.com/ggml-org/llama.cpp/pull/35252) was open with one approval and another review required at the last manual check on December 19. On the lab machine the enabled user timer `x2-argsort-35252.timer` checks GitHub every 30 minutes while the user manager is running. Inspect it with `systemctl --user list-timers x2-argsort-35252.timer` and `journalctl --user -u x2-argsort-35252.service -n 15`.

Only the previously approved argsort submission is automatic on merge. Its watcher verifies the author, revision, upstream rules, duplicate work and patch digest. It stops after submission or when a manual decision is necessary, including closure without merge. Check the result before taking another action. Review and authorize each later submission separately. Queue [repacking before MoE](submissions/README.md) because an upload failure can block the expert test.

### Accuracy and correctness

| ID | Work | Evidence required |
|---|---|---|
| 1 | [2K split tested on three histories](CACHE-STUDY.md#placement-experiments) · expand coverage | The two-layer trial passed 27/27 but trailed CPU. Repeat with longer inputs. Retain the normalized mean squared error (NMSE) limit of 0.001 and compare preferred tokens separately. |
| 2 | [16K split tested](results/cache-study/split-htp-5.csv) · investigate remaining misses | Reproduce FP16 matrix operations with CPU attention. Compare the first eight continuations with a CPU round trip. Repeat with different documents at 16K and 32K before changing routing. |
| 3 | [Isolated cache differences](CACHE-STUDY.md#state-transfer-and-layer-isolation) · trace earlier activations | Compare matched CPU and device activations and KV entries. Locate the first divergent layer and operation, then reduce it to an operation test. |
| 4 | Verify subgroup widths | Record actual subgroup count and width across kernels, local sizes and prompt shapes. Reject unsupported dispatches safely. |
| 5 | Expand regression coverage | Sweep code, documents and reasoning prompts, multiple seeds, lengths and quantizations. Keep unsupported cases separate from failures. |

### Performance

| ID | Work | Evidence required |
|---|---|---|
| 6 | [tile128 reached 655 tokens/s](CACHE-STUDY.md#full-model-tile-trial) | Repeat matched pp2048 runs and evaluate decode. Target 700 with passing accuracy checks and no decode regression. |
| 7 | [Bandwidth measured](CACHE-STUDY.md#bandwidth) · correlate with kernel time | Measure sustained GPU reads, copies and matrix throughput. Compare with CPU and quantify time in the hottest kernels. Label estimates separately from hardware counters. |
| 8 | Tune flash attention | Benchmark long-context attention against existing generic and applicable upstream kernels. Check reference outputs and placement. |
| 9 | Reduce launch overhead | Measure queue and execution times at small batch sizes. Test safe fusion or batching on the largest contributor. |
| 10 | Analyze Q4_K and Q6_K | Profile repacking and matrix operations separately, including tail rows. Validate larger models against CPU before accepting changes. |
| 11 | [16 trials logged](CACHE-STUDY.md#sustained-load-and-power) · repeat over longer intervals | Loop matched workloads after warmup. Record frequency, temperature, power source, elapsed time and rate decay. |

### Candidate contributions

For each candidate, check current upstream and related work, isolate a reproducible failure, test before and after on the same revision, and document any untested device paths. Keep experimental overrides out of upstream patches.

| ID | Candidate | Next check |
|---|---|---|
| 12 | [Detection prototype](candidates/discovery.patch) | Compare extension strings, core OpenCL C features and reported limits. Include a negative device case. |
| 13 | [Shuffle prototype](candidates/shuffle.patch) | Preserve Qualcomm intrinsics when available. Test Khronos-only and unavailable paths. |
| 14 | [Compiler identification prototype](candidates/driver.patch) | Separate runtime capabilities from the Adreno device name and verify selection with Mesa and vendor evidence. |
| 15 | Subgroup validation | Use item 4 to design a per-kernel check and safe fallback for incompatible widths. |
| 16 | ARM SVE flash attention | Compare the local 6.65x result with [#33924](https://github.com/ggml-org/llama.cpp/pull/33924) and [#21958](https://github.com/ggml-org/llama.cpp/pull/21958). Check tail columns and avoid duplicating ongoing work. |
| 17 | Hybrid OpenCL execution | Revisit the scheduler prototype, including CPU repacking, repeated tensor writes and transfer overhead. Require verified placement and a measured end-to-end benefit. |

### Model experiments

| ID | Work | Evidence required |
|---|---|---|
| 18 | [Qwen4 pp256 tested](CACHE-STUDY.md#larger-models) | Compare expert placement and prefill at matched quantization. Trace actual routed operations and measure CPU generation. |
| 19 | [Cascade pp256 tested](CACHE-STUDY.md#larger-models) | Expand the two-layer GPU expert check to more layers and token histories. Compare logits, memory and speed with CPU. |
| 20 | Hexagon prefill and CPU decode | Validate longer histories and file-based service handoffs after item 2. Keep the current opt-in limit until validated. |
| 21 | OpenCL prefill and CPU decode | Include export, import and first generated tokens. Find the crossover against tuned CPU or report none. |
| 22 | Four-backend comparison | Re-run CPU, Vulkan, OpenCL and Hexagon on identical tokens and weights. Publish paired medians, variation, first-text latency, decode, accuracy and actual placement. |
| 23 | Capacity | Increase model size and context separately. Track resident and shared allocations, stop with headroom and document the last stable configuration. |
| 24 | [Battery readings only](results/cache-study/thermal.csv) | Integrate measured power over matched prefill and decode runs. Report joules/token and tokens/watt with sampling method, idle baseline and sensor limitations. |

### Project and community

| ID | Work | Deliverable |
|---|---|---|
| 25 | [Three fixes published in the lab](submissions/README.md) | Include independent patches, proposed PR text, compiler logs, CPU comparisons, model traces and reproduction steps. |
| 26 | Automate upstream compatibility checks | Record the clean master SHA, build, device enumeration, kernel compilation and targeted operation results separately from patched runs. |
| 27 | Build a live dashboard | Read validated benchmark artifacts, show timestamps, revisions, device placement, errors and unsupported cases. |
| 28 | Reduce confirmed Mesa failures | Reproduce outside llama.cpp with a minimal OpenCL program, device details and expected behavior before filing any driver issue. |
| 29 | Document a clean install | Rehearse the native Linux loader, isolated Rusticl, capability probe, build and rollback on a clean environment. |

### Execution order

1. Run items 1 and 2 first. Use items 3–5 to narrow the failures and verify any changes.
2. Measure item 7 before tuning item 6. Use the results to prioritize items 8–11.
3. Prepare items 12–14 alongside upstream review. Recheck evidence before progressing items 15–17.
4. Refresh item 22 using the model, handoff, memory and energy controls in items 18–24. Publish verified results through items 25–29.

## Original work plan

1. Recheck a clean upstream revision, audit overlapping contributions, test the address-space fix and conservative subgroup eligibility before dispatch. Keep submissions separate from local experiments.
2. Profile prefill, tune the hot kernels, compare matched CPU, Vulkan and OpenCL through 8192 tokens. Report measured rates against the 700 tokens/s goal.
3. Select the prefill device from measured prompt length, test state transfer and multi-turn generation, measure first-token latency and memory, and evaluate server integration.
4. Implement routed K-quant and IQ4_XS matmuls where possible, compare to CPU reference, then check Qwen4 and Cascade within bounded memory.
5. Check vendor requirements for speculative decode and MoE optimizations, evaluate Hexagon state transfer and record sustained telemetry.

## Validation

Keep model files local. Use CPU reference outputs, scheduler traces and matched builds. Record unsupported operations separately from failures. Run large jobs sequentially with swap disabled in the job scope. Recheck the clean stock backend independently of all lab patches.

## Outcome

- [PR #35252](https://github.com/ggml-org/llama.cpp/pull/35252) contains only the compiler fix. CI passed. Wait for the outstanding review. The project permits a first-time contributor one open PR at a time. Keep the independent argsort, tail-workgroup and routed matmul fixes local for now.
- The [follow-up measurements](FOLLOWUP.md) cover 8192 tokens, two new tile variants, the preflight fallback and routed expert kernels. The 700 tokens/s OpenCL target remains open.
- The server controller implements automatic routing, a serial memory-saving mode, KV transfer and prefix reuse. It needs realistic traffic, multi-client scheduling and testing before deployment.
- Both MoE splits ran. Prioritize CPU generation. Validate warm Hexagon handoff on real documents with the same package, randomized pairs and longer outputs.
- Portable equivalents of the vendor speculative and dp4a paths and external power measurement remain open.

## Second study plan

1. Build reproducible prompts from source code, a scheduling problem and real project documentation. Sweep 512, 1024, 2048, 4096, 8192 and 16384 tokens with the same 1B Q4_0 model. Record the actual backend, build and token count for every sample.
2. Compare CPU, Vulkan, OpenCL and Hexagon prefill. For CPU generation after state transfer, compare first content, restored tokens, greedy output and numerical probabilities with the corresponding CPU build. Log temperatures and resident memory. Include short prompts and repeat matched trials around the routing threshold.
3. Exercise Qwen4 and Cascade with bounded Hexagon offload and confirm placement from logs. Avoid two resident large models.
4. Package an authenticated loopback service with automatic routing, serialized requests, independent request state and CPU recovery. Test normal, failure and concurrent requests.
5. Prepare isolated, apply-checked OpenCL fixes for argsort, conversion workgroups, expert matmul and subgroup detection. Check the existing PR and avoid competing submissions.
6. Revisit the prefill and routed expert bottlenecks, test changes against reference outputs and retain only demonstrated wins. Publish reproducible lab scripts, data and limitations to the existing public lab.

## Second study outcome

- [42 matched observations and six extra pairs](STUDY.md) cover all six prompt lengths. OpenCL beat its CPU control on the four longest prompts. Vulkan beat OpenCL on all six.
- Hexagon produced the fastest first response in this setup. All 32 full-vocabulary comparisons missed the existing numerical tolerance. Leave Hexagon opt-in while investigating precision. Compare CPU and HTP0 on identical token histories with centered logits and probability distances before expanding the use case.
- [Large-model placement](STUDY.md#where-hexagon-ran-on-the-large-models) was partial. The revised OpenCL expert reduction passed the supported operation checks. Neither split beat its CPU generation control. The microbatch sweep stayed under 700 tokens/s.
- The [local service](SERVICE.md) automatically selects CPU or the configured accelerator and serializes requests. Real traffic, multiple independent slots and a broader quality evaluation remain open.
- [Four isolated patch candidates](UPSTREAM.md) apply to the tested newer revision. PR #35252 passed CI and received an approval. Another review is pending. No additional upstream submission was made.

## Isolation and optimization outcome

The [isolation study](ISOLATION.md) identified the slow CPU flash-attention matrix helper, tested a local replacement, narrowed the Hexagon error to selectable execution paths and improved OpenCL Q4_0 throughput at 2048 tokens. The new CPU baseline changes the routing decision. Recalibrate thresholds before enabling GPU prefill with the faster CPU library. Keep the two-cast argsort correction separate and wait for #35252 to merge before submission.

## SVE and long-context follow-up

The [CPU and Hexagon comparison](SPRINT.md) tested both proposed SVE headers. Keep NEON as the X2 CPU baseline. The newer SVE proposal is close enough to warrant testing on more workloads. The older snapshot includes a pre-existing indexing error for leftover matrix columns.

The FP16 Hexagon configuration missed the first CPU step after a 16K handoff. Both checkpoints passed on one 32K document. The opt-in htp-fp16 service mode routes prompts over 2048 tokens to CPU. Before widening that range, test multiple documents per length and compare more than one generated token on identical histories.
