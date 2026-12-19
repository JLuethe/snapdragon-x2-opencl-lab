# X2 OpenCL work plan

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
