# Draft for Vulkan maintainers

## Adreno X2-90 matrix accumulation changes the next CPU token after Vulkan prefill

On native Linux with Mesa Turnip I can reproduce a prompt and handoff accuracy difference on a Llama 3.2 1B Q4_0 model. This uses the Vulkan library built from d5e0eb68 and a local evaluation harness. The pinned configuration and reproduction commands are in the [precision study](../VULKAN-PRECISION.md).

For each of 100 short inputs, I evaluated CPU and Vulkan prefill with cleared state. I restored the Vulkan state on CPU, then fed the same reference token in each context. A case clears the numerical screen if prompt and next logits each have NMSE below 0.001. This is a local threshold. The table also records argmax agreement.

| Requested precision | Clears screen | Prompt winner | Following winner |
|---|---:|---:|---:|
| Default |47|98|98|
| FP32 for attention projection matmuls |67|96|97|
| FP32 for feed-forward projection matmuls |69|98|98|
| FP32 for both in blocks 0–15 |81|97|98|
| Disable F16 |82|97|97|

Three of the first six greedy 12-token continuations changed even with higher precision requested for both sets of projections. In a separate matrix-level check all eight batched Q8_0 projections from Qwen4 and Cascade had lower NMSE with FP32 accumulation. Four single-column cases were unchanged. This result needs validation beyond one driver.

### Proposed upstream direction

Add a precision regression fixture for Q8_0 MUL_MAT shapes including K=4096, M=2688, N=1/16/64. Exercise the default and GGML_PREC_F32 requests on identical weights and input tensors. Report pipeline selection along with error. Keep global defaults unchanged pending a shader trace and replication on an independent driver. Would maintainers prefer the fixture in test-backend-ops or a separate Vulkan-specific test?

### Before posting

Confirm module and host revisions, record the exact driver build, remove any dependency on private input fixtures, and reproduce with a current upstream checkout. AI assistance was used in the harness, analysis and draft.
