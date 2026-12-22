# CPU backend review notes

The isolated target is llama.cpp 59b7165 on Linux AArch64. Keep the routed experiment separate. The first dense candidate covers Q4_K × Q8_K, contiguous F32 activations and output, M=1024 or 4096, K=4096, N=64 or 96, and four workers. Limit use to the validated streaming vector length and hardware capabilities. Keep reference computation, other shapes and CPU_REPACK buffers on their current paths. Require a runtime feature check before entering any streaming code. Build the SME translation unit separately.

### Reproduction

1. Run sme-direct-input.sh in a new directory and confirm all dispatch and repack counts, 8,064 quantizer tests and exact graph comparisons.
2. Run sme-sustained.sh with a fresh output directory and the previous validated directory. Review [paired results](SME-K.md).
3. Verify the ordinary CPU graph and CPU_REPACK individually. The two references can round differently. Check compiler contraction, activation ties and zero rows.
4. Before proposing default dispatch, exercise non-SME hardware, other streaming lengths, sanitizer builds, worker-count changes and real inference. Require paired prefill and decode, memory peak and exact logits on the same models with and without the candidate.

The experimental module generator is specific to the local build. An upstream patch needs native build integration and independent tests. Do not submit this generator or the source-text substitutions as production dispatch.

## IQ4_NL variant

[Native storage results](SME-K.md) now provide a concrete alternative that fits the repack backend. Keep the existing weight storage, Q8_0 conversion and decode implementation. Dispatch after the worker barrier for the verified shapes. The generator in sme-iq-native.py demonstrates the insertion point. The separate SME object consumes the interleaved buffers directly. The processor check must be uniform across workers and the object isolated from ordinary CPU builds. The synthetic fixture found a much smaller whole-graph gain than the isolated multiplication. Hold submission until representative large-model validation, cross-platform builds and upstream review of the interface.

## Native IQ4_NL hook review

A separate, opt-in experiment consumes CPU_REPACK buffers in their existing ARM 4×4 layout. Run `python3 sme-review-patch.py PINNED_LLAMA_CPP VALIDATED_NATIVE_RUN CURRENT_REPACK_CPP` under the guard to emit the hook diff. The exporter requires the original b12973 method body and removes the laboratory environment switches. It rejects changes in the matrix path.

Tested against [llama.cpp 3f463db](https://github.com/ggml-org/llama.cpp/commit/3f463db4e79139350ce5ab235de63bcc4bb5efdd). The diff applied with zero fuzz. AArch64 syntax checks passed with GGML_CPU_EXPERIMENTAL_SME_IQ4_NL both defined and undefined using the matching headers and local CPU compiler flags. Using older b12973 headers with current source failed on new quantization types.

The diff is one component of the proposal. Enabling it requires a separate SME object from sme-iq-native.c, guarded discovery and a uniform dispatch decision across workers. Before submission, test heterogeneous streaming lengths and unsupported hardware, link the current tree and obtain trained-model logits and timings. A successful syntax check establishes none of those outcomes.
