# CPU backend review notes

The isolated target is llama.cpp 59b7165 on Linux AArch64. Keep the routed experiment separate. The first dense candidate covers Q4_K × Q8_K, contiguous F32 activations and output, M=1024 or 4096, K=4096, N=64 or 96, and four workers. Limit use to the validated streaming vector length and hardware capabilities. Keep reference computation, other shapes and CPU_REPACK buffers on their current paths. Require a runtime feature check before entering any streaming code. Build the SME translation unit separately.

### Reproduction

1. Run sme-direct-input.sh in a new directory and confirm all dispatch and repack counts, 8,064 quantizer tests and exact graph comparisons.
2. Run sme-sustained.sh with a fresh output directory and the previous validated directory. Review [paired results](SME-K.md).
3. Verify the ordinary CPU graph and CPU_REPACK individually. The two references can round differently. Check compiler contraction, activation ties and zero rows.
4. Before proposing default dispatch, exercise non-SME hardware, other streaming lengths, sanitizer builds, worker-count changes and real inference. Require paired prefill and decode, memory peak and exact logits on the same models with and without the candidate.

The experimental module generator is specific to the local build. An upstream patch needs native build integration and independent tests. Do not submit this generator or the source-text substitutions as production dispatch.
