# Cascade model selection

Set CASCADE_MODEL to an absolute, single-file GGUF path for the Cascade branch. The default remains the original Q4_K_M. CASCADE_RUNTIME points at the checkout containing the Python environment and gguf-py. The model check rejects symlinks, shards, truncated tensors and incompatible layer 51 expert shapes. Use unique filenames per variant. Explicit overrides have separate result labels for placement, layout, HTP and expert benchmarks. CPU results use the model basename.

Under the lab guard, set LAB_PREFLIGHT=1 to inspect model selection without starting a benchmark. For example, with V pointing to the Cascade research checkout, use the following command inside the guarded shell.

```sh
CASCADE_MODEL="$V/models/v2a.gguf" LAB_PREFLIGHT=1 bash expert-bench.sh cascade cpu
```

All five preflights identified V2a with IQ4_NL up experts. A valid tensor shape does not imply GPU support. Verify actual device dispatch before reporting acceleration. Keep the original baseline and V2a series separate.
