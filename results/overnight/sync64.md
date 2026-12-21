# Where OpenCL waits

A 64-token Llama 1B control on the portable a1b437e module used 17/17 layers and two host threads. All four prefill and continuation winners matched CPU. Normalized squared errors were 0.000387 and 0.000565. Sampled peak was 55.6 °C. The first round took 2423 ms including cold setup. Exclude it from steady-state comparisons.

The three warm rounds each issued 292 kernels, nine event waits, one read, six writes and zero queue finishes. Median prefill was 208.207 ms. Median time inside clWaitForEvents was 205.978 ms and median kernel submission time totaled 0.968 ms. These timers include device work and scheduling. Concurrent calls can overlap. A long wait cannot establish the speedup from removing that wait. Trace event dependencies and identify independent host work before changing scheduling.

## Why the archived 8K run has 2,640 finishes

The separate experimental attention path in install-attention.py fences before each layer and after every bounded slice to prevent driver coalescing. Four 2,048-query batches with 2,048 through 8,192 keys allow 128, 64, 42 and 32 queries per slice. That produces 16, 32, 49 and 64 slices per layer. Across 16 layers, 2,576 slice finishes plus 64 entry finishes account for the entire count. The recorded attention events alone total 323.25 s against 380.36 s elapsed. The remainder includes other kernels and host work. Keep the slice safeguards. No new long-context GPU run was attempted.

## Reproduction

Inside the normal lab guard run `bash sync-control.sh MODEL IDS >control.csv 2>control.log` with the existing 64-ID control fixture. Then run `python3 sync-report.py control.csv control.log` from the repository root. See [per-call totals](sync64.csv). The timer adds no queue barriers. The first instrumentation attempt aborted before completing a round because the loader was local to the module. The wrapper now links the ICD loader explicitly and checks symbols before device use.
