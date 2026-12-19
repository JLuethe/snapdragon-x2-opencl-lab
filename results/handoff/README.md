# Eight CPU continuation steps after accelerator prefill

December 19, 2026 · Adreno X2-90 and Hexagon on native Linux 7.3.8-25-omarchy-ssdtest. The traces use Llama 3.2 1B Instruct Q4_0 with SHA-256 `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8`. Each row compares the entire vocabulary with the matching CPU build. This is a numerical diagnostic on one document per length.

## Results

| Prefill | Steps at or above 0.001 NMSE | Peak NMSE | Top-token matches including prefill |
|---|---|---:|---:|
| [Hexagon FP16, 16K](htp.csv) | 1, 2, 5 | 0.002185 | 9/9 |
| [OpenCL baseline, 2K](guard.csv) | 1, 2, 5 | 0.001441 | 8/9 |
| [OpenCL tile48, 2K](tile48.csv) | 1, 2, 4 | 0.001520 | 8/9 |

Each prompt-end and first continuation NMSE reproduced the earlier measurements. All 24 CPU-only continuation checkpoints had zero measured logit error. The device paths already showed small differences before export. This control cannot distinguish device computation from device-specific state export or conversion.

Both OpenCL variants selected a different top token from the CPU at step 7, even though NMSE passed at that step. The test kept feeding the CPU token, so step 8 still uses the same history. Retain the NMSE gate and report token agreement separately. Do not expand service routing based on these samples.

The second OpenCL run reproduced both CSVs byte for byte with regenerated prompt IDs. At step 7 the [two-token comparison](rank-flips.txt) shows the CPU favored token 765 over 36821 by 0.0063 logits. Both restored states favored 36821, by 0.0234 for baseline and 0.0398 for tile48. This near tie explains how a small change can alter greedy output. It does not identify the source of the numerical difference.

Next compare per-layer keys and values at the end of prefill, test another document and inspect the earliest operation where the two paths diverge.

## Method

1. Prefill on CPU, save its sequence state and generate eight greedy tokens without interruption. Retain each logit vector.
2. Clear the CPU context, import its own saved state and feed the same eight tokens. The CPU rows isolate the CPU state round trip.
3. Prefill on the accelerator. Device step 0 measures prompt-end logits before export. Import the device state into the CPU context and replay the same eight CPU tokens. Device steps 1–8 measure CPU continuation after the handoff.

Every path receives identical token IDs within a comparison. NMSE must be below 0.001. The shift is the difference in mean logit, centered NMSE removes the mean of each vector and TV measures total variation between the probability distributions. Top-token agreement alone cannot establish a pass.

## Reproduction

Use the [lab setup](../../README.md), the [OpenCL baseline and tuned builds](../../ISOLATION.md) and the [Hexagon package](../../SERVICE.md). The OpenCL host is 5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5 with the NEON CPU override. Hexagon uses b12973 with FP16 matrix operations and CPU attention. The two builds have separate CPU references. Run from the lab root with MODEL pointing to the 1B GGUF.

```bash
python3 trace-prompts.py "$MODEL"
./trace-handoff.sh "$MODEL" htp .lab/document-16384.txt >.lab/trace-htp.csv
./trace-handoff.sh "$MODEL" guard .lab/document-2048.txt >.lab/trace-guard.csv
./trace-handoff.sh "$MODEL" tile48 .lab/document-2048.txt >.lab/trace-tile48.csv
python3 verify-traces.py
```

Run each command independently. A completed diagnostic has a header and 17 rows. Exit 1 means a numerical miss when the trace is complete. The verifier checks the committed CSV files and returns 1 if any trace misses the limit. The prompt generator prints SHA-256 over the JSON token list.

| Length | Expected token digest |
|---|---|
| 2048 | cbc38f4af4629aec5f49968479a1a7c6df79ed61a3ff39cf47aa7f62c25e2fc9 |
| 16384 | badda5ad45125b1725c8a06dbe1ceb7b1fe2d0d52ceac030dc24236dc09196f2 |
