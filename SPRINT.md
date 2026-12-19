# SVE proposals and long-context Hexagon checks

This round tests the two proposed ARM SVE implementations against our NEON fix and checks whether the [short-context Hexagon results](ISOLATION.md#hexagon-precision) extend to longer documents. The Zenbook A16, native Linux kernel and Llama 3.2 1B Instruct Q4_0 file match the [original study](STUDY.md).

## CPU comparison

We kept llama.cpp 5ceda6d, the model and the native host libraries fixed. For each CPU variant the only object replaced in libggml-cpu was ops.cpp. The control uses the existing NEON build from [the isolation study](ISOLATION.md). Both SVE variants compile ops.cpp with the original native GCC settings. On this X2 the default SVE vector length was 16 bytes. Disassembly confirmed SVE fused multiply-add instructions in both proposed builds and NEON instructions in the control.

- [PR #33924](https://github.com/ggml-org/llama.cpp/pull/33924) applies to this revision. We used [its exact header](https://github.com/ggml-org/llama.cpp/blob/81f12dde2988601219142cba7deba045b639649b/ggml/src/ggml-cpu/simd-gemm.h).
- [PR #21958](https://github.com/ggml-org/llama.cpp/pull/21958) predates changes to the tail handling and did not apply cleanly. We substituted [its entire original header](https://github.com/ggml-org/llama.cpp/blob/2ecb1833e2048f3bef40be77cc40897793688d74/ggml/src/ggml-cpu/simd-gemm.h) without editing it. This also brings in older code outside the new SVE implementation. The results characterize those snapshots on this host.
- [The build script](sve-build.py) pins both commits and verifies the Git blob IDs. Separate output files keep the original libraries intact.

### Prompt processing

[Individual samples](results/sprint/cpu.csv) use 12 threads pinned to CPUs 6–17, CPU only, flash attention, repacking, batch 2048 and microbatch 512. Each process evaluates 512, 2048, 4096 and 8192 tokens in order, one sample each without an extra warmup. The first pass runs NEON, #33924 and #21958. The second reverses that order. The means below are tokens/s from two process starts. Small gaps should be retested before choosing a winner.

| CPU variant | 512 tokens | 2048 tokens | 4096 tokens | 8192 tokens |
|---|---:|---:|---:|---:|
| NEON ops.cpp | 1684.64 | 1326.67 | 1021.18 | 676.60 |
| #33924 SVE | 1689.89 | 1295.86 | 995.77 | 659.44 |
| #21958 SVE | 1673.03 | 1285.57 | 984.94 | 650.50 |

**Keep the NEON build for this laptop.** #33924 was within 0.4% of NEON at 512 and about 2–3% behind at the longer lengths. #21958 was about 4% behind at 8192. Both proposals recovered most of the performance lost to the native scalar path, which [previously measured 360 tokens/s at 2048](ISOLATION.md#cpu-flash-attention). That scalar result came from an earlier session. The differences among the three fast builds are small relative to that improvement.

### Numerical checks

Both SVE builds passed [3160 of 3160 CPU FLASH_ATTN_EXT checks](results/sprint/attention.csv) with FP16 keys. The stored hash covers the sorted test parameters and matches the earlier NEON run. The NEON correctness baseline was reused. All performance samples were measured again.

An [independent matrix test](gemm-check.cpp) exercises cases outside typical attention widths. It checks every output of C += A × B against an exact integer reference. M ranges over 1, 3, 4, 5 and 8, K is 7 and N ranges over 1, 3, 4, 5, 15, 16, 17, 64 and 128.

| Header | [Cases passing](results/sprint/shapes.csv) |
|---|---:|
| Local NEON | 45/45 |
| #33924 | 45/45 |
| #21958 as published | 30/45 |
| #21958 with one local indexing correction | 45/45 |

The 15 mismatches occurred when at least four rows were processed and the column count left a remainder after vectors of four floats. The older scalar remainder loop reads `A[i + kk]` where row-major indexing requires `A[i * K + kk]`. That expression [already existed in the older base](https://github.com/ggml-org/llama.cpp/blob/a6206958d28a064564ef132091b9c617ae005f49/ggml/src/ggml-cpu/simd-gemm.h#L81). The standard flash-attention test and the standalone helper check cover different shapes. The [one-line control](gemm-check.sh) is only used for this matrix check. A mismatch in this helper does not establish a wrong model answer on the tested 1B dimensions.

## Hexagon at 16K and 32K

We selected FP16 HMX matrix operations and CPU attention with GGML_HEXAGON_MM_SELECT=2 and GGML_HEXAGON_FA_SELECT=0. These were the settings that passed [32 short-context checks](results/isolation/htp20.csv). Both contexts use the same b12973 package and a 33,792-token context window. The CPU control uses zero offloaded layers. [HTP0 loaded 17 layers](results/sprint/placement.txt), with CPU fallback for attention. Prompt evaluation runs in 2048-token chunks with a 512-token microbatch. The [document task](study.py) uses public llama.cpp server documentation. The 16K token hash matches the earlier study.

The [direct test](results/sprint/htp.csv) compares the entire vocabulary at prompt end. It then copies sequence state into a cleared CPU context, consumes the same CPU-selected token on both paths and compares the next logits. The threshold is unchanged at NMSE below 0.001 at each checkpoint. Total variation compares the softmax distributions. The gpu_ms field measures HTP evaluation including its CPU operations. Times exclude setup and tokenization. These are single evaluations per length, CPU first. Short builds and tokenization on cores 0–5 overlapped parts of the run.

| Prompt | CPU | HTP + transfer | Transfer alone | CPU time / hybrid time | Prompt NMSE | Next-step NMSE |
|---|---:|---:|---:|---:|---:|---:|
| 16,384 | 46.46 s | 39.04 s | 157 ms | 1.19× | 0.000255 | **0.001679** |
| 32,768 | 174.14 s | 159.51 s | 89 ms | 1.09× | 0.000504 | 0.000580 |

**Three of four checkpoints passed.** The top token agreed at every checkpoint. The 16K next step exceeded the threshold even after centering the logits (0.001078). The total variation there was 0.00545. The largest probability difference by total variation occurred at the 32K prompt end (0.01646), where NMSE passed. These measurements do not establish answer quality. The longer prompt produced a smaller next-step error. These two prompts cannot establish a safe cutoff.

The state payloads were approximately 512 MiB and 1 GiB. The larger copy happened to finish faster in this sample. A single trial per size cannot establish transfer scaling. The 16K result includes a smaller speedup than our earlier default Hexagon result, which failed all of the short checks. The earlier server study timed first streamed content with a different attention and matrix configuration, so the direct timings are not interchangeable with it. Keep the lower-error path experimental.

The [local service](SERVICE.md#routing) now has an opt-in `--backend htp-fp16` mode. It uses the paired CPU for prompts over 2048 tokens. This is a conservative choice based on the four previously tested short inputs and the 16K miss. The 32K check used the direct harness, outside the 18,432-token service limit.

### First streamed text

A separate [paired llama-server run](results/sprint/server.jsonl) used the same 16K token hash with the workers already loaded. This test uses an 18,432-token context, saves the sequence to a file and re-evaluates the last prompt token on CPU. First text took **39.96 s with Hexagon versus 46.57 s on the package CPU**. The accelerated measurement includes 210 ms for slot transfer. Both returned the correct flag, `--slot-save-path`. Their 64-token greedy outputs agreed through token 25 and then diverged. This single lookup cannot establish general accuracy.

The [routing check](results/sprint/routing.jsonl) sent 1756 tokens through Hexagon, reused the resident worker on a shorter request, and kept 2056 tokens on CPU. The test also verified authentication, rejection of malformed requests, concurrent callers and cleanup. The service remains opt-in and was stopped after testing.

## Reproduction

Start with the pinned [host setup](README.md) and the [Snapdragon runtime](SERVICE.md). Use the same model for all commands. Run from the repository root. The SVE build uses the host Unix Makefiles link command and compile database. Leave the original short-context test settings unset.

```bash
./cpu-ab.sh build
python3 swap-ops.py
python3 sve-build.py
./gemm-check.sh >.lab/shape.csv
LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" taskset -c 6-17 \
  .lab/host/bin/test-backend-ops test -b CPU -o FLASH_ATTN_EXT -p 'type_K=f16,' --output csv >.lab/opsfa.csv
# A numerical miss returns 1. Verify both rows were emitted.
./long-htp.sh "$MODEL" >.lab/long20.csv 2>.lab/long20.log
./sve-test.sh "$MODEL"
STUDY_DOCUMENT_16K=1 GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_FA_SELECT=0 \
  ./study.sh "$MODEL" htp-cpu htp >.lab/worker20.jsonl
python3 test-service.py "$MODEL" htp-fp16 >.lab/fp16-service.jsonl
python3 -m unittest test_routing
python3 compare-sprint.py
```

The last command verifies the published samples. Use python3 compare-sprint.py --collect to replace them with local results after running the experiments.
