# What changed the X2 results?

These experiments use the same Zenbook, kernel and Llama 3.2 1B Q4_0 model as the [first-content study](STUDY.md). They change the interpretation of that study. Its local CPU control hit a slow implementation of flash attention. Use the revised CPU baseline below when deciding whether GPU prefill is worthwhile.

## CPU flash attention

At [5ceda6d](https://github.com/ggml-org/llama.cpp/blob/5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5/ggml/src/ggml-cpu/simd-gemm.h#L7-L15), defining the ARM SVE feature macro excludes the fixed-width vector implementation of simd_gemm. This ARM build then selects the [scalar source loop](https://github.com/ggml-org/llama.cpp/blob/5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5/ggml/src/ggml-cpu/simd-gemm.h#L247-L267). Tiled flash attention calls that helper for both matrix products. Their cost grows with context length.

[CPU measurements](results/isolation/cpu.csv) below use two samples per row, flash attention, repacking, a 512-token microbatch, 12 threads on cores 6–17 and no accelerator. Local variants keep the same llama-bench executable. The package is a separate reference.

| CPU backend | pp2048 tokens/s |
|---|---:|
| Original GCC native build | 360.19 |
| GCC ARMv8.6-A with FP16 and i8mm | 1331.25 |
| Clang with the same target | 1334.94 |
| GCC with SVE added to that target | 360.88 |
| Native GCC with just ops.cpp compiled for NEON | 1342.90 |
| Same object substitution with just simd_gemm forced scalar | 381.83 |
| Snapdragon b12973 CPU | 1089.16 |

The [single-object control](swap-ops.py) isolates the bulk of the gap. It retains the native quantization and packing objects. Forcing only the scalar helper in the replacement translation unit brought back the slowdown. This explains the local regression without needing to infer Qualcomm's exact compiler flags. SVE can still help other kernels. The test does not establish a general preference for one instruction set.

The mixed library [passed 3160 FP16-key flash-attention checks](results/isolation/cpu-fa.csv). The mixed build also reached 1067 tokens/s at 4096 and 720 at 8192, compared with the earlier OpenCL rates of 427 and 349. The 8192 measurement is one sample. Separate builds on cores 0–5 overlapped some short CPU trials. The CPU results vary across sessions. For example, the mixed build reached 1533 at 2048 during the longer sweep.

On the [16,384-token document rerun](results/isolation/document.jsonl), first text arrived in **42.70 seconds**, down from 284.10 seconds on the original local CPU build. The token hash matched both earlier builds and the answer began with the correct slot flag. The peak CPU sensor read 95.4 °C. This one run finished ahead of the earlier Snapdragon package CPU (46.31 s), Vulkan (51.37 s) and original guarded OpenCL (63.92 s). These runs were in different sessions. The optimized OpenCL kernel has only been timed through 2048 tokens. The original 6.45 s Hexagon result used the default path that failed numerical checks.

## Hexagon precision

The [diagnostic](handoff.cpp) checks full logits before state export and again after importing KV into the package CPU context and consuming the CPU's chosen token. The four token histories have lengths 64, 512, 1024 and 2048. The earlier [CPU transfer control](results/study/control.csv) had zero error. New CSV columns give the mean logit shift, NMSE after removing each vector's mean, and total variation distance between softmax distributions. Total variation is half the sum of absolute probability differences. A uniform logit shift leaves it unchanged.

The [selector sweep](precision.sh) sets MM_SELECT and FA_SELECT through the GGML_HEXAGON environment variables. Values request the preferred path and allow internal fallback. Each row has eight checkpoints. Only the original uncentered NMSE threshold of 0.001 determines the pass count.

| Matrix / attention selector | Passed | Max total variation | HTP path at 2048, ms |
|---|---:|---:|---:|
| Defaults | 0 | 0.05168 | 226 |
| 3 / 2 | 0 | 0.05168 | 228 |
| 2 / 3 | 7 | 0.01556 | 354 |
| 2 / 2 | 7 | 0.01556 | 355 |
| 2 / 1 | 8 | 0.01903 | 3782 |
| 2 / 0 | 8 | 0.01733 | 865 |
| 1 / 1 | 7 | 0.01960 | 7572 |
| 0 / 0 | 8 | 0.01948 | 2010 |

Requesting FP16 HMX matrix multiplication (2) in place of the default integer-preferred path removed most of the error. Changing attention alone from default to 2 had no measured effect. With matrix mode 2, the remaining failure was the next-token checkpoint at 64 tokens. Disabling HTP flash attention (0) also fixed that case. These switches isolate backend paths, without identifying the exact instruction responsible. Disabling both operations still leaves other HTP operations active.

The [four-round repeat](results/isolation/htp20.csv) of mode 2 / 0 passed 32 of 32 checkpoints with matching top tokens. The maximum NMSE was 0.0009565, close to the gate. These repeated token histories provide a reproducibility check, with only four distinct prompts.

The default 2048-token next-step NMSE of 0.01584 fell to 0.00660 after centering, with total variation of only 0.00034. The largest probability change was on the 1024-token next step. A single error metric cannot summarize all these effects. Timings above measure model evaluation only, excluding transfer, startup and generation. The direct harness uses a 4096-token context. See the [16K and 32K follow-up](SPRINT.md#hexagon-at-16k-and-32k) for longer inputs.

## OpenCL Q4_0

The [44-configuration sweep](results/isolation/blocks.csv) varied workgroup tiles, per-thread tiles and local storage. It excludes shapes where the original loader would issue excess rows. Each accepted variant matched 257 synthetic CPU reference elements. The fastest median was 3.25 ms with 64×64 workgroup tiles, 4×8 per thread and half-precision local buffers. The corresponding FP32 measurement was 4.02 ms. Synthetic inputs are exactly representable in half precision.

The optional tile48 module keeps 128 threads and FP32 accumulation. Only the local weight and activation buffers change from float to half, cutting their combined size from 16 to 8 KiB. This rounds intermediate values. It [passed 122 supported checks](results/isolation/tile48.csv) with 42 unsupported. It uses the guarded experimental source tree with the original indexing restored for Q4_0.

[Full-model runs](results/isolation/opencl.csv) used tile48, guard, guard, tile48 in that order with two trials per length per process, 17 layers offloaded, flash attention and a 1024-token microbatch. The per-process means at 2048 tokens were 597.39, 489.47, 487.17 and 615.04 tokens/s. The combined result was **606.22 versus 488.32 tokens/s**, a 24.1% improvement. At 512 tokens the candidate varied considerably between launches. This is a local result on one model. It falls short of the 700 tokens/s goal and the corrected CPU control.

On the [same four prompts](results/isolation/precision-tile48.csv) both guard and tile48 matched all eight top choices. Each missed one NMSE check after import at 2048 tokens. [Guard](results/isolation/precision-guard.csv) measured 0.001427 and tile48 measured 0.001048. The GPU error cannot be attributed entirely to the new local storage. Keep this kernel optional. The direct test uses the mixed CPU library on both paths.

## Reproduce

Use the host and lab module builds in [the follow-up](FOLLOWUP.md) with Unix Makefiles and the same 1B model. The object replacement uses CMake's link.txt from this specific build. It writes separate libraries under .lab. No system libraries are replaced.

```bash
./cpu-ab.sh build
python3 swap-ops.py
for v in stock neon clang pkg scalar sve ops; do
  ./cpu-ab.sh "$v" "$MODEL" >".lab/repro-$v.json"
done
./cpu-ab.sh ops "$MODEL" -p 4096,8192 -r 1 >.lab/repro-long.json
LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" taskset -c 6-17 \
  .lab/host/bin/test-backend-ops test -b CPU -o FLASH_ATTN_EXT -p 'type_K=f16,' --output csv >.lab/opsfa.csv
./precision.sh "$MODEL"
./recheck.sh "$MODEL"
./tune.sh blocks >.lab/blocks.csv
./tile-build.sh tile48
./stock-run tile48 test-backend-ops test -b GPUOpenCL -o MUL_MAT -p 'type_a=q4_0,' --output csv >.lab/ops48.csv
python3 summarize.py .lab/ops48.csv
i=0
for v in tile48 guard guard tile48; do
  i=$((i+1))
  ./measure.sh "$v" "$MODEL" ".lab/mat-$i-$v" -ub 1024 -p 512,2048 -n 0 -r 2 -fa 1
done
./q4-check.sh "$MODEL"
python3 verify-isolation.py
```

The diagnostic sweeps report a gate status of 1 for a missed tolerance. The final command checks the archived data. To experiment with the lower-error Hexagon configuration, use the following command with the [local service](SERVICE.md). The original defaults remain available for comparison.

```bash
./serve.sh "$MODEL" --backend htp-fp16
```
