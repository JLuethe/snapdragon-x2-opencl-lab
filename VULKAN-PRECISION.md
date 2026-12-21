# Selective Vulkan accumulation on Turnip

Llama 3.2 1B Q4_0 on the X2-90 with the d5e0eb68 Vulkan module from #35275. The harness requests FP32 accumulation on named matmuls in selected transformer blocks before scheduling. The mask records the callback's requests across a context. Verifying shader arithmetic would require shader inspection. Disabling F16 is a separate backend setting.

[100 distinct short prompts](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/validation100.txt) use the same context pair with state cleared per case. Compare final prompt logits and the following CPU step after transferring the GPU sequence state and feeding the CPU reference token. Require normalized mean squared error below 0.001 at both steps.

| Mode | Both errors pass | Prompt winner matches | Following winner matches |
|---|---:|---:|---:|
| Default |47|98|98|
| Request FP32 accumulation in block 0 |51|97|97|
| Attention projections only |67|96|97|
| Feed-forward projections only |69|98|98|
| Request FP32 accumulation in blocks 0–15 |81|97|98|
| Disable F16 |82|97|97|

For free generation, CPU and hybrid each picked their own greedy tokens on the first six prompts. With all 16 blocks selected, only 3/6 continuations matched for 12 tokens. Common prefixes were 12, 5, 12, 12, 11 and 1 tokens. All six passed both error thresholds. This rules out using that test alone as a generation guarantee.

On one 64-token seed the default prompt error was 0.0011724. Requesting higher precision for block zero alone passed both steps. Prefixes of 4, 7 and 12 failed the following step. Selecting only attention projections across all blocks yielded 0.000733 and 0.000716. Feed-forward only yielded 0.000475 and 0.000745. Block zero alone passed only 51 of the 100 broader checks. These single-seed screens cannot set a model-wide precision policy.

## Reproduction

Use the existing lab build and guarded launch environment. H points to the HexEngine lab and M to the model. The scripts preserve prior label logs and fail on incomplete attempts.

```sh
bash vk-suite.sh build
bash vk-suite.sh check .lab/vk-suite/seed.txt all 65535 0 1
bash vk-suite.sh ordinary "$H/validation100.txt" all 0 0 100
bash vk-suite.sh first100 "$H/validation100.txt" all 1 0 100
bash vk-suite.sh attn100 "$H/validation100.txt" attn 65535 0 100
bash vk-suite.sh ffn100 "$H/validation100.txt" ffn 65535 0 100
bash vk-suite.sh hundred "$H/validation100.txt" all 65535 0 100
bash vk-suite.sh full32-hundred "$H/validation100.txt" all 0 0 100
bash vk-suite.sh free "$H/validation100.txt" all 65535 12 6
bash vk-masks.sh default attn ffn prefix-{1..15} omit-{0..15}
python3 vk-report.py
```

[Measurements](results/precision/observations.csv) include cold starts. [Layer sensitivity](results/precision/sensitivity.csv) ranks single omissions by the worse of the two errors relative to the full mask. Changes can cancel. No universal Adreno default is justified yet. An upstream reproducer should compare actual shader choices and state-transfer accuracy with the existing precision API before proposing a backend change.

## Qwen4 and Cascade projection screen

This test reads individual real Q8_0 tensors from the Qwen4 UD-Q4_K_XL first shard and Cascade V2b, then supplies seeded FP32 activations. It maps no full model and uses no attention state. The CPU reference is ggml on cores 0–1. The [Qwen4](results/precision/qwen.csv) and [Cascade](results/precision/cascade.csv) results show lower NMSE with FP32 accumulation requests on every 16- and 64-column matrix. All four single-column operations were unchanged. The largest reduction was on Cascade SSM output, from 0.00010094 to 0.00001425 at 64 columns.

Run in the b12973 model environment with Q4_MODEL set to the Qwen4 first shard and V to the Cascade research root. The GPU harness uses the same Vulkan module as above and the [fanout module](FANOUT.md) for OpenCL. The Q8_0 projections are separate from the Q4_0 fusion path.

```sh
bash vk-projection.sh build
bash vk-projection.sh qwen
bash vk-projection.sh cascade
for model in qwen cascade; do
    for gpu in vk fp cl; do
        bash projection-compare.sh "$gpu" "$model" || break 2
    done
done
python3 projection-report.py
```

[Comparison](results/precision/comparison.csv) uses seven synchronized samples per case after one warmup. The CPU column is the median of the three matched CPU medians. Data transfers, model loading and shader compilation are excluded. At 64 columns Cascade SSM output took 1.28 ms in Vulkan FP32, 2.50 ms on OpenCL and 9.98 ms on this two-thread CPU. At 16 columns the Qwen4 shared gate took 159 µs on OpenCL and 264 µs on CPU. The Qwen4 single-column cases favored CPU. Largest sampled peak 54.0°C.

The earlier cl- and vk- files retain exploratory means from three dispatches with only a final synchronization. They contain outliers, including a 4 ms CPU result on Qwen4 down. Use the median files for comparisons. These isolated results cannot select an end-to-end backend. The machine had very little free swap and roughly 21 GiB available RAM, so full GPU placement of the 36 GB Qwen4 or 19 GB Cascade model was excluded.

## December 21 checks

[Retrospective split](results/precision/holdout.csv) using vk-holdout.py on 60 training IDs and 40 held back. Require both winners and both errors below 0.001. Previously published aggregate results mean this is exploratory. Of the five request masks the full mask led at 48/60. On the other 40, default passed 16, block zero 18, attention 22, feed-forward 24 and all blocks 28. Disabling F16 separately passed 27. Attention and feed-forward both failed on 14 of 40. Eleven attention failures and nine feed-forward failures persisted with all blocks requested.

The three largest positive error increases on the separate seed when omitting a layer were blocks 5, 13 and 3. Selecting just these blocks (8232) passed [one of four cases](results/precision/restore-mask.csv) at validation IDs 60–63. The harness checked sequence positions and repeated the same CPU step from each saved state. All repeated vectors matched exactly within their respective path. [Margins](results/precision/restore-margins.csv) show CPU gaps of 0.00773 on the following step of ID 60 and 0.01658 on the prompt of ID 63 where winners flipped. ID 62 kept both winners but missed the error gate. Peak 52.3°C. Reject this mask. The old 100-case archive lacks per-logit margins.

[Two V2a projections](results/precision/cascade-v2a.csv) reproduced all six V2b error pairs. The original Q4_K_M is absent. On both Cascade and Qwen4 a single column showed no change. The quantized vector route at d5e0eb68 uses ggml_vk_mul_mat_vec_q_f16 while the matrix route passes ggml_prec_get_acc into pipeline selection. Both wider cases changed outputs. These observations do not establish the accumulator instructions used by each shader.

[Transfer-inclusive timings](results/precision/transfers.csv) cover input copy, graph execution, output read and synchronization on the V2a SSM output projection with resident weights. Two passes reverse CPU/device ordering. Each takes seven samples after a warmup and checks repeat equality. At 64 columns the Vulkan medians were 1.28–1.34 ms, OpenCL 3.16–9.73 ms and two-thread CPU 10.08–10.10 ms. Peak 53.5°C. The single-column CPU outlier of 7.00 ms and large OpenCL spread limit comparisons. Vulkan's 64-column NMSE was 0.000101 vs OpenCL 0.0000142. These results apply only to this matrix.

Use fresh private N directories with H, V and M set as for the lab. Run vk-restore.sh for the four short prompts and projection-transfer.sh for the single projection. For the two-matrix audit use the guarded vk-projection harness with V2a instead of V2b and a distinct output directory. Keep long-context and unstable attention tests supervised.

## Offline SPIR-V audit

Run python3 vk-arithmetic.py in the guarded CPU runner with the d5e0eb68 build and source trees. It extracts the generated macros and compiles 22 selected shader variants with glslc -O for Vulkan 1.2. [Static instruction counts](results/precision/arithmetic.csv) include vector instructions once each, independent of lanes and loop trips.

All six Q8_0 matrix-vector variants for float output use FP32 dot and addition, including half input and subgroup variants. Neither changing the accumulator preference nor forcing it to FP32 should change those arithmetic types. The four standard non-dot2 matrix variants after half dequantization contain either FP16 FMA (f16acc) or FP32 FMA. This is consistent with both Qwen4 projections and both Cascade V2a projections changing only at widths 16 and 64. FP32 accumulation still permits rounded inputs. The archive lacks per-dispatch pipeline names and final Turnip instructions. Treat these as offline shader checks only.

## Pending live pipeline identification

[The offline builder](vk-trace-build.py) compiled and linked a separate module with both Q8_0 markers at 43.6°C. Use the isolated CPU runner with python3 vk-trace-build.py NEW_DIRECTORY against the existing trusted d5e0eb68 build. The diagnostic uses -O1 for the instrumented compilation unit. Keep it out of throughput comparisons. It records the requested precision, shape and pipeline name at the vector dispatch or the matrix helper call. It does not identify the final machine instructions.

After supervised clearance, use one fresh process per model and the original two projection arguments from vk-projection.sh. Use only the diagnostic library as GGML_BACKEND_PATH. Verify the loaded path and leave LAB_TIMED, LAB_TRANSFERS, LAB_REVERSE and LAB_ACC32 unset. Require a successful exit, six numerical rows, both original matrix names and widths 1, 16, 64 for each. Run python3 vk-trace-report.py RESULTS.csv STDERR_LOG on that same process. Reject reordered model inputs or numerical changes before treating any marker as evidence for an older trial.

No GPU session was launched with this module. The offline test paired 24 synthetic markers against saved Qwen4 and V2a result shapes and rejected twelve malformed sets including mismatched shader identifiers and FP32 requests paired with half accumulators.

## December 21 failure ranking

Reconstructed the [CPU top-two logit gaps](results/precision/cpu-gaps.csv) for the original 100 prompts and [64-ID seed](results/precision/seed-gaps.csv). All eight printed CPU gaps on validation IDs 60–63 matched the previously archived values. Prompt lengths matched every archived observation. No other historical CPU margins were available to cross-check. The [ranking](results/precision/failure-rank.csv) includes 277 failed steps from 645 paired records. It orders changes of winner first, then smaller CPU gaps and larger NMSE. Each row lists the requested layers and projection family. The separate seed omission experiment supports layer sensitivity on that input alone. A requested mask cannot establish a particular operation as the cause.

Among the six policies on the main 100 prompts, 32 of 1,200 step comparisons changed the winner. **28 of those 32 passed the same step's NMSE threshold.** The flips clustered on 12 of 200 distinct prompt/step combinations. ID 60 after handoff and ID 63 at prefill changed winner under every policy, even when disabling F16.

| CPU margin | Distinct steps | Steps with any flip | Flips across six policies |
|---|---:|---:|---:|
| Below 0.05 | 7 | 7 | 22 |
| 0.05 to below 0.10 | 8 | 3 | 8 |
| 0.10 to below 0.25 | 21 | 2 | 2 |
| At least 0.25 | 164 | 0 | 0 |

Keep both winner and NMSE checks. The gaps are retrospective CPU measurements. A GPU-only service would need its own calibrated signal. This sample cannot certify a universal threshold.

Reproduce with the existing isolated runner, pinned host libraries and same Q4_0 model. Build using bash vk-cpu-margins.sh build PRIVATE_BUILD_DIR under the guard. Run bash vk-cpu-margins.sh run PRIVATE_BUILD_DIR MODEL INPUT LO HI with validation100.txt in four half-open groups of 25, then .lab/vk-suite/seed.txt with bounds 0 and 1. Two CPU threads on cores 0–1, utilization cap 340, 4 GiB ceiling and 75 seconds per group. Peak 45.9°C. The executable accepts CPU devices only and skips plugin discovery. Concatenate the groups retaining one header as cpu-gaps.csv. Save seed-gaps.csv separately. Run python3 vk-rank.py to join with archived device observations.

## Cascade Q4_K_M conversion evidence

The original weights are absent. The retained quantizer log identified the two projection formats before deletion. The [metadata comparison](results/precision/cascade-formats.csv) matches all 401 tensor names and dimensions against V2a. The reconstructed original has 31,577,940,288 parameters, the same format and expert counts as the [archived inventory](https://github.com/JLuethe/gguf-precision-lab/blob/c45b9bd/examples/cascade-q4km.json) and exactly the 24,507,234,048 tensor bytes in the [old benchmark](results/cascade-3-Q4_K_M.gguf.json). The log records a Q5_0 fallback because 2688 is not divisible by 256.

| Projection | Q4_K_M format and bytes | V2a format and bytes | V2a default → FP32 NMSE at width 64 |
|---|---:|---:|---:|
| Block 0 SSM output | Q4_K 6,193,152 | Q8_0 11,698,176 | 0.00010094 → 0.00001425 |
| Block 3 shared expert up | Q5_0 6,859,776 | Q8_0 10,601,472 | 0.00007225 → 0.00001420 |

Across the whole model 104 tensors moved to Q8_0, comprising 29 Q4_K and 75 Q5_0. The 46 routed expert tensors moved from 35 Q5_0 and 11 Q8_0 to IQ4_NL. The other 251 retained their formats. This only establishes layout, without assuming byte equality.

The [offline disassembly](results/precision/arithmetic.csv) covers six vector variants per weight type for floating inputs and FP32 output. Each Q4_K variant has 128 static FP32 FMA instructions. Each Q5_0 and Q8_0 variant has 12 FP32 dot instructions. None of these variants has FP16 adds, dots or FMAs. These counts depend on the shader implementation and unrolling. They cannot predict throughput or confirm which path the driver ran. Do not transfer the measured V2a errors to the original model. Actual Q4_K_M dispatches and output differences remain unverified.

For local reproduction, use the guarded CPU runner from this checkout. The parser reads the log and GGUF metadata only. The original model file is unnecessary. The standalone shader audit above also runs without a GPU. Peaks were 37.8°C for the metadata comparison and 44.0°C for shader compilation.

```bash
bash "$H/scripts/isolated-run.sh" "$N/formats" 2 1 30 taskset -c 0 uclampset -m 0 -M 380 \
  env PYTHONPATH="$V1/llama.cpp/gguf-py" "$V1/.venv/bin/python" cascade-dispatch.py \
  "$V1/results/pipeline.log" ../gguf-precision-lab/examples/cascade-q4km.json "$V/models/v2a.gguf"
cmp "$N/formats/out" results/precision/cascade-formats.csv
```

## Direct quantized matrix shaders

The FP16 weight path above is a fallback. At d5e0eb68 the non-cooperative branch also registers direct matmul_quant_f32 variants for Q8_0, Q4_K and Q5_0 when the tile filter permits. The saved Qwen4 and V2a startup logs reported FP16, no integer dot support and no matrix cores. The floating-point dot2 capability is separate. With no cooperative matrices, the vector limit is eight columns. The 16- and 64-column inputs exceed it. An explicit FP32 accumulation request excludes the half accumulator in the matrix lookup. The default allows half and can fall back to float.

[Offline disassembly](results/precision/quant-arithmetic.csv) now covers the direct path. The [audit](vk-quant-audit.py) uses the pinned shader definitions, sets specialization ID 12 to each GGML weight type, freezes remaining constants at their defaults, eliminates dead branches and validates each module for Vulkan 1.2. These static counts do not model actual workgroup specialization or Turnip machine code.

- On Q8_0 and Q5_0, ordinary FP32 variants contain four float FMAs and half variants contain two half FMAs. Q4_K has four additional float FMAs in both versions. Seeing a float FMA alone cannot establish accumulator precision.
- The dot2 variants use two mixed dot operations returning float. The half variants explicitly convert both results to half. The float variants do neither conversion. The pipeline base name alone cannot distinguish the two dot implementations.

The [rebuilt trace module](vk-trace-build.py) reads the bounded shader key from the selected pipeline's generated descriptor. The [report](vk-trace-report.py) joins this key to audited accumulator declarations. It rejects unknown keys, vector/matrix mismatches and half accumulators for explicit FP32 requests. Earlier name-only logs are insufficient. Use the new private module for future supervised checks. No new device measurements were made. Peak 45.5°C in shader analysis and 43.2°C in the private module build.

```bash
bash "$H/scripts/isolated-run.sh" "$N/direct-audit" 2 1 50 taskset -c 0 uclampset -m 0 -M 380 python3 vk-quant-audit.py
cmp "$N/direct-audit/out" results/precision/quant-arithmetic.csv
bash "$H/scripts/isolated-run.sh" "$N/trace-fixture" 2 1 30 taskset -c 0 uclampset -m 0 -M 380 python3 vk-trace-test.py
```
