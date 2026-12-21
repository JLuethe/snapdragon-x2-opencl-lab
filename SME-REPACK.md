# Faster Qwen2.5 prompt processing with SME and upstream repacking

On this X2-90 laptop, a private CPU backend increased median paired prompt throughput by **13.3% on cores 6–9** over b12973 with repacking enabled. Decode continued to use upstream code. No system or default libraries changed.

## Model results

Qwen2.5 1.5B Q4_K_M, 128 prompt tokens and eight generated tokens measured separately with llama-bench. Four alternating pairs per group, one measured sample per process after standard warmup. Both configurations use four threads, FP16 KV, batch and microbatch 128, no GPU layers and CPU repacking. [Individual observations](results/sme-repack-model.csv) include the slower first candidate run. Changes are medians of the four paired ratios.

| Cores and utilization cap | Phase | Stock median tok/s | SME median tok/s | Paired change | Paired range |
|---|---|---:|---:|---:|---:|
| 0–3 at 380 | pp128 | 76.13 | 102.39 | +34.49% | −8.60% to +35.68% |
| 0–3 at 380 | tg8 | 32.87 | 32.81 | −0.22% | −11.81% to +0.05% |
| 6–9 at 340 | pp128 | 87.94 | 99.66 | +13.33% | +10.59% to +14.46% |
| 6–9 at 340 | tg8 | 41.90 | 41.89 | −0.11% | −0.47% to +0.54% |

The first 0–3 candidate process slowed down in both phases. The cause is unknown. Peak 52.3°C. These trials compare each implementation at the same cap. They do not describe uncapped performance, other models or sustained generation.

## Why it worked

The [earlier panel](SME-K.md) required disabling repacking and changed many floats versus the repacked path. Compiling that panel with floating-point contraction disabled [removed all observed prompt differences](results/sme-separate.csv) but left a speed deficit. A fully streaming reduction was also slow. The [new kernel](sme-k-stripe.c) reads already packed Q4_K_8x8 weights and Q8_K_4x8 activations. It groups eight integer products in a single streaming region, uses NEON for scale and minimum reductions, and reuses a weight block for up to 128 columns. The subtraction and addition remain separate. No duplicate weight bank is required.

The [builder](sme-stripe-build.py) inserts a hook after the existing repack quantization barrier. It is specific to revision 59b716523f1ba73be12a9f0f51eb4c072b7fa523 and a uniform 512-bit SME streaming vector length on all workers, with SME I8I32 and enough thread stack for roughly 400 KiB of local scratch. The laboratory switch is presence-based. Set X2_SME_REPACK=1 to enable and unset it to disable. Keep environment and vector lengths fixed while workers run. Use the original kernel for unsupported shapes, other formats and generation. This prototype is unsuitable for unvalidated CPU layouts or small stacks.

## Correctness evidence

- [20 graph shapes](results/sme-repack-graphs.csv) gave zero numerically changed outputs across four pairs each. The 15 eligible prompt shapes had 1.35–1.81× median throughput. The earlier shape selection criterion of exact equality and a 10% gain passed on all three training matrices and both additional matrices. All shapes were already known during optimization. Tracing was enabled only for this graph check and correctness runs.
- [40 extra cases](results/sme-repack-edges.csv) included three workers, widths 1, 2, 31, 32, 33, 64, 96 and 160, zero and constant rows, and inner sizes 256 through 9472. All output comparisons matched, with 60 instrumented dispatches over warmup and measured calls. This includes fallback cases.
- Two model checks compared the unmodified library to the isolated version. Each processed 64 control IDs, 128 prose IDs and 128 code IDs with eight greedy decisions each. All 24 full vectors per check matched byte for byte, including all 151,936 scores per vector. The 0–3 check used Q8 KV and the 6–9 check used FP16 KV. Each recorded 498 eligible dispatches. Wider prompt sets remain necessary.

## Reproduce

Use the guarded X2 workspace with H pointing to the HexEngine lab, V1 to the pinned CPU build parent and D to a fresh absolute path. The scripts use the existing local model, compilation database, build objects and the lab's isolated runner. Only the new private directory receives build artifacts.

```bash
set -e
bash sme-stripe-check.sh "$D"
bash sme-stripe-edge.sh "$D"
bash sme-stripe-model.sh "$D" gate
bash sme-stripe-model.sh "$D" bench
bash sme-stripe-model.sh "$D" gate performance
bash sme-stripe-model.sh "$D" bench performance
bash "$H/scripts/isolated-run.sh" "$D/summary" 2 1 30 taskset -c 0 python3 sme-stripe-report.py "$D"
```

The graph, edge and model checks use distinct private output directories. Read the report CSV in the summary directory's out file and paired statistics in its log. Preserve any failed case and stop before increasing workload size.

## Second architecture · Llama 3.2 1B

The same private CPU library used for Qwen2.5 dispatched the repacked Q4_K kernel on Llama 3.2 1B. The retained original is Q4_0. We requantized it locally to a **test-only Q4_K_M fixture** so the new path would run. Requantization can degrade model quality. All comparisons below use identical fixture bytes on both sides. No quality or speed comparison to the Q4_0 source is implied.

Four threads on cores 6–9 at cap 340, FP16 KV, 128-token batches, CPU repacking, b12973, standard warmup and [four alternating pairs](results/sme-repack-llama.csv) gave these results.

| Phase | Stock median tok/s | SME median tok/s | Median paired change | Paired range |
|---|---:|---:|---:|---:|
| pp128 | 148.48 | 174.63 | +17.34% | +17.22% to +18.21% |
| tg8 | 51.83 | 51.68 | −0.21% | −0.60% to −0.005% |

The candidate dispatched 282 times across 64 control IDs, 128 prose IDs and 128 code IDs. The 24 full logit vectors of 128,256 entries each matched the unmodified runtime byte for byte. All four decode pairs were slightly slower while using the upstream fallback. Peak 51.3°C including conversion. Longer runs and a native Q4_K_M Llama model would improve confidence before deployment.

Use the existing verified private workspace D from the Qwen run and a fresh absolute path F. M points to the retained 1B Q4_0 source. Keep the generated model and logits private.

```bash
set -e
mkdir -m 700 "$F"
b="$V1/build/bin"
bash "$H/scripts/isolated-run.sh" "$F/convert" 5 2 150 taskset -c 0-1 uclampset -m 0 -M 380 \
  env -i PATH=/usr/bin LC_ALL=C LD_LIBRARY_PATH="$b" "$b/llama-quantize" \
  --allow-requantize "$M" "$F/fixture.gguf" Q4_K_M 2
bash sme-stripe-model.sh "$D" gate performance "$F"
bash sme-stripe-model.sh "$D" bench performance "$F"
bash "$H/scripts/isolated-run.sh" "$F/summary" 3 1 65 taskset -c 0 uclampset -m 0 -M 380 \
  python3 sme-stripe-report.py "$D" "$F"
```

The fixture SHA-256 was f3a137461ec888beb63fbd493534e596c8bf3c6d57dfff3603945ba77c38fc26. The module SHA-256 was a647d8ef4b1964c17381c77e0dfcd6013ac2378544865a68eb5b22eaed0a4785. The updated reporter also reproduced the published Qwen2.5 CSV byte for byte.

## Separate single-token kernel

The opt-in [NEON dot-product kernel](oryon-gemv.c) uses the same Q4_K_8x8 weights as SME prefill. It consumes one ordinary Q8_K vector. It accumulates low and high nibble groups with fused additions in upstream order, then applies the minimum correction with separate multiplication and subtraction. The private builder includes it only with --decode. Only a process with X2_NEON_DECODE set selects the new kernel. Keep both options off for normal use.

Four workers on cores 6–9 at utilization cap 340 ran one warmup and 16 alternating pairs per shape, with separate tracing and timing processes. All 80 timed pairs matched the upstream graph numerically. The diagnostic recorded 272 calls per shape including warmup, with 16 chunks per graph. The [timed data](results/oryon-gemv.csv) exclude trace output but include graph and flag checks. Percentages are paired throughput changes.

| Outputs × inner width | Stock µs | Candidate µs | Median change | Range |
|---|---:|---:|---:|---:|
| 256 × 1536 | 9.87 | 10.99 | −10.33% | −17.38 to −5.24% |
| 512 × 2048 | 17.06 | 17.89 | −4.38% | −6.34 to −2.29% |
| 1536 × 1536 | 30.68 | 31.54 | −2.61% | −14.64 to +0.99% |
| 8960 × 1536 | 155.76 | 155.00 | −0.05% | −20.33 to +4.80% |
| 1536 × 8960 | 167.45 | 166.93 | +1.59% | −12.08 to +24.63% |

Keep upstream decode. The small shapes regressed and large shapes did not establish consistent gains. Build and graph checks peaked at 47.1°C. During the [separate model check](oryon-decode-gate.sh), stock Qwen2.5 completed but the guard stopped the combined candidate at 12.4% application-slice memory pressure and 41.1°C after 53 prefill dispatches. No logit vector or decode dispatch was recorded for that candidate. No test-group OOM kills, retry or Llama launch. This does not affect the earlier two-model results with upstream decode.

For the graph experiment only, set G to a fresh private absolute directory. Use the lab's H and V1 environment. Keep raw logs local.

```bash
set -e
bash oryon-gemv.sh "$G"
bash "$H/scripts/isolated-run.sh" "$G/summary" 2 1 30 taskset -c 0 uclampset -m 0 -M 380 \
  python3 oryon-gemv-report.py "$G"
```

## Two tiles per streaming region

An opt-in Q4_K path reuses one unpacked weight block for two successive prompt tiles in a single streaming region. The previous stripe entered streaming mode separately for each 32-row tile. A spare set of eight 32 × 32 integer tiles costs 32 KiB of extra temporary storage. An odd last tile uses the previous path. The 36-block input limit leaves only a single tile at K=8960, so that shape is a negative control.

The [paired graph screen](results/sme-pair.csv) compares **against the previous SME stripe** on cores 0–3, clamp 380. After warmup, eight alternating pairs per shape gave median gains from 1.19% to 9.22% for K=1536 or 2048. The K=8960 control ranged from −0.57% to +0.001%. [All 120 pairs](results/sme-pair-raw.csv) agreed exactly. The original and paired paths separately passed 80 comparisons each against stock. The paired module also passed 160 edge and fallback comparisons. Build and graph peak 49.4°C. A file and output directory initially shared the name pair. The measurements used pair-run after correcting the path.

The [model test](results/sme-pair-model.csv) compares **against stock b12973 CPU repacking** on Qwen2.5 1.5B Q4_K_M, four threads, cores 6–9, clamp 340. The gate confirmed 498 dispatches, identical tokens and all 24 logit vectors byte-identical. Four alternating pp128 pairs gave 87.97 to 101.43 tokens/s by separate medians. Median paired change +15.31%, range +9.84% to +15.44%. Generation uses upstream decode and measured −0.26% on tg8. This test does not isolate the incremental model gain over the original stripe. Do not enable by default.

Use fresh private directories with the existing H and V1 environment. The pair script runs the graph checks before model validation.

```bash
set -e
bash sme-pair.sh "$D"
bash "$H/scripts/isolated-run.sh" "$D/report" 2 1 30 taskset -c 0 python3 sme-pair-report.py "$D"
X2_SME_PAIR=1 bash sme-stripe-model.sh "$D" gate performance
X2_SME_PAIR=1 bash sme-stripe-model.sh "$D" bench performance
bash "$H/scripts/isolated-run.sh" "$D/model-report" 2 1 35 taskset -c 0 python3 sme-stripe-report.py "$D" --paired
```

The [additional Qwen3 8B gate](sme-qwen3.sh) takes the verified paired Qwen2.5 workspace and uses the same numeric token histories. The stock run stopped on 11.05% application-slice memory pressure after 6.21 seconds, sampled peak 44.4°C. The candidate never ran. No OOM kill and no retry. Resolve system pressure before scheduling a supervised attempt. No Qwen3 result is claimed.

### Shape selection

With both X2_SME_REPACK and X2_SME_PAIR set, the isolated Q4_K module now chooses paired streaming only for eligible full tiles with at least 64 prompt rows and K ≤ 4608. Both 32-row inputs then fit the 36-superblock scratch limit. Other eligible widths use the original single-tile stripe. Narrow and unsupported cases retain the upstream ARM implementation. No custom decode path is selected.

[Held-out graph checks](results/sme-policy.csv) used four new M/K combinations, six prompt widths and four measured pairs each. Every [output comparison](results/sme-policy-raw.csv) matched. Including warmups, the trace verified 45 paired dispatches and 35 single-stripe dispatches. Widths 1 and 16 stayed on stock. Every eligible shape's median throughput improved over stock, from +45.37% to +88.17%. One individual pair regressed. These are operator results on cores 0–3, clamp 380. Model-level gains are smaller.

Run `bash sme-policy.sh FRESH_ABSOLUTE_DIRECTORY` with H and V1 exported. The initial harness reused a binary name as a result directory. The corrected run writes to held-check.

### Single-token SME feasibility

[Padding screen](results/sme-decode-screen.csv) on cores 0–3 at clamp 340. For each of five matrices, compare stock repacking at the requested width with an SME 32-column prefill using identical leading inputs. Extra columns contain independent data. Time the graph operation, then compare only the requested outputs. One warmup and eight alternating measured pairs per width. Ratios below are padded time divided by stock time across five shape medians.

| Useful width | Pairs with changed outputs | Time ratio |
|---|---:|---:|
| 1 | 40/40 | 7.73–10.09× |
| 2 | 40/40 | 3.88–6.25× |
| 4 | 0/40 | 2.74–4.03× |
| 8 | 0/40 | 2.02–2.10× |
| 16 | 0/40 | 1.07–1.44× |
| 32 | 0/40 | 0.55–0.71× |

The first width-one comparison failed the equality assertion. A separate diagnostic recorded differences at narrow widths and continued only for finite, low-error comparisons (NMSE below 1e−9), retaining strict equality at native width 32. Maximum measured NMSE 1.40e−13. The width-one and width-two candidates fail the exactness requirement regardless of error size. Keep native CPU decode. This result rules out simple padding with the current prompt kernel, leaving specialized generation kernels and batched verification open.

Run `bash sme-decode-screen.sh POLICY_WORKSPACE` after sme-policy.sh. The report script summarizes the published CSV. Peak 44.4°C on the initial check, 40.9°C on the screen.

### Supervised Qwen3 load checkpoint

The optional second argument to sme-qwen3.sh selects a fresh result directory. A supervised diagnostic used a 14 GiB service limit after a successful paced read. The stock runner stopped at 12.49% ancestor memory pressure near layer 35, with only 4.39 GiB peak service memory. The candidate never started. The script retains its earlier 10 GiB default. Keep further loads paused pending diagnosis. See the [pressure evidence](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/X2-71.md).
