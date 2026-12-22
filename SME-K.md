# SME Q4_K and IQ4_XS with Q8_K inputs

See the [new repacked SME path](SME-REPACK.md) for model-level results with upstream decoding retained. The original unrepacked trials below remain as controls.

The tile consumes real Q8_K superblocks including the FP32 scale and 16 signed partial sums. It reconstructs the six-bit scaling fields from Q4_K or IQ4_XS, uses four ZA tiles for 32 by 32 integer products and accumulates integer scale and minimum contributions over 256 values. For Q4_K the minimum term must be subtracted **before** adding the dot term in each superblock to match the ARM single-row kernel.

The initial reference test omitted ggml_cpu_init and produced invalid comparisons. After initialization, applying the dot term first still changed 463 of 1,024 outputs on the first tile. Reversing those two operations gave zero differing values across [24,576 outputs](results/sme-k.csv) including zero rows, four seeded trials at each inner dimension 256, 1280 and 2304, both formats. This is numerical equality on these inputs, without a signed-zero bit comparison.

The isolated b12973 Qwen2.5 1.5B Q4_K_M run dispatched Q4_K in the model and produced matching eight greedy IDs on a 64-ID fixture against the unrepacked control. The IQ4_XS path has tile coverage only.

| CPU mode | Mean prompt tokens/s |
|---|---:|
| Unrepacked |44.97|
| SME Q4_K |53.15|
| Upstream repacking |76.02|

[Three repetitions per mode](results/sme-k-model.csv), pp128 on cores 0–3, utilization clamp 380. Fixed order, generation disabled. SME improved unrepacked throughput by 18.2% but trailed repacking by 30.1%. Retain the upstream default. The module changes only contiguous aligned 2D matmuls. It leaves single-token decoding on the regular path.

## Reproduction

Use the original b12973 environment, V1 build and H HexEngine lab. The model path in the wrapper points to the local Qwen2.5 fixture. The build creates a new module directory and refuses to overwrite one.

```sh
bash sme-k-module.sh build
bash sme-k-module.sh gate
bash sme-k-module.sh bench
python3 sme-k-report.py
```

## December 21 replication

[Four alternating paired Qwen2.5 trials](results/pp-alternating.csv) on cores 0–3, four threads, clamp 380, one built-in warmup per invocation, b12973. Each pair uses the same llama-bench synthetic input settings. Peak sampled temperature 49.4°C.

| Mode | pp128 median (range) | tg8 median (range) |
|---|---:|---:|
| Repacked | 76.27 (75.94–76.59) | 32.85 (32.83–32.89) |
| Unrepacked with SME prompt path | 52.98 (52.75–53.12) | 24.46 (24.41–24.52) |

Median paired losses were 30.59% and 25.60%. The decode fallback uses ordinary unrepacked operations. Disabling repacking to try SME hurts generation even though the SME tile never runs at width one. Keep repacking enabled. The prior eight-ID smoke gate compares against unrepacked execution only.

[Profiles](results/repack-profile.csv) isolate packing calls in separate instrumented processes. Packing took 284.8 ms summed across Qwen2.5 tensors and 107.2 ms on Llama 3.2 1B Q4_0. Worker 0 durations include waits inside that worker and warmups. They are neither all-worker totals nor full inference latency. For Qwen2.5 the largest prompt group was Q4_K with 8,960 outputs and inner width 1,536. A 32-column panel revisits its 7,741,440 bytes four times per pp128 call. These are logical reads, without cache effects. The tile_use column is geometric utilization for a hypothetical padded tile. Single-token width would use 3.125%. Hardware occupancy remains unmeasured.

[Edge fixtures](results/sme-edge.csv) matched all 6,802 reference values including negative and zero IQ4_NL scales and padded IQ4_XS tails. The strided tests copy into aligned tiles and check output sentinels. These copies are limited to tests.

For reproduction set N to a new private workspace, V1 to the pinned build parent, M to the Llama fixture and H to the HexEngine lab. Build profile-repack.py with argument "$N/prof" via the isolated runner. Run profile-series.sh profile and profile-series.sh compare after building the gated kpanel module. Run profile-report.py with N as its argument under the same guard. Compile sme-edge.c with clang -march=armv9-a+sme -O3 and link ggml-cpu, ggml-base and libm from that build.

## Isolated shape comparison

The [direct graph test](results/sme-shapes.csv) links the pinned CPU library and creates two weight buffers from the same seeded Q4_K bytes. One uses upstream q4_K_8x8 repacking and one keeps original weights. X2_SME_PANEL dispatches aligned prompt widths to SME in the latter while single-column inputs fall through to stock unrepacked decoding. Four alternating pairs after warmup, cores 0–3 at clamp 380. Peak 38.0°C. The output errors were below 1e-9 NMSE, with nonzero counts of differing floats. Repacking had lower median paired latency on every shape.

The [selector](results/shape-selection.csv) requires exact equality and at least 10% more throughput on each training matrix of a given width. No width qualified. Both withheld matrices favored upstream on all four widths. Packed and panel bytes are logical tile input volumes assuming 8 by 4 upstream and 32 by 32 SME reuse, excluding metadata re-reads, unpacked scratch, cache effects and initial repacking. At width one only the upstream estimate applies. Lower theoretical reuse cost has not translated into a speed advantage.

The [ZA check](results/za-fill.csv) runs the actual four-tile SME outer product with ones in valid rows and zeros in padding. Both aligned prompt cases filled every cell. The 33 by 35 case had 1,155 useful cells out of 4,096, spanning nine of sixteen tiles. A padded width-one control filled 3.125%. This measures useful outputs, without a cycle or hardware occupancy counter.

Run sme-shapes.sh with a fresh N directory after building the isolated kpanel library. Run sme-select.py on the saved CSV. Compile sme-occupancy.c with clang -march=armv9-a+sme -O3 -lm and run on one core through the guard.

## Batched IQ4 tiles

The [32 × 32 kernel](sme-iq.c) packs natural GGML blocks and executes eight integer products per SME streaming region. The serial control uses the same packing and reduction with eight separate regions. Both matched the b12973 ARM single-row dots on all 49,152 outputs, including zero rows. Equality here ignores signed zero.

| Inner dimension | IQ4_NL × Q8_0 | IQ4_XS × Q8_K |
|---:|---:|---:|
| 256 | 1.141× | 1.135× |
| 1536 | 1.166× | 1.141× |
| 2048 | 1.145× | 1.150× |
| 4096 | 1.131× | 1.149× |

Each entry is the median of six paired serial/batched time ratios. [Raw results](results/sme-iq.csv) include packing, exclude input quantization and rotate the order across trials. Each measurement averages 12 calls after a warmup round. Core 6, utilization clamp 340, sampled peak 42.4°C. These are tile measurements only. Full inference and upstream repacking comparisons remain open.

The earlier NL panel's single-block test missed rounding differences on longer rows. That panel differed on 17,986 of 24,576 NL outputs here. Even adding adjacent terms in pairs changed 317 of the first 1,024 values when both products were rounded separately. The pinned ARM implementation rounds the second product, fuses the first into it and then adds the pair to the running sum. The new kernel explicitly follows this order. XS uses one fused update per superblock.

Run `bash sme-iq.sh FRESH_DIRECTORY` here with H exported to the HexEngine lab checkout and V1 pointing to the b12973 tree with CPU libraries under build/bin. The harness uses Clang with contraction enabled within expressions, the lab guard and the existing SME vector-length check. Only full tiles with K divisible by 256 are covered.

## Reusing packed weights

The new CPU fixture stores the weight side of 32 × 32 SME tiles and repacks inputs for each call. It compares cached and fresh weights, with the initial packing cost reported separately. The bank is local to the experiment. A changed weight, format or K requires a rebuild. Storage is substantial. For K=4096 the Q8_0 and IQ4_NL fixture reserves 184,320 bytes for one bank, compared with 139,264 or 73,728 bytes of source blocks. Avoid whole-model expansion.

The b12973 two-row Q8_0 ARM reference uses separate multiply and add instructions. A fused first attempt changed 928 values counting both paths in the warmup. The revised code uses separate operations with FP contraction disabled. IQ4_NL retains its explicit fused pair. The existing IQ4_XS kernel now packs the two operands independently and can reuse its immutable weight panels. The shared stripe accumulator was renamed to avoid a collision with the panel fixture.

| Weight | First run, median gain range across K | Second run |
|---|---:|---:|
| Q8_0 | +17.71% to +19.77% | +15.74% to +17.40% |
| IQ4_NL | +17.92% to +20.37% | +5.33% to +13.38% |
| IQ4_XS | −5.12% to +24.67% | +22.73% to +24.58% |

[Bank run 1](results/sme-bank-71/bank3.csv) and [run 2](results/sme-bank-71/bank-repeat.csv) use 8 changing input tiles per K with fixed weights. [IQ run 1](results/sme-bank-71/iq-cache2.csv) and [run 2](results/sme-bank-71/iq-repeat.csv) rebuild weights per trial and reuse them for the timed inner calls. Only XS uses cached_us in the IQ runs. K=4096 XS changed sign between runs. Results include outliers. All measured fresh and cached candidates matched the pinned ARM dot products numerically. The older prior_us panel remains a negative control. No speedup over full upstream inference has been established.

Run `bash sme-bank-check.sh FRESH_DIRECTORY` and `bash sme-iq.sh ANOTHER_FRESH_DIRECTORY` with H and V1 exported. Both run one guarded process at a time on core 6 with clamp 340. Measured tile runs peaked at 43.6°C. The Q8_0 test requires the pinned i8mm-enabled build. Reported gains are median paired fresh time divided by cached time minus one. They exclude model loading, quantization and the initial weight packing cost.

## Natural-layout IQ4 graph adapter

Run `bash sme-iq-graph.sh FRESH_ABSOLUTE_DIRECTORY` from this project with H and V1 exported. The script compiles a private CPU library from b12973. X2_IQ_MODULE selects the build. X2_SME_PANEL enables the candidate at runtime. This experiment covers ordinary two-dimensional MUL_MAT on contiguous natural IQ4_NL or IQ4_XS weights, FP32 inputs and outputs. It uses ggml activation conversion to Q8_0 or Q8_K and checks the SME vector length. It does not accelerate routed MUL_MAT_ID or repacked weights.

[All 280 measured graph pairs](results/sme-iq-graph-raw.csv) matched the stock graph numerically with finite scores. The harness filled the destination with NaN bytes before each call. It alternated order after a warmup and tested one and three workers on cores 0–2 with utilization clamp 340. Trace counts confirmed 160 SME dispatches including warmups and 190 fallback calls on the opt-in side. Widths 1 and 31, M=40 and IQ4_NL K=320 tested fallback. K=256, 1536 and 2048 tested full tiles. There are 32 eligible and 38 fallback shape/thread combinations.

| Median of eligible shape medians | One worker | Three workers |
|---|---:|---:|
| IQ4_NL | 4.71× | 4.19× |
| IQ4_XS | 3.37× | 3.06× |

These [ratios](results/sme-iq-graph.csv) compare against stock natural-layout execution of these small graphs. They exclude weight loading, entire-model scheduling and sampling. The candidate packs weights inside each call. Production qualification still needs model checks, longer sustained tests and broader operator coverage.

## Four-worker scheduling

Run `ROUNDS=15000 bash sme-workers.sh FRESH_ABSOLUTE_DIRECTORY` with H and V1 exported. The fixture repeatedly multiplies 96 IQ4_NL weight tiles by a shared Q8_0 activation tile, K=1536. Each worker runs on one fixed CPU with utilization cap 340. Linux cpu_capacity values were 584 on CPUs 0–3 and 1024 on 6–9. Each placement rotates and reverses the order of equal static, capacity-weighted static and atomic single-tile assignments. All 135,000 measured iterations completed 96 tiles and matched the first static output byte for byte.

| Placement | Equal median | Dynamic median | Median paired throughput change |
|---|---:|---:|---:|
| 0, 1, 6, 7 | 691.88 µs | 638.16 µs | +8.37% |
| 0–3 | 628.39 µs | 631.15 µs | −0.42% |
| 6–9 | 582.61 µs | 590.42 µs | −1.31% |

[Full summary](results/sme-workers.csv) includes the first and last 10% of each series, p95 and actual tile counts. Capacity weighting improved mixed placement by only 1.62%. Dynamic assignment averaged around 21 tiles per smaller worker and 27 per larger worker. Equal division on 6–9 had the best static median to within 0.1% of capacity weighting, which gives identical boundaries there. Prefer a single cluster for this workload. Dynamic scheduling makes sense when mixing clusters. Durations were 33.03, 29.83 and 27.63 seconds respectively. Peak 45.1°C. This is sustained operator testing at capped utilization. Whole-model thermal behavior remains unmeasured.

## IQ4_XS graph reuse review

The opt-in b12973 adapter packs a 32-row weight tile once per worker and reuses it across activation tiles within a single multiplication. A local eight-block bank bounds storage. No pointer survives a graph invocation. Enable X2_IQ_REUSE=1 with the existing SME panel path only for research. The specialization requires IQ4_XS, full tiles, at least 64 activation rows, K ≤ 2048 and equal complete weight-tile counts per worker. Other panel shapes retain their previous implementation.

Run `bash sme-iq-reuse.sh FRESH_ABSOLUTE_DIRECTORY` with the same H and V1 as sme-iq-graph.sh. The second run passed 280 existing comparisons, [120 against stock](results/iq-reuse-oracle.csv), [120 against uncached SME](results/iq-reuse-paired.csv) and [192 edge comparisons](results/iq-reuse-edges.csv). All checked elements were finite and equal. The inputs change on every paired iteration, the weights change on pair 4 and each call starts with poisoned output. Edge traces check dispatch counts for both IQ types, K=2304, 32 activation rows and uneven worker splits.

| Paired throughput change by shape | One worker | Three workers |
|---|---:|---:|
| [First run](results/iq-reuse-first.csv) | +9.96 to +13.95% | +1.00 to +10.74% |
| [Second run](results/iq-reuse-summary.csv) | +5.68 to +9.81% | +1.17 to +19.97% |

Each value is a median of ten alternating uncached/cached time ratios converted to percentages. The [first raw measurements](results/iq-reuse-first-raw.csv) use the corrected uncached column label. Individual pairs in the second run ranged from −43.91% to +122.85%. Tiny graph timings are noisy. These numbers compare two SME implementations and cannot establish a gain over optimized model inference.

### Upstream review scope

Propose the loop reordering separately from dispatch after measuring against the current upstream CPU repacker. Replace the research environment switches with feature and shape checks. Verify thread stack limits or move the bank into aligned worker scratch. Retain the generic path on unsupported SME vector lengths, tail tiles and insufficient workspace. Add tests for a reused graph after tensor mutation, unsupported dimensions and uneven worker counts. Require a matched full-model comparison and a second architecture before proposing default dispatch. No PR submitted.

## Extended IQ4 and K-format packing experiments

The [expanded IQ graph suite](results/iq-bank-summary.csv) supersedes the IQ4_XS-only command above. The earlier files preserve the original eight-block experiment. Run `bash sme-iq-reuse.sh FRESH_ABSOLUTE_DIRECTORY` with H and V1 exported. X2_IQ_REUSE now covers IQ4_NL and IQ4_XS through K=4096. Its 16-block thread-local bank costs 167,936 bytes per participating worker and is rewritten before use. There is no cache lookup by address. Evaluate thread-local storage overhead before enabling this in a general runtime.

All 1,160 comparisons passed, including 280 original cases, [320 stock comparisons](results/iq-bank-oracle.csv), [320 uncached pairs](results/iq-bank-paired.csv) and [240 edge cases](results/iq-bank-edges.csv). Medians against uncached SME ranged from +1.89% to +22.82% for IQ4_NL and +2.66% to +13.20% for IQ4_XS. Each median covers ten pairs on a 192-row graph. Verify with sustained model tests before choosing a dispatch policy.

### K-format tile reuse

Run `bash sme-k-bank.sh FRESH_ABSOLUTE_DIRECTORY`, then run `python3 sme-k-bank-report.py DIRECTORY/test/out` inside the guard. The microbenchmark compares packing the same 32 weight rows twice with packing once across two 32-row activation tiles. Both variants include activation preparation. Q6_K uses 16 signed groups and Q4_K and Q5_K use eight groups with minimum correction. Each format runs six alternating pairs at K=256, 1024 and 4096 on core 0. One zero row is present on each side.

The [unfused build](results/k-bank-unfused.csv) disagreed with stock ARM vector dots. To reproduce that failure with contraction disabled, use separate subtraction and addition for Q4_K and Q6_K, and add the difference of separately rounded products for Q5_K. Explicit fused operations in the [corrected build](results/k-bank.csv) gave zero differences across 221,184 values including both schedules. [Median throughput improvements](results/k-bank-summary.csv) over repeated packing were 9.68–10.61% for Q4_K, 37.23–37.76% for Q5_K and 27.53–27.69% for Q6_K. Both versions use this prototype's unpacker. These measurements do not compare speed to stock ARM or establish a model-level gain. Keep this separate from inference until graph tests cover tails, threading, changing buffers and resource overhead.

### Q5_0 × Q8_0 reduction order

Run `bash sme-q50.sh FRESH_ABSOLUTE_DIRECTORY` in the same environment. A 32 × 32 prototype preserves four partial sums per block and two alternating accumulators. Reducing the lanes within each accumulator before combining them [failed against the pinned build](results/q50-neon-order.csv). Its SVE128 path combines corresponding lanes first. With this order and explicit FMA, [all 36,864 comparisons](results/q50-sve-order.csv) matched. The test checks SVE vector length and SME support. Each trial includes zero rows.

On core 0 the median ratio of 1,024 separate stock dot calls to one SME tile fell from 2.27× at K=64 to 1.35× at K=2048. This baseline includes repeated scalar API calls. Compare with upstream matrix repacking and kernel dispatch before using these timings to select an inference path. The probe handles even block counts only.

## Four-core SME versus CPU_REPACK

The strongest result is on synthetic wide K-format projections. Stock uses ggml CPU_REPACK with the original ARM 8×8 implementation. The SME graph starts with natural-layout weights and unpacks four rows together using NEON before interleaving the integer lanes for SME. Both graphs quantize the same changing FP32 activations. Weight quantization, model loading, the stock weight repack and graph construction are outside the timed region. SME tile packing is inside. This is a graph microbenchmark.

Each format runs with K=4096, M=1024 or 4096 and N=64 or 96. The CPU mask allows cores 6–9, four workers, utilization clamp 340. Six pairs per shape alternate order after warmup. Midway through the pairs the harness reverses and requantizes the source weights. It poisons outputs before every call. The first run traces dispatch and the second changes the seed and disables dispatch tracing. The table gives the range of median throughput changes across the four shapes for each format.

| Format | [First seed](results/bank-unpack.csv) | [Second seed](results/bank-second.csv) |
|---|---:|---:|
| Q4_K | +15.34 to +34.48% | +13.98 to +36.00% |
| Q5_K | +57.60 to +81.87% | +56.63 to +69.87% |
| Q6_K | +2.53 to +16.64% | +4.59 to +17.15% |

[First measurements](results/bank-unpack-raw.csv) and [second measurements](results/bank-second-raw.csv) have zero differences across 29,491,200 finite output values. SME was faster in 135 of 144 pairs. The earlier [scalar weight unpack](results/bank-wide.csv) won every pair on just one of twelve shapes. These results are limited to this machine, revision, synthetic weights, shape grid and short trials. Token generation, realistic weight distributions, sustained speed and model logits need separate validation.

### Why the reference matters

The [first attempt](results/bank-incorrect-order.csv) matched single-row dots but missed 1,654 values in the first Q4_K graph dispatch. The pinned SVE128 two-row path adds the scaled dot before the minimum correction. With that order, [training](results/bank-training.csv) compared against ordinary natural-layout graphs. Select only medians above 1.05× with six wins. All 27 retained shapes had medians above one on [a different seed](results/bank-validation.csv). This shape table applies only to that baseline.

[Comparing those selections with CPU_REPACK](results/bank-packed-mismatch.csv) exposed differences on 25 shapes. For the repacked reference, use separate products, subtract the minimum first and disable contraction. [Corrected output](results/bank-exact.csv) passed after fixing a report that expected fallback rows excluded by the packed test. [Vectorizing activation layout and accumulation](results/bank-vector.csv) improved medians over stock on 39 of 54 small shapes. The last step vectorized weight unpacking for larger projections. The two arithmetic contracts are separate build variants. Keep them out of ordinary inference dispatch until a model-level test checks the intended reference.

### Reproduce

Use the same exported H and V1 as the IQ graph lab and a separate fresh absolute directory for each command. Run one at a time. All model inputs are synthetic. The isolated library is for this test harness only. It assumes pinned ARM feature and layout choices.

- `bash sme-bank-graph.sh DIRECTORY` screens the unmodified natural-layout baseline. Add `select` to test the frozen CSV selection with a new seed.
- `bash sme-bank-packed.sh DIRECTORY` reproduces the diagnostic mismatch. Run sme-bank-packed-report.py on that directory under the guard. A successful script exit here means capture succeeded. Check the changed column.
- `bash sme-bank-exact.sh DIRECTORY` tests the corrected repacked reference. Add `vector` for the vectorized small shape test.
- `bash sme-bank-wide.sh DIRECTORY` runs the four-core screen. Add `unpack` for both vectorized weight unpack seeds. Only this final experiment is summarized in the table above.

### IQ2_XS and IQ3_XXS grid decoding

Run `bash sme-low-grid.sh FRESH_ABSOLUTE_DIRECTORY` with H and V1. The probe uses the pinned ggml tables locally. It recovers signed grid values, transposes to four-row SME panels and preserves the ARM dot reduction order. IQ2_XS has 16 scale groups and uses integer accumulation. IQ3_XXS has eight groups with even and odd floating sums.

[Thirty-six 32 × 32 tiles](results/sme-low-grid.csv) at K=256, 1024 and 4096 matched all 36,864 finite reference values. Weight codes are synthetic random bit patterns with bounded half scales, including a zero row. Median speed ratios over 1,024 individual stock dot calls were 3.57–4.15× and 5.92–6.66× respectively. Repeated scalar API calls incur overhead. No graph or model speedup follows from this comparison. Confirm on real tensors and the stock graph before integration.

## Direct activation packing

Run `bash sme-direct-input.sh FRESH_ABSOLUTE_DIRECTORY repeat`. The new isolated graph variant quantizes finite FP32 input directly into SME panels in the existing Q8_K scratch space. Each panel takes 9,344 bytes, the same size as 32 Q8_K blocks. Workers own different panels and share results after the existing barrier. The matrix loop reads the shared panel instead of transposing each activation again per weight tile. This fuses quantization with layout conversion. The barrier and separate matrix phase remain.

The [first attempt](results/direct-inexact.csv) multiplied and then rounded, introducing differences. The pinned ARM binary fuses scaling with its rounding offset. The revised path uses explicit FMA, preserves the sign of the first maximum-magnitude input and initializes zero groups. The unit gate verified all scales, quantized bytes and sums across 8,064 blocks including ties, zeros and four worker partitions. This path assumes ordinary finite model activations with a representable scale. It is a research module and rejects nonfinite inputs. Test extreme-range handling and other compiler builds before generalizing.

| CPU_REPACK comparison | [First seed](results/direct-first.csv) | [Second seed](results/direct-second.csv) |
|---|---:|---:|
| Q4_K | 1.318–1.606× | 1.274–1.599× |
| Q5_K | 1.689–2.094× | 1.785–2.104× |
| Q6_K | 1.065–1.248× | 1.088–1.250× |

Same four-core wide projection grid, timing boundaries and input seeds as above. [First raw data](results/direct-first-raw.csv) and [second raw data](results/direct-second-raw.csv) give 136 wins in 144 pairs, with all 29,491,200 output values equal to the stock repacked graph. Ratios are ranges of per-shape medians. Do not add them to the earlier speedups. Both compare to CPU_REPACK. The actual model loader still chooses its own weight layout. Model-level results and sustained throughput remain open.

## Fused input experiment

Run `bash sme-fused.sh FRESH_ABSOLUTE_DIRECTORY` with the pinned build and lab guard environment. This isolated module quantizes one 32-token by 256-element block per worker immediately before multiplication. It skips the global packed activation write, although ggml still reserves workspace. Two local weight blocks replace sixteen. Quantization repeats across workers. For up to sixteen active rows the kernel uses two ZA tiles. Larger batches use four. Q4_K and Q5_K can process two adjacent output tiles in a streaming region. Q6_K uses the same dot scratch for one tile with twice as many scale groups.

[Raw graph timings](results/sme-fused-raw.csv) and [paired ratios](results/sme-fused.csv) cover M=160, K=1024, four threads, and nine batch sizes including partial tiles in multiples of four. All 162 paired outputs matched CPU_REPACK. The quantizer passed 8,064 block checks. Median stock time divided by candidate time ranged from 0.768 to 1.288. These short traced runs include uneven worker assignments and do not justify default dispatch. The older direct-input graph also passed its 72 comparisons. Separate matrices in one streaming region and model validation remain open.

For the isolated routed Q4_K operator set X2_ROUTED_Q4 at compile time in the fused tile build. This changes the arithmetic contract for that experiment only. The b12973 ARM CPU_REPACK expert path uses eight ordered group FMAs and a separate rounded minimum subtraction. The ordinary dense path sums scaled integers before converting to float. Reusing that order for routing changed outputs by up to 0.00001526. Keep the two builds separate. The [Inkling test](https://github.com/JLuethe/a16-inkling-2-mini-base/blob/main/benchmarks/slot-sme.sh) checks the routed variant.

## Repeated four-core comparison

[Raw readings](results/sme-sustained-raw.csv) and [quartiles](results/sme-sustained.csv) compare the wide direct-input graph against ARM CPU_REPACK on cores 6–9 with K=M=4096 and 96 tokens. Use `bash sme-sustained.sh NEW_ABSOLUTE_DIRECTORY VALIDATED_DIRECT_INPUT_DIRECTORY` after sme-direct-input.sh. Run sme-sustained.py on that new directory under the guard. Both paths see changing inputs, reversed weights at pair 3, poisoned outputs and alternating execution order. Dispatch tracing is enabled.

| Type | Pairs won of 384 | Median paired ratio | Total stock time / total SME time |
|---|---:|---:|---:|
| Q4_K | 381 | 1.143 | 1.174 |
| Q5_K | 384 | 1.532 | 1.533 |
| Q6_K | 382 | 1.122 | 1.113 |

All 452,984,832 timed output values matched. The guarded process ran 38.43 seconds including setup and sampled a peak of 47.8 °C. Q4_K paired median fell from 1.380 in the first quartile to about 1.14 in the second as both paths slowed. Frequency and temperature causality remain unknown. This is a repeated single-shape test. Thermal equilibrium and whole-model inference remain unverified.

### Sharing one activation between two matrices

A separate [single-worker test](sme-two-projections.c) computes two independent 32-column Q4_K projections. It quantizes a common input once per K block and executes both sets of dot products inside a single SME streaming region. Compare with two calls to the same fused single-projection kernel. This comparison tests sharing and preserves that kernel's arithmetic. It has no stock runtime baseline.

[180 alternating pairs](results/sme-two-projections.csv) span K of 256, 1024 and 4096 and batches of 4, 8, 16, 32 and 64. All 285,696 timed values matched, with 178 wins and 13.62 ms separate versus 9.15 ms joint summed across all cases. These short timings combine two changes and cannot isolate the cost of entering streaming mode alone. Run `bash sme-two-projections.sh FRESH_ABSOLUTE_DIRECTORY`.

## IQ4_NL with native CPU_REPACK storage

The isolated b12973 module reads the existing four-row interleaving of IQ4_NL and Q8_0 directly. It replaces only eligible prompt products after upstream activation packing. The single-token path stays on the original CPU_REPACK GEMV. The synthetic runtime keeps one weight layout. The separate graph harness also allocates a natural-layout reference tensor for experiments. No installed library or launcher changed.

The native path is opt-in. It checks the format, interleave, contiguous 2D shapes, CPU capabilities, streaming length, FP32 input/output and three workers. Its scope is M=768, K=1536, 2048 or 4096 and N=64 or 96. Other shapes use stock execution. The isolated target assumes consistent SME capabilities and vector lengths across the participating threads. Threads use a 16-block local bank and the module is compiled for the X2. Production dispatch on other CPUs requires additional validation.

### Evidence

| Test | Observed result |
|---|---|
| [Ordinary IQ4_NL and IQ4_XS](results/sme-iq-sustained.csv) | 1,920 exact pairs versus the ordinary layout. [Raw](results/sme-iq-sustained-raw.csv) |
| [Natural IQ4_NL with repack arithmetic](results/sme-iq-repacked.csv) | 960 exact pairs versus CPU_REPACK. [Raw](results/sme-iq-repacked-raw.csv) |
| [Native repacked input](results/sme-iq-native.csv) | 958/960 wins and zero output differences. Median paired ratios 1.677 to 1.750. [Raw](results/sme-iq-native-raw.csv) |
| [Dispatch checks](results/sme-iq-fallback.csv) | 120 exact pairs. Two of twenty shape and worker combinations dispatched. All remaining cases used stock. |
| [Two-layer prefill](results/sme-iq-native-tiny.csv) | Median stock time divided by candidate time 1.0114–1.0175 across two lengths and both orders, excluding the first two iterations per group. |
| [Independent generation A](results/sme-iq-native-decode-a.csv) and [B](results/sme-iq-native-decode-b.csv) | Byte-identical logits at every position in two 128-step continuations per run. No consistent generation speedup. |

The ordinary ARM dot path accumulates pairs of terms. Applying it unchanged against the repacked reference changed 39,074 values on the first 768 × 1536 × 64 comparison. The optimized pinned ARM binary rounds each product before adding it in order. Building with contraction disabled and following that order fixed the mismatch. The first [natural-layout model](results/sme-iq-tiny.csv) still differed on the first decode step. A dedicated [NEON tail](results/sme-iq-decode.csv) restored agreement but cost time. The native layout avoids that replacement entirely.

The tiny model is a deterministic untrained two-layer Llama fixture. Only the two down projections use IQ4_NL and all other weights are FP32. Each run uses 64 and 96 token prompts. Generation feeds each graph's own greedy choice back at every step. There are 106,496 FP32 logits per generation run including the prompts. Timing includes trace hooks. The results test integration and arithmetic. They do not estimate answer quality or real model speed.

### Reproduction

Set H and V1 as above. Run each script through its included guarded launcher and inspect each exit before moving on. Use fresh private absolute directories for the output arguments.

1. Run sme-iq-sustained.sh BASE. Run sme-iq-repack.sh NATURAL BASE for the intermediate arithmetic experiment. The optional sme-iq-tiny.sh and sme-iq-decode.sh take a fresh directory followed by NATURAL.
2. Run sme-iq-native.sh NATIVE BASE, sme-iq-fallback.sh EDGES NATIVE and sme-iq-native-tiny.sh MODEL NATIVE.
3. Under the same guard use sme-iq-sustained.py NATIVE, sme-iq-tiny-report.py MODEL/prompt and sme-iq-decode-report.py MODEL/decode with a final argument of a or b. Compare dispatch counts as well as output bytes.
