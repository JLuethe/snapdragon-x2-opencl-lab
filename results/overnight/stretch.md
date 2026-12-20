# Overnight stretch checks

Offline analysis only. No device kernels launched and no GitHub writes.

1. Four query heads share each KV head. Ideal reuse reduces logical K/V reads by up to 75% before cache effects.
2. Dispatch counts for one 2K batch with 8K keys across 16 layers
   - 8 rows per slice, 4096 launches
   - 16 rows per slice, 2048 launches
   - 32 rows per slice, 1024 launches
3. Current long run used 2,576 attention launches and 64 pre-attention drains. Removing just the drains could save 2.4% of finishes. Stability is untested.
4. GPU logical read median 138.95 GB/s. Streaming baseline only.
   GPU logical copy median 175.17 GB/s. Streaming baseline only.
5. Q4 unpacking alternatives. Median kernel times in ms
   - Variant 1 measured 8.066
   - Variant 2 measured 8.095
   - Variant 3 measured 8.093
   - Variant 4 measured 8.116
6. Validated 8K test fixtures, stored hashes only
   - api 90349eede2d9a3af284c6d21635da8314c763b45a8f318192280d2ddc91fcdc2
   - bench bf612c6c576870bf80b478ef4e8766556bbd5a728ecfbabf98ddfdf87372a838
   - graph dc5de3ab0c8e196ed2080f8324754a2c819f875b5c5cb771c67ed1dba1f64ae7
7. Qwen3-VL first different byte (one-based) 9 — logit margins need a new trace.
8. Existing Qwen4 CPU and GPU samples in tok/s. Repeat in CPU/GPU/GPU/CPU order when supervised.
   - qwen-cpu pp128 tg0 111.941, 99.6329
   - qwen-cpu pp0 tg16 33.1277, 32.9079
   - qwen-fast pp128 tg0 113.521, 107.623
   - qwen-fast pp0 tg16 18.5618, 22.2746
9. Existing Hexagon checks at threshold 0.001 with top-token agreement
   - 16384 tokens [('pp', True), ('next', False)]
   - 32768 tokens [('pp', True), ('next', True)]
10. Independent patch checks against cached llama.cpp 3b72f5d9390999bf31b2484505f71a2c08d704c5.
   - patches/argsort.patch applies cleanly
   - patches/moe.patch applies cleanly
   - patches/uniform.patch applies cleanly
   - rusticl.patch applies cleanly
