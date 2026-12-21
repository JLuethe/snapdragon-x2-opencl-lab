# Draft for OpenCL maintainers

## Variable active lanes in Q4_0 and Q8_0 matrix-vector kernels

The attached local candidates exercise the core OpenCL C subgroup feature without a vendor-required width. They preserve the existing Intel and Qualcomm branches. Each subgroup obtains its active lane count by reducing the local lane index. Work is partitioned by actual subgroup ID and count, with bounds checks for incomplete row groups.

The [Q4_0 candidate](portable-mv.patch) assigns four output rows per workgroup. The [non-SoA Q8_0 candidate](portable-q8.patch) assigns eight. The latter matched 9,648 outputs against a scalar oracle on Mesa Rusticl with one, two and four subgroups per workgroup, including partial subgroups. Each pair uses a different tensor storage contract. Keep the patches separate.

### Reproduction and gates

1. Check the patches against the target llama.cpp commit with git apply --check. The lab CI tests both against the current upstream source.
2. Run the pinned Q4_0 and Q8_0 probes on Rusticl. Check group counts, tail output sentinels, input offsets and reference errors.
3. Repeat on a second native width and verify Intel and Qualcomm builds. A reported maximum of 64 on this X2 does not demonstrate other hardware widths.
4. Validate device admission, feature queries, actual host dispatch geometry and the non-SoA path separately. A successful isolated kernel does not make every backend kernel portable.
5. Retain CPU fallback for unsupported shapes until the operator suite passes. Do not submit a broad name-based device override.

AI assistance was used to prepare these candidates, measurements and draft. No submission is implied.
