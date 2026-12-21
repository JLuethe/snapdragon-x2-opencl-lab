# OpenCL submission queue

Prepared against [llama.cpp 1e74fb875eed](https://github.com/ggml-org/llama.cpp/commit/1e74fb875eed5e6f99507beaf1b2b3912c804268) on December 19, 2026. Each local branch has a single staged file. Each directory contains a portable patch, proposed commit message, PR body with AI disclosure and test evidence. Only the contents of the corresponding change.patch belong in each upstream change.

| Recommended order | PR description | Patch | Before | After |
|---|---|---|---|---|
| 1 | [Argsort pointer types](argsort/body.md) | [argsort.cl](argsort/change.patch) | [Two incompatible assignments](argsort/compiler.txt) | Kernel created, [49 pass, 52 unsupported](argsort/after.csv) |
| 2 | [Uniform work-groups](workgroups/body.md) | [repack.cpp](workgroups/change.patch) | [Q4_0 abort, error -54](workgroups/before.txt) | [122 pass, 42 unsupported](workgroups/after.csv) |
| 3 | [MoE divisor](moe/body.md) | [mul_mat_id.cpp](moe/change.patch) | [60 Q4_0 failures](moe/before.csv) | [143 Q4_0 and 129 MXFP4 pass, 8 unsupported](moe/after.csv) |

Repacking comes before MoE in the proposed submission order because an aborted weight upload can prevent the MoE test from reaching the kernel. All three patches apply independently. The argsort change matches the approved watcher digest. The watcher waits for [#35252](https://github.com/ggml-org/llama.cpp/pull/35252) to merge and checks upstream inputs before publishing. Avoid duplicating that submission. The other two remain local and require independent review and authorization. Recheck upstream changes and overlapping PRs before submitting.

## Verification

From the lab root, run `./submissions/verify.sh` or supply an absolute path to a llama.cpp clone containing the base revision. The script uses a temporary index. The worktrees are in `.lab/queue-{argsort,moe,workgroups}` on branches named `opencl-x2-{argsort,moe,workgroups}`. Each passed the staged diff check, the upstream naming check, EditorConfig with the repository's .ecrc and an isolated ggml-opencl build.

Runtime tests used an Adreno X2-90 on Linux 7.3.8-25-omarchy-ssdtest with Mesa Rusticl 26.3.1-arch1.3. Rusticl reports no non-uniform work-groups and warns about unpatched libclc. These tests used the generic OpenCL path with lab compatibility changes. They do not establish stock X2 support, Qualcomm driver compatibility, full-model numerical equivalence or a speedup.

## Reproduce the GPU checks

Use a fresh detached llama.cpp checkout at the revision in base.txt. From the lab root with the staged Rusticl runtime installed, set src to its absolute path and build to a separate empty build directory. The original run used the following sequence. The uncorrected workgroup and MoE runs intentionally fail. Disable core dumps and run each step separately.

```bash
ulimit -c 0
k=ggml/src/ggml-opencl/kernels/argsort.cl
cc -Wall -Wextra -I.lab/root/usr/include address-test.c -lOpenCL -o .lab/queue-compiler
cp "$src/$k" "$build/argsort-before.cl"
git -C "$src" apply "$PWD/submissions/argsort/change.patch"
./rusticl .lab/queue-compiler "$build/argsort-before.cl" "$src/$k" --argsort
git -C "$src" apply --include='ggml/src/ggml-opencl/*' "$PWD/rusticl.patch" "$PWD/kernels.patch"
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF \
  -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
  -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build "$build" -j8 --target ggml-opencl test-backend-ops llama-simple
run_opencl_comparison() {
    systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 240 \
      ./rusticl env GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-queue \
      "$build/bin/test-backend-ops" test -b GPUOpenCL --output csv "$@"
}
run_opencl_comparison -o ARGSORT
run_opencl_comparison -o MUL_MAT -p 'type_a=q4_0,'  # expected abort on this driver
git -C "$src" apply "$PWD/submissions/workgroups/change.patch"
cmake --build "$build" -j8 --target ggml-opencl
run_opencl_comparison -o MUL_MAT -p 'type_a=q4_0,'
run_opencl_comparison -o MUL_MAT_ID -p 'type_a=(q4_0|mxfp4),'  # expected failures
git -C "$src" apply "$PWD/submissions/moe/change.patch"
cmake --build "$build" -j8 --target ggml-opencl
run_opencl_comparison -o MUL_MAT_ID -p 'type_a=(q4_0|mxfp4),'
run_opencl_comparison -o MUL_MAT -p 'type_a=(q1_0|q4_0|q4_1|q5_0|q5_1|mxfp4|q8_0|q4_K|q5_K),type_b=f32,m=(16|40|100),n=(1|2),'
```

The [nine-format selection](workgroups/formats.csv) overlaps the Q4_0 suite. Count each run separately. The MoE CSV files omit diagnostic prefixes, with one [original failure](moe/example.txt) retained. All 60 failures had fewer tokens than experts.

[Model trace excerpts](models.txt) cover Llama 3.2 1B Instruct Q4_0 with 17/17 layers offloaded and Nemotron Cascade 3 speed-q40 with one and two layers offloaded. The latter moved both final expert operations to OpenCL only with two layers. Run `./rusticl env GGML_SCHED_DEBUG=2 "$build/bin/llama-simple" -m "$model" -ngl "$layers" -n 8 'The capital of France is'` with layers set to 99 for Llama and 1 then 2 for Cascade.

## December 21 compatibility check

Tested the six affected files from [58b4833a](https://github.com/ggml-org/llama.cpp/commit/58b4833a34600790b5daa4ef51e6c165b496bd41). A full shallow fetch timed out. Each submission and both portable patches applied separately, as did the Q4_K address-space fix.

- Rusticl reproduced [both argsort errors and created the corrected kernel](../results/head-argsort.txt). Peak 43.6°C. This was compilation only.
- The extracted MoE expression passed 10,240 positive token/expert combinations. The actual conversion helper passed a mock enqueue, wait and release at each block count from 1 through 1,024 with nine call sites. These source-level checks supplement the existing device results.
- On the X2-90 the patched [Q4_0](../results/head-q4.csv) and [Q8_0](../results/head-q8.csv) kernels each matched 9,648 scalar outputs, including partial subgroups. Peaks 37.0°C and 43.2°C. A new upstream Q8 tail clamp was retained outside the fallback. Only one physical subgroup width was measured. The 280 additional simulated dispatches in test_subgroup.py exercise widths 8 to 128 with exact integer arithmetic.
- #35252 remains open awaiting another review. Preserve the single-PR submission sequence and recheck current source after merge.

Use the guarded isolated runner from the lab root for each command. Pass submissions/recheck.sh an empty case folder and the full revision above. Use the resulting compiler with before.cl, after.cl and --argsort under ./rusticl. Run submissions/check-dispatch.py with the source case folder and a fresh case directory. For the device tests run the existing portable-mv and portable-q8/check binaries under Rusticl from that second directory so they read the new .lab kernels. The checks use an existing set of compiled local test harnesses and do not build a new full backend.
