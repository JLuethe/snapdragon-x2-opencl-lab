## Overview

Let OpenCL choose the local size when a repack dispatch has a block count that is not divisible by 64. A fixed local size of 64 causes CL_INVALID_WORK_GROUP_SIZE on devices that require uniform work-groups.

Nine conversion paths now share the same launch and event handling. They retain the original local size for aligned counts and the exact global size for all counts. Rounding the global size up could access memory past the last block.

## Additional information

On Linux with an Adreno X2-90 and Mesa Rusticl 26.3.1, the Q4_0 MUL_MAT test aborted at the [conversion launch](https://github.com/ggml-org/llama.cpp/blob/1e74fb875eed5e6f99507beaf1b2b3912c804268/ggml/src/ggml-opencl/repack.cpp#L1163-L1169) with error -54. After the change, 122 cases passed against CPU and 42 were unsupported. A separate selection covering nine weight types passed 120 cases with nine unsupported.

<details>
<summary>Reproduction and test environment</summary>

Use the generic OpenCL backend with flattened weights on a device without non-uniform work-group support. The existing Q4_0 test includes m=40, n=2, k=32, which requires 40 blocks.

```sh
test-backend-ops test -b GPUOpenCL -o MUL_MAT -p 'type_a=q4_0,' --output csv
test-backend-ops test -b GPUOpenCL -o MUL_MAT -p 'type_a=(q1_0|q4_0|q4_1|q5_0|q5_1|mxfp4|q8_0|q4_K|q5_K),type_b=f32,m=(16|40|100),n=(1|2),' --output csv
```

Both Q4_0 runs used the same local Rusticl compatibility changes on top of 1e74fb875eed. Only the repack code changed between them. The additional format checks and model smoke tests also included a separate MUL_MAT_ID divisor fix. Llama 3.2 1B Instruct and Nemotron Cascade 3 both completed short generation runs.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. Codex helped diagnose the failure, prepare the fix, run tests and prepare this submission under my direction.

_Written with Codex_
