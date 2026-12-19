## Overview

Keep the broadcast divisor in OpenCL MUL_MAT_ID at least one. When a batch has fewer tokens than experts, integer division produces zero and the generic Q4_0 kernel divides by it.

The kernel already selects the expert before calling the inner routine. The inner routine uses a zero batch index, so the broadcast offset should be zero. The change preserves every positive quotient.

## Additional information

On an Adreno X2-90 running Linux and Mesa Rusticl 26.3.1, Q4_0 went from 83 passes and 60 failures to 143 passes against CPU. All 60 failures had fewer tokens than experts. MXFP4 passed 129 cases in both runs. Three Q4_0 and five MXFP4 cases were unsupported.

<details>
<summary>Reproduction and test environment</summary>

Use the generic OpenCL backend with flattened weights and the Adreno-specific kernels disabled. One failing case has 512 experts, 10 selected experts, one token, m=256 and k=128.

```sh
test-backend-ops test -b GPUOpenCL -o MUL_MAT_ID -p 'type_a=(q4_0|mxfp4),' --output csv
```

Both runs used the same local Rusticl compatibility and repacking fixes on top of 1e74fb875eed. Only the divisor changed between runs. I also ran Nemotron Cascade 3 with Q4_0 experts and two layers offloaded. The scheduler placed both expert matrix multiplications in layer 51 on OpenCL. Llama 3.2 1B Instruct also completed a dense smoke test.

[Expert selection](https://github.com/ggml-org/llama.cpp/blob/1e74fb875eed5e6f99507beaf1b2b3912c804268/ggml/src/ggml-opencl/kernels/mul_mv_id_q4_0_f32_8x_flat.cl#L270-L285) and [offset calculation](https://github.com/ggml-org/llama.cpp/blob/1e74fb875eed5e6f99507beaf1b2b3912c804268/ggml/src/ggml-opencl/kernels/mul_mv_id_q4_0_f32_8x_flat.cl#L112-L122).

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. Codex helped diagnose the failure, prepare the fix, run tests and prepare this submission under my direction.

_Written with Codex_
