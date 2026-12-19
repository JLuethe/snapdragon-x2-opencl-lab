## Overview

Cast the adjusted argsort pointers back to global float and int pointers. Rusticl rejects the previous assignments when compiling kernel_argsort_f32_i32.

The offset arithmetic remains in bytes. The casts now match the input and output parameters.

## Additional information

On Linux with Mesa Rusticl and an Adreno X2-90, the standalone compiler check reproduced both errors and created the corrected kernel. With separate local X2 compatibility patches, 49 supported ARGSORT cases passed against CPU and 52 were unsupported. I also tested Qwen4 35B A3B and Nemotron Cascade 3 with those local patches. This PR only changes the two casts.

[Compiler output](https://github.com/JLuethe/snapdragon-x2-opencl-lab/blob/4b66955091016aa4c13b8b49dc052376841d9326/results/study/argsort-compiler.txt) and [operation results](https://github.com/JLuethe/snapdragon-x2-opencl-lab/blob/4b66955091016aa4c13b8b49dc052376841d9326/results/followup/argsort.csv).

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. Codex helped diagnose the compiler errors, prepare the fix, run tests and prepare this submission under my direction.

_Written with Codex_
