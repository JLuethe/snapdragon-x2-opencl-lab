# OpenCL portability experiments

These candidates target [llama.cpp 1e74fb8](https://github.com/ggml-org/llama.cpp/tree/1e74fb875eed5e6f99507beaf1b2b3912c804268). They are separate from the [three queued bug fixes](../submissions/README.md). No upstream submission is scheduled for these experiments.

| Change | Reason | Remaining review |
|---|---|---|
| [Subgroup discovery](discovery.patch) | X2 reports 16 maximum subgroups per workgroup without either legacy subgroup extension. Accept a successful nonzero core query on OpenCL C 3.x when the extensions are missing. Keep zero and failed queries ineligible. | This only answers whether subgroups exist. Actual width, supported operations and required-size guarantees still need dispatch checks. |
| [Decode shuffle](shuffle.patch) | The file already selects KHR or Qualcomm at the top. Limit the later Qualcomm override to compilers exposing both, preserving its precedence there and the existing Qualcomm-only alias. | Test native Qualcomm execution. Neither extension being available still requires a separate host-side fallback. |
| [Rusticl compiler identification](driver.patch) | An unrecognized compiler version defaults to the first enum value, E031. Distinguish the Rusticl platform on Adreno, permit loading generic Q4_0 8x GEMV and avoid treating Mesa as old E031. | Expand Q6_K coverage beyond four small-row cases before proposing this change because the old-compiler workaround also depends on the enum. Check additional Mesa platforms and a vendor driver. |

## Evidence

Each patch built separately as an OpenCL module. [Eligibility mocks and shuffle preprocessing](branches.txt) passed. Preprocessing tests inspect macro selection and do not run proprietary intrinsics. The combined lab build passed [51 targeted CPU comparisons](operations.csv) on X2-90, including 31 F16 matrices, 19 Q4_0 matrices and one routed Q4_0 case. A separate [Q6_K check](q6.csv) passed four additional cases with 16 output rows.

The combined run includes the three queued fixes, the Q4_K address-space correction and the lab-only compiler preamble in cl-common.cpp. The preamble selects Adreno code and removes required subgroup-size attributes for this experiment. It cannot guarantee safe dispatch for arbitrary kernels. These patches alone are insufficient for stock X2 support.

Run `./candidates/check.sh` from the lab after staging the runtime and fetching the [pinned base](../submissions/base.txt) into .lab/upstream-check. The script prints the disposable build directory and preserves logs there. Before any PR, repeat duplicate checks, review the latest source and narrow the patch to the tested behavior.
