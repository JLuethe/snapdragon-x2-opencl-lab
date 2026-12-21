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
