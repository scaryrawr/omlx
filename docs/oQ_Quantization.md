# oQ: oMLX Quantization

oQ makes a full-precision model smaller.

| Grade | Format | Runs in | Choose it for |
|---|---|---|---|
| oQ | MLX affine | oMLX, mlx-lm, mlx-vlm, other MLX apps | Quick builds, widest compatibility |
| oQe (enhanced) | MLX affine, better rounding | Same as oQ | Better quality, still standard MLX |
| oQh (high precision) | oQh trellis codes | oMLX only | Best quality per size at low bits |
| oQx (extended) | Sub-2-bit trellis codes | [scaryrawr/omlx](https://github.com/scaryrawr/omlx) | Experimental compression for large MoEs |

- oQ and oQe are standard MLX models. Any MLX app can load them.
- oQh is more accurate than oQe at the same size, most of all at 2 to 3.5 bits.
- Only oMLX can run oQh.

All grades are mixed precision. oQ measures each layer and gives more bits to the layers that need them. The total size stays close to the level you pick.

## Quick start

1. Open the admin dashboard and go to **Models > oQ Quantization**.
2. Pick a **Source Model** and an **oQ Level**.
3. Pick a **Precision**. oQe is the default. On supported models the trellis option is labeled oQx below level 2 and oQh otherwise.
4. Press **Start**. The queue shows progress and time left.

The output goes to your model directory, for example `Qwen3.5-9B-oQ4e`. Start with **oQ4e** for most models. For low bits, use oQh if your model supports it.

## Levels

| Level | Bits per weight | When to use |
|---|---|---|
| oQ1 | 1-bit routed expert codes | Experimental, large MoEs |
| oQ1.5 | 1.5-bit routed trellis budget or mixed 1/2-bit affine | Experimental, large MoEs |
| oQ2 | about 2.8 to 3.0 | Very large MoE models |
| oQ2.5 | about 3.1 to 3.3 | Large MoE models |
| oQ2.7 | about 3.25 to 3.35 | oQ2.5 with more 3-bit experts |
| oQ3 | about 3.6 to 3.8 | Tight memory |
| oQ3.5 | about 3.8 to 4.0 | oQ3 with 4-bit expert down projections |
| oQ4 | about 4.7 to 4.8 | Recommended default |
| oQ5 | about 5.5 to 5.7 | Higher quality |
| oQ6 | about 6.5 to 6.7 | Very close to the original |
| oQ8 | about 8.5 | Everything at 8-bit |

Size in GB is about parameters × bits per weight ÷ 8. A 9B model at oQ4 is about 5.6 GB. Use the 2-bit levels for large MoE models. Start dense models at oQ3 or higher.

### Experimental levels below oQ2

Use these levels when routed experts dominate the checkpoint. Check quality against the source on your own workload before relying on the output. The level describes the expert codes. Scales, protected layers, vision weights and offloaded tables can raise the overall bits per weight considerably.

- **oQ1x and oQ1.5x** require [scaryrawr/omlx](https://github.com/scaryrawr/omlx). The `x` suffix identifies extended trellis support. Earlier experimental builds named `oQ1h` or `oQ1.5h` still load in this fork. Renaming a checkpoint does not change which decoder it needs.
- A 16 × 16 tile at 1 or 1.5 bits takes 8 or 12 packed 32-bit words respectively. Gate/up and down share a code within each routed expert layer. The planner can spend spare bytes from other groups on sensitive expert layers, so the average code width can exceed the selected level.
- For routed experts encoded below 2 bits, the converter adjusts the stored row scales to restore each matrix's original Frobenius norm. This adds no checkpoint bytes or inference steps.
- **oQ1e** uses binary MLX affine weights. **oQ1.5e** raises routed down projections to 2 bits. At group size 64, two 16-bit metadata values per group add 0.5 bits per weight. Loading requires one-bit MLX support, including `gather_qmm` for experts. Some mlx-vlm releases only load one-bit dense layers; this fork handles stacked experts too.

## How it works

1. Reads the model one tensor at a time.
2. Measures how much the bits it plans for each layer change the model's next-token predictions.
3. Plans the bits. Sensitive tensors get extra bits.
4. Rounds and writes each tensor.

**oQe** rounds more carefully:

- It finds which input channels matter most (an imatrix).
- It picks scales that keep those channels accurate.
- It refits the scales by least squares.
- After writing, it checks each layer's output and fixes a few values.

The imatrix is saved in `.oqe_imatrix` and reused by later builds. On an M3 Ultra, Qwen3.5-9B takes about 7 minutes.

**oQh** uses the same bit plan but stores weights as trellis codes:

- It rotates each layer's input and output with Hadamard transforms.
- A GPU search turns each 16 x 16 tile into a short bit stream.
- Each tile's error is carried into the next tiles.
- The planner chooses codes from 1 to 6 bits. Levels oQ2h and higher keep a 2-bit minimum.
- Tensors planned at 8-bit become 6-bit codes. The saved bytes go to sensitive layers.

Below oQ2h the planner budgets routed trellis codes separately from affine scale and bias storage. Building takes longer than oQe, under an hour for Qwen3.5-9B on an M5 Ultra.

### What gets protected

- Output head and embeddings: 8-bit when the budget allows.
- MoE routers and norms: full precision.
- Shared-expert gates: 8-bit.
- Vision and audio encoders: not quantized.
- Routed experts: base bits. Some levels lift them by one bit.
- MTP heads (with **Preserve MTP weights**): kept at 4-bit or more.

### Calibration data

All calibration data ships with oMLX. Nothing is downloaded. It covers code, chat, tool calling, reasoning, and English, Korean, Chinese, Japanese, German, French and Spanish text. Sampling uses a fixed seed, so runs are repeatable.

## oQh

oQh stores weights as trellis codes. oMLX's own engine, built for Apple GPUs, handles them:

- A Metal tile search encodes the weights.
- Metal kernels decode them in decode, prefill and MoE.
- Qwen4, GLM-5.3 and DeepSeek V4.1 keep fused fast paths.

The code types follow the FITQ specification.

- **Models:** Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, Qwen3.8-Flash-Next, Agnes 3.1 Flash (including MTP), Agnes 3.1 Pro, GLM-5.3, DeepSeek V4.1, Hy4, Hy4-flash, ERNIE 5.5 Flash, Inkling 2 Mini, LFM3 (text only), Muse Glimmer 1.5 and RecursiveSI Flint.
- **Flint:** oQh encodes the routed experts. The dense layers, router and shared experts use the ordinary oQ plan. MoE expert offload supports Flint oQ, oQe and oQh v2 builds.
- **Other models:** oQh stops with an error that names the model type.
- **What changes:** every decoder linear the kernels can take, attention and experts alike.
- **What stays:** embeddings, the output head, routers, norms, MTP heads and a few odd-shaped tensors.
- **Levels:** oQh goes up to oQ6h. At oQ8 every target would take affine 8-bit anyway, so oQ8 builds use oQe.
- **Spare bytes:** when targets reach the top trellis code with bytes to spare, as at oQ6h, those bytes turn whole blocks into 8-bit, affine or the source's own 8-bit format. Attention blocks go first, then the MoE blocks of the most sensitive layers.
- **FP4 sources:** DeepSeek V4.1 and ERNIE 5.5 Flash take oQh below oQ4 only.
- **Inkling 2 Mini:** only the routed experts change. From oQ4 up, the experts the release ships in NVFP4 stay as they are.
- [MoE expert offload](experimental/MoE_Expert_Offload.md#supported-models) supports oQh v2 builds with trellis experts, including Qwen4 and Agnes builds with affine expert layers and Inkling 2 builds with NVFP4 expert layers.
- **A8 prefill:** dense Qwen3.5-type builds and the experts of DeepSeek V4.1 builds support it on M5 and newer. The activations are quantized after the input rotation. Other MoE builds do not support it.
- **Not supported:** mlx-lm, mlx-vlm, Splash, ANE prefill and cluster tensor parallel.
- **Older builds:** oQh version 1 models still load.

| Model | Level | Size | oQh v1 KL | oQh KL |
|---|---|---|---|---|
| Qwen3.5-9B | oQ2.5 | 3.8 GB | 0.118 | 0.061 |

KL divergence from the original on general text (FLORES). Lower is better. Same plan and size.

## Options

| Option | What it does |
|---|---|
| oQ Level | Size and quality level, see the table above |
| Precision | oQ, oQe (default) or oQh. oQh runs only in oMLX |
| Enhanced quantization (oQe) | Uses the imatrix when rounding. Recommended |
| Text Only | Leaves out the vision encoder of a vision-language model and writes a text-only model |
| Preserve MTP weights | Keeps the MTP heads so Lightning MTP works after quantization. On by default when the model has them. Adds `-mtp` to the name |
| Allow custom model code | Allows the checkpoint's Python code for this quantization job. Off by default and resets when the source changes. Existing Model Settings trust still applies |
| Engram table precision | `Auto` follows the existing oQ policy. Where supported by the source and loader, `8-bit` writes MLX affine from floating-point tables or copies the source FP8 values and scales. `16-bit` copies source BF16 or FP16 bytes. Explicit choices add `-engram8` or `-engram16` to the output name. DeepSeek V4.1 FP8 copies use the existing `-ngram` suffix |
| Keep original Engram tables | Legacy alias for keeping DeepSeek V4.1 and Qwen4/Agnes (qwen4_exp/qwen4_moe/agnes_moe/agnes_pro) Engram tables, or the Qwen4/Agnes n-gram PLE table, at original precision. Adds `-ngram` |
| Combine other model's MTP head | Grafts an MTP head from another checkpoint of the same architecture, or a Gemma 4 assistant model, into the output |
| Non-quant weight dtype | bfloat16 (default) or float16 for unquantized weights and quantization scales. float16 adds `-fp16` to the name |
| Sensitivity Model | Measures sensitivity on an already quantized copy of the model to use about 4x less memory |
| Reuse imatrix cache, Imatrix cache path | Control where the imatrix is stored and whether a compatible one is reused |
| Calibration samples, Sequence length | How much text oQe runs for the imatrix |
| Strict imatrix coverage | Stops with an error when a tensor has no imatrix entry, instead of quantizing that tensor with standard oQ |

Qwen3.8-Flash-Next text-only exports use the mlx-vlm engine to serve text requests. The exported model advertises text input only.

## Memory and disk

Writing the quantized model reads and writes tensors incrementally. Calibration
usually needs the model in memory:

- If the model does not fit in about 75% of the available memory, oQ makes a temporary 4-bit copy on disk, calibrates on that copy and deletes it afterwards. This needs extra free disk space while it runs.
- Supported streamed families, including Flint, MiniMax M3 and Qwen4-Exp,
  calibrate one native decoder layer at a time instead of building that proxy.
- If the model does not fit, some models skip oQe's output check. `oq_imatrix_report.json` records it.

Streaming still needs memory for a decoder layer, saved/perturbed weights,
activation boundaries and expert statistics; it is not a hard process-memory
cap. Inspect `oq_imatrix_report.json` for collection and expert coverage before
treating a conversion as validated. Calibration coverage alone is not a
model-quality evaluation.

## Supported models

oQ works with models that mlx-lm or mlx-vlm can load. The source must be the original BF16, FP16, FP8, MXFP8 or Gemma 4 QAT checkpoint. Already quantized MLX models do not work.

- BF16 or FP16 weights.
- FP8 or MXFP8 weights. oQ reads them with their original scales, and keeps a tensor at its source precision when the plan would not lower it.
- Gemma 4 QAT checkpoints.

Models that are already MLX-quantized cannot be used as a source.

In the web quantizer, **Engram table precision** controls the offloaded
Engram or N-gram PLE tables independently of the model's oQ level.
**Auto** follows the existing oQ policy and shows the table bit width for
the selected level. For example, Hy4 Flash at oQ3.5e shows **Auto (4-bit)**.
The output-size preview includes the selected table precision. The 8-bit
and 16-bit choices appear only when supported by the source checkpoint
and its SSD loader.

Some models have their own rules:

- **DeepSeek V4.1:** oQ1, oQ1.5, oQ2, oQ2.5, oQ2.7, oQ3 and oQ4 with bfloat16 output, from the original checkpoint. oQ4 keeps the original FP4/FP8 projection precision. Engram tables are 4-bit at `Auto`. The legacy API parameter `preserve_ngram_table=true` still copies the original tables and keeps the `-ngram` suffix.
- **Qwen4 and Agnes 3.1:** the N-gram PLE table uses group size 32 and supports `8-bit` (`-engram8`) or `16-bit` (`-engram16`) precision independently of the oQ level. With `qwen4_ple_ssd_offload` enabled, or when residency requires it, the table stays on SSD and is paged in by row instead of being loaded into memory.
- **Hy4 Flash:** BF16 Engram can be copied with 16-bit, independently of the backbone output dtype. Explicit 8-bit affine uses BF16 scales and biases for the SSD loader.
- **Qwen Flash-Next:** The 8-bit option on a source FP8 N-gram PLE copies the table shards and their shared weight scale. The 16-bit option preserves BF16 or FP16 table storage.
- **DeepSeek V4:** float16 output is not supported.
- **Muse Spark Open:** uses mlx-lm's layout and keeps the LM head in BF16. NVFP4 experts stay as they are at oQ4 and above.
- **Inkling 2 with a DSpark drafter:** the drafter is always kept.
- **Mistral 5 (NemoChonk):** oMLX can serve and quantize the original release directory containing `params.json`, `tekken.json`, and the consolidated safetensors shards. To create a separate MLX checkpoint with an MXFP8 trunk, run `python -m omlx.patches.mistral_large5.convert --src <checkpoint> --dst <folder>`. oQ4 preserves the MXFP4 routed experts. Lower levels can requantize them. oQ5 and above are rejected.

## Benchmarks

Greedy decoding, thinking off. oQe with the least-squares refit ([#4385](https://github.com/jundot/omlx/pull/4385)). MMLU, Winogrande, MBPP and GSM8K, 1,900 questions:

| Model | Original | oQ3e | oQ4e |
|---|---|---|---|
| Qwen3.5-9B | 76.53 (18 GB) | 73.79 (4.6 GB) | 77.05 (5.6 GB) |
| Qwen3.6-35B-A3B | 82.68 (67 GB) | 82.68 (16 GB) | 83.05 (20 GB) |

oQ and oQe against uniform 4-bit, before the refit ([#2057](https://github.com/jundot/omlx/pull/2057)). MMLU, Winogrande and MBPP, 1,600 questions:

| Model | Original | mlx-lm 4-bit | oQ4 | oQ4e |
|---|---|---|---|---|
| gemma-4-26B-A4B-it | 82.75 | 79.88 (15.4 GB) | 80.06 (15.8 GB) | 81.62 (15.8 GB) |
| Qwen3.5-9B | 74.25 | 70.12 (6.0 GB) | 70.31 (6.1 GB) | 72.38 (6.1 GB) |
| Qwen3.6-35B-A3B | 80.44 | 81.00 (19.5 GB) | 80.75 (21.1 GB) | 81.00 (21.1 GB) |

## Acknowledgments

- The imatrix follows llama.cpp.
- The least-squares refit was prompted by @tacos8me's m5-ultra project.
- The output check follows the Flip-Refinement step of [MACaQ](https://arxiv.org/abs/2611.10649) (Huawei Computing Systems Lab).
- oQh builds on QTIP's trellis quantization for LLMs.
- oQh code types follow the [FITQ](https://github.com/Morrowmake/fitq) spec by Morrowmake (CC BY 4.0). Its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal.
- [JANG](https://github.com/jjang-ai/jangq) and [Osaurus AI's DeepSeek-V4.1-Flash JANGHT1.4 checkpoint](https://huggingface.co/OsaurusAI/DeepSeek-V4.1-Flash-1214-JANGHT1.4) inspired the experiments with 1-bit and 1.5-bit routed experts. This fork implements those levels using oQh v2 trellis codes and MLX affine weights for oQe.
