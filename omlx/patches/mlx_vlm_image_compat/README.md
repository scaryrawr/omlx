# mlx-vlm image compatibility

oMLX delegates image model detection, per-model sampling defaults and input
validation to mlx-vlm.

The tokenizer patch forces the native Z-Image tokenizer to load locally with
`trust_remote_code=False`, preserving oMLX's safe model-loading default.

Local generation loading checks supported checkpoint metadata before folder
aliases, matching mlx-vlm's capability probe. The pinned loader otherwise
checks aliases first and can select Qwen for a renamed Mage-Flow checkpoint.
Remote references and checkpoints without a supported metadata match still
use the native loader.

The FLUX.2 VAE loader transposes convolution weights by shape alone, so the
RGB encoder `conv_in` (3 input channels, 3x3 kernel) stays in PyTorch layout
in diffusers checkpoints and corrupts every encoded source image. The patch
infers the layout once per checkpoint from the convolutions whose shape
differs, then transposes the ones mlx-vlm kept as stored. This affects FLUX.2
and Ideogram 4.6 reference-image encoding; MLX-layout checkpoints load
unchanged.

The patch also registers oMLX's Ideogram 4.6 dev implementation
(`omlx/patches/mlx_vlm_ideogram46`) as mlx-vlm image model type `ideogram46`,
so local `Ideogram46Pipeline` snapshots are detected for generation and
reference-image editing. Discovery applies the patch before its first
mlx-vlm capability probe because mlx-vlm caches model-type lookups.
