# SPDX-License-Identifier: Apache-2.0
"""oQ export of converted Mistral Large 5 (NemoChonk) checkpoints.

The source is the converter's output: routed experts in the release's MXFP4 and
the trunk in MXFP8, affine 8-bit or BF16. Packed tensors reach oQ as logical
BF16 weights, and MXFP4/MXFP8 ones pass through when the plan keeps their
width. Calibration runs the model's own decoder layers one at a time.
"""

import re
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from transformers import PreTrainedTokenizerFast

from ... import oq
from . import MODEL_TYPE
from .loading import load

_PREFIX = "language_model.model.layers."
_MTP_PREFIX = "language_model.mtp."
_HEAD = "language_model.lm_head"
_AFFINE_EXPERT = re.compile(
    rf"({re.escape(_PREFIX)}\d+\.mlp\.switch_mlp\.w[12])\.biases"
)
_PASSTHROUGH_MODES = ("mxfp4", "mxfp8")
_PERTURB_GROUP_SIZE = 64


def is_conversion(config):
    """Whether ``config`` is the converter's output rather than an oQ build.

    The converter keeps the release's MXFP4 experts as the default spec; oQ
    writes an affine default.
    """
    return (
        config.get("model_type") == MODEL_TYPE
        and (config.get("quantization") or {}).get("mode") == "mxfp4"
    )


def check_level(config, oq_level):
    if is_conversion(config) and oq_level > 4:
        raise ValueError(
            f"oQ{oq_level:g} needs more than the 4-bit experts of Mistral Large "
            "5. oQ4 keeps those experts as they are."
        )


def register(index, config):
    """Expose the converter's packed weights as logical BF16 ``.weight`` tensors."""
    if not is_conversion(config):
        return 0
    quantization = config["quantization"]
    stems = [key.removesuffix(".scales") for key in index if key.endswith(".scales")]
    for stem in stems:
        _register_packed(index, stem, quantization.get(stem, quantization))
    return len(stems)


def _register_packed(index, stem, spec):
    weight_key, scales_key, biases_key = (
        f"{stem}.weight",
        f"{stem}.scales",
        f"{stem}.biases",
    )
    bits, group_size, mode = spec["bits"], spec["group_size"], spec["mode"]
    shape = index.source_shape(weight_key)
    cols = shape[-1] * 32 // bits
    affine = mode == "affine"
    if (
        index.source_dtype(weight_key) != "U32"
        or index.source_shape(scales_key) != (*shape[:-1], cols // group_size)
        or affine != (index.source_shape(biases_key) is not None)
    ):
        raise ValueError(f"Unrecognized Mistral Large 5 packed tensor: {stem}")

    def load_packed():
        weight = index.load_source(weight_key)
        scales = index.load_source(scales_key)
        mx.eval(weight, scales)
        return weight, scales

    def materialize():
        weight, scales = load_packed()
        biases = index.load_source(biases_key) if affine else None
        result = mx.dequantize(
            weight,
            scales,
            biases,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.bfloat16,
        )
        mx.eval(result)
        return result

    passthrough = mode in _PASSTHROUGH_MODES
    index.register_virtual(
        weight_key,
        (*shape[:-1], cols),
        "BF16",
        materialize,
        hides=(weight_key, scales_key, biases_key)
        if affine
        else (weight_key, scales_key),
        quant_info=(
            {"kind": mode, "bits": bits, "group_size": group_size, "mode": mode}
            if passthrough
            else None
        ),
        load_packed=load_packed if passthrough else None,
    )


def sanitizer(weights):
    """The converter already writes the runtime layout and dtypes."""
    return weights


sanitizer._omlx_cast_predicate = lambda name: False


def _calibration(model_path, dataset, num_samples, seq_length, *, load_mtp=False):
    model, _ = load(model_path, load_mtp=load_mtp)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(model_path) / "tokenizer.json")
    )
    tokens = oq._load_calibration_data(tokenizer, dataset, num_samples, seq_length)
    if tokens is None or len(tokens) == 0:
        raise ValueError(
            "Mistral Large 5 calibration requires nonempty calibration data"
        )
    return model, tokens


def _embedded(language, tokens):
    width = language.model.num_residual_streams
    states = []
    for row in tokens:
        h = language.model.embed_tokens(row[None])
        streams = mx.broadcast_to(h[:, :, None], (*h.shape[:2], width, h.shape[-1]))
        states.append((streams, None))
    return states


def _forward(language, index, states, before_row=None):
    """One decoder layer over every sample, as a single-shot prefill runs it."""
    layer = language.layers[index]
    outputs = []
    for streams, topk in states:
        if before_row is not None:
            before_row()
        mask = (
            create_ssm_mask(streams, None)
            if layer.is_linear_attention
            else create_attention_mask(streams, None)
        )
        out, topk = layer(streams, mask=mask, shared_topk_idx=topk)
        mx.eval(out if topk is None else (out, topk))
        outputs.append((out, topk))
    return outputs


def collect_imatrix(model, tokens, progress=None):
    """Input statistics of every decoder and MTP linear from the layer walk."""
    language = model.language_model
    collector = oq.OQImatrixCollector()
    states = _embedded(language, tokens)
    for index, layer in enumerate(language.layers):
        collector.install(layer, name_prefix=f"{_PREFIX}{index}.")
        states = _forward(language, index, states)
        collector.restore(layer)
        if progress is not None:
            progress(index + 1, len(language.layers))
    has_mtp = "mtp" in language
    if has_mtp:
        collector.install(language.mtp, name_prefix=_MTP_PREFIX)
    for (streams, _), row in zip(states, tokens):
        hidden = language.model.wide_residual_readout.read_normed(
            streams, language.model.norm
        )
        collector.collect_dense(_HEAD, language.lm_head, hidden)
        if has_mtp:
            mx.eval(language.mtp_forward(hidden[:, :-1], row[None, 1:]))
    if has_mtp:
        collector.restore(language.mtp)
    return collector.entries


def collect_checkpoint_imatrix(
    model_path,
    *,
    calib_dataset,
    num_samples,
    seq_length,
    progress_callback,
    progress_start,
    progress_end,
):
    """oQe imatrix of a converted checkpoint, as oQ's collector returns it."""
    model, tokens = _calibration(
        model_path, calib_dataset, num_samples, seq_length, load_mtp=True
    )

    def progress(done, total):
        oq._emit_progress(
            progress_callback,
            "imatrix",
            progress_start + (progress_end - progress_start) * done / total,
            f"Mistral Large 5 calibration layer {done}/{total}",
        )

    entries = collect_imatrix(model, tokens, progress)
    return entries, {
        "forward": "layerwise_forward",
        "processed_samples": len(tokens),
        "coverage": oq._imatrix_expert_coverage_stats(entries),
        "requires_expert_counts": True,
    }


def _requantize(layer, bits):
    for _, module in layer.named_modules():
        if "scales" not in module:
            continue
        weight = mx.dequantize(
            module.weight,
            module.scales,
            module.get("biases"),
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
        module.weight, module.scales, module.biases = mx.quantize(
            weight, group_size=_PERTURB_GROUP_SIZE, bits=bits, mode="affine"
        )
        module.bits, module.mode = bits, "affine"
        module.group_size = _PERTURB_GROUP_SIZE
        mx.eval(module.weight, module.scales, module.biases)


def measure_sensitivity(
    model_path,
    *,
    bits,
    calib_dataset,
    num_samples,
    seq_length,
):
    """Relative layer output error with the layer's quantized linears at ``bits``."""
    model, tokens = _calibration(model_path, calib_dataset, num_samples, seq_length)
    language = model.language_model
    states = _embedded(language, tokens)
    scores = {}
    for index, layer in enumerate(language.layers):
        outputs = _forward(language, index, states)
        _requantize(layer, bits)
        perturbed = _forward(language, index, states)
        error = power = 0.0
        for (reference, _), (actual, _) in zip(outputs, perturbed):
            reference = reference.astype(mx.float32)
            error += mx.sum(mx.square(reference - actual)).item()
            power += mx.sum(mx.square(reference)).item()
        scores[index] = error / max(power, 1e-10)
        states = outputs
    return scores


def _layer_grams(source, names):
    model, tokens = _calibration(
        source,
        oq._OQE_REFINE_CALIB_DATASET,
        oq._OQE_REFINE_SAMPLES,
        oq._OQE_REFINE_SEQ_LENGTH,
    )
    language = model.language_model
    states = _embedded(language, tokens)
    layers = {oq._extract_layer_index(name) for name in names}
    for index, layer in enumerate(language.layers):
        if index not in layers:
            states = _forward(language, index, states)
            continue
        prefix = f"{_PREFIX}{index}."
        children = dict(layer.named_modules())
        collector = oq._OQGramCollector(
            frozenset(prefix + n for n in children if prefix + n not in names)
        )
        collector.install(layer, name_prefix=prefix)
        states = _forward(language, index, states, collector.begin_forward)
        collector.restore(layer)
        modules = {n: children[n[len(prefix) :]] for n in names if n.startswith(prefix)}
        yield index, modules, collector
        collector.switch_rows.clear()
        mx.clear_cache()


def refine_experts(source, output, weight_map, quantization, *, progress):
    """oQe code refinement of the affine routed experts, against source Grams."""
    names = {match[1] for key in weight_map if (match := _AFFINE_EXPERT.fullmatch(key))}
    if not names:
        return {"status": "skipped", "reason": "no affine routed experts"}
    return oq._refine_expert_grams(
        output,
        weight_map,
        quantization,
        names,
        _layer_grams(source, names),
        progress,
    )
