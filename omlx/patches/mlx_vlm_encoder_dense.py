# SPDX-License-Identifier: Apache-2.0
"""Bind sentence-transformers Dense heads to mlx-vlm encoder embeddings."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models import bert, modernbert, xlm_roberta
from mlx_vlm.models.pooling import normalize_embeddings, pool_by_config

_ENCODERS = {"bert": bert, "xlm_roberta": xlm_roberta, "modernbert": modernbert}
ENCODER_DENSE_MODEL_TYPES = frozenset(_ENCODERS)


def register_encoder_dense_model(model_type: str, dense_modules) -> str:
    """Register a checkpoint-specific encoder with strict Dense head bindings."""
    module = _ENCODERS[model_type]
    base_model = module.Model

    class DenseEmbeddingMixin(nn.Module):
        def __init__(self, config):
            base_model.__init__(self, config)
            layers = []
            for _path, dense_config, activation in dense_modules:
                layers.append(
                    nn.Linear(
                        dense_config["in_features"],
                        dense_config["out_features"],
                        bias=dense_config.get("bias", True),
                    )
                )
                if not hasattr(nn, activation):
                    raise ValueError(
                        f"The MLX engine does not run the Dense activation {activation}"
                    )
                layers.append(getattr(nn, activation)())
            self.dense = nn.Sequential(*layers)
            self.config.embedding_dim = dense_modules[-1][1]["out_features"]

        def sanitize(self, weights):
            prefixes = {
                f"{Path(path).name}.linear.": f"dense.layers.{2 * index}."
                for index, (path, _config, _activation) in enumerate(dense_modules)
            }
            remapped = {}
            for key, value in weights.items():
                for prefix, target in prefixes.items():
                    if key.startswith(prefix):
                        key = target + key.removeprefix(prefix)
                        break
                remapped[key] = value
            return base_model.sanitize(self, remapped)

        def __call__(
            self, input_ids, attention_mask=None, token_type_ids=None, **kwargs
        ):
            outputs = base_model.__call__(
                self,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
                **kwargs,
            )
            hidden = outputs.last_hidden_state
            if attention_mask is None:
                attention_mask = mx.ones(hidden.shape[:2])
            pooling_config = getattr(self, "pooling_config", None) or {
                "pooling_mode": "mean"
            }
            outputs.text_embeds = normalize_embeddings(
                self.dense(pool_by_config(hidden, attention_mask, pooling_config))
            )
            return outputs

    class BertDenseEmbeddingModel(DenseEmbeddingMixin, bert.Model):
        pass

    class XlmRobertaDenseEmbeddingModel(DenseEmbeddingMixin, xlm_roberta.Model):
        pass

    class ModernBertDenseEmbeddingModel(DenseEmbeddingMixin, modernbert.Model):
        pass

    model_class = {
        bert: BertDenseEmbeddingModel,
        xlm_roberta: XlmRobertaDenseEmbeddingModel,
        modernbert: ModernBertDenseEmbeddingModel,
    }[module]
    name = model_class.__name__
    setattr(module, name, model_class)
    return name
