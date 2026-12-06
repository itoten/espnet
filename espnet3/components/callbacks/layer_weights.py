"""Log the layer weights of every weighted sum of hidden states."""

from __future__ import annotations

import logging

import lightning.pytorch as pl
import torch

logger = logging.getLogger("lightning")


class LayerWeightLogger(pl.Callback):
    """Log the softmax layer weights of ESPnet's ``Featureizer`` each epoch.

    A learned weighted sum of hidden states (``espnet2.asr.frontend.
    espnet_ssl.Featureizer``, S3PRL's ``Featurizer``) keeps its weights as
    logits that start at zero (equal weights) and are turned into weights by a
    softmax. Whether the sum uses some layers more than others is only visible
    in those weights, and the averaged checkpoint that training keeps mixes
    several epochs, so this callback records them at the end of every training
    epoch: in the training log (one line per weighted sum) and, per layer, as
    ``layer_weights/<module>/<index>`` in the experiment logger, besides
    ``layer_weights/<module>/max`` and ``layer_weights/<module>/entropy`` (the
    entropy over its maximum ``log(num_layers)``: 1 for equal weights).

    It does nothing for a model without a weighted sum.

    Examples:
        .. code-block:: yaml

            trainer:
              callbacks:
                - _target_: espnet3.components.callbacks.layer_weights.LayerWeightLogger
    """

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        """Log the softmax of every Featureizer's weights."""
        from espnet2.asr.frontend.espnet_ssl import Featureizer

        for name, module in pl_module.named_modules():
            if not isinstance(module, Featureizer):
                continue
            weights = torch.softmax(module.weights.detach().float(), dim=-1)
            entropy = float(-(weights * weights.clamp_min(1e-12).log()).sum())
            entropy /= float(torch.log(torch.tensor(float(weights.numel()))))
            key = name.removeprefix("model.")
            metrics = {f"layer_weights/{key}/{i}": w for i, w in enumerate(weights)}
            metrics[f"layer_weights/{key}/max"] = weights.max()
            metrics[f"layer_weights/{key}/entropy"] = torch.tensor(entropy)
            pl_module.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=False)
            if trainer.is_global_zero:
                logger.info(
                    "Layer weights of %s after epoch %d (entropy %.3f): %s",
                    key,
                    trainer.current_epoch + 1,
                    entropy,
                    " ".join(f"{i}:{float(w):.3f}" for i, w in enumerate(weights)),
                )
