"""Log the gradient norm of every optimizer step."""

from __future__ import annotations

import lightning.pytorch as pl
import torch


class GradNormLogger(pl.Callback):
    """Log the total gradient norm before clipping, as ESPnet2's trainer does.

    ESPnet2's trainer reports ``grad_norm``, the total L2 norm of the
    gradients that ``clip_grad_norm_`` returns. ESPnet3 clips through
    Lightning (``gradient_clip_val``), which does not log the norm, so this
    callback computes the same total in ``on_before_optimizer_step``, which
    Lightning calls after the gradients are complete (summed over the
    accumulated batches and across devices) and before it clips them.

    It logs ``train/grad_norm`` and ``train/grad_clipped`` (1 when the norm is
    above the trainer's ``gradient_clip_val``, else 0), so that the training
    log shows how large the gradients are and how often clipping changes
    them.

    Examples:
        .. code-block:: yaml

            trainer:
              gradient_clip_val: 1.0
              callbacks:
                - _target_: espnet3.components.callbacks.grad_norm.GradNormLogger
    """

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        """Compute the total L2 norm of the gradients and log it."""
        grads = [
            p.grad.detach()
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not grads:
            return
        norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
        )
        pl_module.log("train/grad_norm", norm, on_step=True, on_epoch=False)
        clip = trainer.gradient_clip_val
        if clip:
            pl_module.log(
                "train/grad_clipped",
                (norm > float(clip)).float(),
                on_step=True,
                on_epoch=False,
            )
