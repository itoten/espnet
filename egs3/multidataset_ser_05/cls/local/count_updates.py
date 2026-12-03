"""Count the optimizer updates of a run, for ``MULTIDATASET_SER_05_MAX_STEPS``.

The lr schedule needs the number of updates of the whole run in advance. With
the corpus up-sampling sampler (``catpow_numel``) the batches of an epoch
depend on the epoch's random draw, so this builds the sampler of every epoch
as training does (ESPnet2's ``CategoryPowerNumElementsSampler``, from the
shape file of ``collect_stats`` and ``corpus2utt`` of the data setting) and
adds up ``len(sampler) // (accum_grad * num_gpus)``.

Usage (after ``create_dataset`` and ``collect_stats``):
    python local/count_updates.py --data_dir $MULTIDATASET_SER_05_OUTPUT \
        --beta 0.5 --batch_bins 20160000 --epochs 20
Prints the number of updates (the last line holds it alone).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from espnet2.samplers.category_power_sampler import CategoryPowerNumElementsSampler


def count_updates(
    data_dir: Path,
    beta: float,
    batch_bins: int,
    epochs: int,
    accum_grad: int = 1,
    num_gpus: int = 1,
    max_batch_size: int | None = None,
) -> list[int]:
    """Return the number of updates of each epoch (1 to ``epochs``).

    Raises:
        FileNotFoundError: If the shape file or ``corpus2utt`` is missing.
    """
    shape = data_dir / "stats" / "train" / "feats_shape"
    corpus2utt = data_dir / "corpus2utt"
    for path in (shape, corpus2utt):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run create_dataset and collect_stats")
    return [
        len(
            CategoryPowerNumElementsSampler(
                batch_bins,
                [str(shape)],
                upsampling_factor=beta,
                category2utt_file=str(corpus2utt),
                epoch=epoch,
                max_batch_size=max_batch_size,
            )
        )
        // (accum_grad * num_gpus)
        for epoch in range(1, epochs + 1)
    ]


def main() -> None:
    """Parse the arguments and print the count."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--batch_bins", type=int, default=20160000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--accum_grad", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_batch_size", type=int, default=None)
    args = parser.parse_args()
    per_epoch = count_updates(
        args.data_dir,
        args.beta,
        args.batch_bins,
        args.epochs,
        args.accum_grad,
        args.num_gpus,
        args.max_batch_size,
    )
    print(f"updates per epoch {min(per_epoch)}-{max(per_epoch)}, {args.epochs} epochs:")
    print(sum(per_epoch))


if __name__ == "__main__":
    main()
