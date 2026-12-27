"""Batches of sequences that all have the same number of tokens.

SingLEM is pretrained on sequences of consecutive tokens whose length "can
vary across batches", while "each batch has a uniform length" (Sukhbaatar et
al., arXiv 2509.17920v3, Sec. III-E). The official network has no padding
mask, so a batch must not mix lengths.

ESPnet has no sampler that guarantees this: the ESPnet2 samplers sort by
length (``sorted``, ``length``, ``numel``, ``folded``) and fill batches across
length boundaries, and they read shape files. This sampler groups by the
lengths the dataset itself reports (``OmniIODataset.get_item_lengths``, the
query's ``length`` column), and is used as the per-mode ``batch_sampler`` of
ESPnet3's standard DataLoader, like ``egs3/voxceleb/esp2_spk``'s
``SpeakerBalancedBatchSampler``.
"""

from __future__ import annotations

import random
from typing import Iterator, List

import numpy as np
from torch.utils.data import BatchSampler, Sampler, SequentialSampler

__all__ = ["SameLengthBatchSampler"]


class SameLengthBatchSampler(BatchSampler):
    """Group a sampler's indices into batches of one item length.

    The indices come in the order of ``sampler`` (random when the mode
    shuffles) and are put into one bucket per length; each bucket is cut into
    batches of ``batch_size``. Unless the sampler is sequential, the batches
    of all lengths are then shuffled together, so that the short, rare
    lengths are spread over the epoch instead of coming last. The order is
    drawn from the sampler's own indices, so it changes every epoch with the
    sampler (and with Lightning's ``DistributedSampler`` under DDP).

    Args:
        sampler: Yields dataset indices, e.g. a ``RandomSampler``.
        batch_size: Items per batch, per rank.
        drop_last: Whether to drop each length's final partial batch. Rare
            lengths may have fewer items than one batch, so dropping can
            lose every item of a length.
        dataset: A ``CombinedDataset`` whose datasets provide
            ``get_item_lengths()``, or a single such dataset.

    Raises:
        ValueError: If the dataset reports no lengths.

    Examples:
        >>> class Toy:
        ...     def get_item_lengths(self):
        ...         return np.array([3, 5, 3, 5, 3])
        >>> batches = SameLengthBatchSampler(
        ...     SequentialSampler(range(5)), 2, False, Toy())
        >>> list(batches)
        [[0, 2], [4], [1, 3]]
    """

    def __init__(
        self,
        sampler: Sampler[int],
        batch_size: int,
        drop_last: bool,
        dataset,
    ) -> None:
        """Read every item's length from the dataset."""
        super().__init__(sampler, batch_size, drop_last)
        self.dataset = dataset
        parts = getattr(dataset, "datasets", [dataset])
        lengths = [np.asarray(part.get_item_lengths()) for part in parts]
        if not lengths or sum(len(part) for part in lengths) == 0:
            raise ValueError("SameLengthBatchSampler needs item lengths")
        self._lengths = np.concatenate(lengths).astype(np.int64).tolist()

    def _batches(self) -> List[List[int]]:
        indices = list(self.sampler)
        buckets: dict[int, List[int]] = {}
        for index in indices:
            buckets.setdefault(self._lengths[index], []).append(index)
        batches = []
        for length in sorted(buckets):
            bucket = buckets[length]
            for start in range(0, len(bucket), self.batch_size):
                batch = bucket[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if not isinstance(self.sampler, SequentialSampler) and indices:
            random.Random(hash(tuple(indices[:64]))).shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        """Yield batches of dataset indices, one length per batch."""
        yield from self._batches()

    def __len__(self) -> int:
        """Return the number of batches of one pass over the sampler."""
        counts: dict[int, int] = {}
        for index in self.sampler:
            length = self._lengths[index]
            counts[length] = counts.get(length, 0) + 1
        if self.drop_last:
            return sum(n // self.batch_size for n in counts.values())
        return sum(-(-n // self.batch_size) for n in counts.values())
