"""Tests for SameLengthBatchSampler."""

import numpy as np
import pytest
from torch.utils.data import RandomSampler, SequentialSampler

from espnet3.systems.singlem.src.sampler import SameLengthBatchSampler


class _Lengths:
    def __init__(self, lengths):
        self._lengths = np.asarray(lengths)

    def __len__(self):
        return len(self._lengths)

    def get_item_lengths(self):
        return self._lengths


class _Combined:
    def __init__(self, *parts):
        self.datasets = list(parts)


def test_batches_hold_one_length_and_cover_every_item():
    lengths = [16] * 50 + [2] * 7 + [9] * 13
    data = _Lengths(lengths)
    sampler = SameLengthBatchSampler(RandomSampler(range(len(data))), 8, False, data)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 7 + 1 + 2
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for batch in batches:
        assert len({lengths[i] for i in batch}) == 1
        assert len(batch) <= 8


def test_drop_last_drops_each_lengths_partial_batch():
    data = _Lengths([16] * 10 + [2] * 3)
    sampler = SameLengthBatchSampler(SequentialSampler(range(13)), 4, True, data)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 2
    assert all(len(b) == 4 for b in batches)


def test_sequential_sampler_keeps_the_order():
    data = _Lengths([3, 5, 3, 5, 3])
    sampler = SameLengthBatchSampler(SequentialSampler(range(5)), 2, False, data)
    assert list(sampler) == [[0, 2], [4], [1, 3]]


def test_lengths_of_a_combined_dataset_are_concatenated():
    data = _Combined(_Lengths([4, 4]), _Lengths([7]))
    sampler = SameLengthBatchSampler(SequentialSampler(range(3)), 4, False, data)
    assert list(sampler) == [[0, 1], [2]]


def test_no_lengths_is_an_error():
    with pytest.raises(ValueError):
        SameLengthBatchSampler(SequentialSampler(range(0)), 4, False, _Lengths([]))
