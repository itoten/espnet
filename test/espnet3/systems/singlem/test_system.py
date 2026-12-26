"""Tests for the SingLEM system's stage list."""

from espnet3.systems.singlem.system import SingLEMSystem


def test_stages_are_create_dataset_and_train():
    assert [s.name for s in SingLEMSystem.stages] == ["create_dataset", "train"]
