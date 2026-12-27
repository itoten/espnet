"""System for SingLEM, the single-channel EEG foundation model.

SingLEM (Sukhbaatar et al., IEEE JBHI 2026) learns one encoder for single
EEG channels by masked-autoencoder pretraining. This system runs that
pretraining: ``create_dataset`` cuts the recordings into single-channel
token sequences, and ``train`` fits
:class:`espnet3.systems.singlem.src.pretrain_model.SingLEMPretrainModel`.
"""

from typing import ClassVar

from espnet3.contract.stages import StageSpec
from espnet3.systems.base.system import BaseSystem

# Lightning records the constructor arguments only of the BatchSampler
# subclasses already imported when it builds the dataloader, and needs them to
# rebuild the sampler; import it with the system so that it is known in time.
from espnet3.systems.singlem.src import sampler  # noqa: F401


class SingLEMSystem(BaseSystem):
    """System that pretrains SingLEM.

    Pretraining needs neither label inventories nor shape statistics: items
    are token sequences, batched by length by a plain DataLoader with
    :class:`espnet3.systems.singlem.src.sampler.SameLengthBatchSampler`. The
    stages are therefore ``create_dataset`` and ``train`` only.

    Examples:
        >>> [s.name for s in SingLEMSystem.stages]
        ['create_dataset', 'train']
    """

    stages: ClassVar[tuple[StageSpec, ...]] = (
        StageSpec(name="create_dataset", config="training", log_dir="data_dir"),
        StageSpec(name="train", config="training", log_dir="exp_dir"),
    )
