"""Evaluation data of multidataset_ser_05 for prompting a speech LLM.

The data is the `cls` recipe's (`egs3/multidataset_ser_05/cls`, which reads
the evaluation corpora of multidataset_ser_04); this recipe only reads it, so
`DatasetBuilder` is that recipe's builder.
"""

from egs3.multidataset_ser_05.cls.dataset.builder import (
    MultidatasetSer05Builder as DatasetBuilder,
)
from egs3.multidataset_ser_05.qwen2_5_omni.dataset.dataset import (
    VoxEmoEvalDataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
