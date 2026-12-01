"""Multi-dataset (multidataset_ser_04) dataset module."""

from egs3.multidataset_ser_04.cls.dataset.builder import (
    MultidatasetSer04Builder as DatasetBuilder,
)
from egs3.multidataset_ser_04.cls.dataset.dataset import (
    MultidatasetSer04Dataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
