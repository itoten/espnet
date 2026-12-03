"""Multi-dataset (multidataset_ser_05) dataset module."""

from egs3.multidataset_ser_05.cls.dataset.builder import (
    MultidatasetSer05Builder as DatasetBuilder,
)
from egs3.multidataset_ser_05.cls.dataset.dataset import (
    MultidatasetSer05Dataset as Dataset,
)

__all__ = ["Dataset", "DatasetBuilder"]
