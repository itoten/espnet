"""MSP-Podcast Test1/Test2 in the seven basic-emotion classes."""

from egs3.msppodcast.cls_eval.dataset.builder import (
    MSPPodcastEvalBuilder as DatasetBuilder,
)
from egs3.msppodcast.cls_eval.dataset.dataset import MSPPodcastEvalDataset as Dataset

__all__ = ["Dataset", "DatasetBuilder"]
