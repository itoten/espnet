import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.msppodcast.cls_eval.dataset import builder
from egs3.msppodcast.cls_eval.dataset.dataset import MSPPodcastEvalDataset

CLASSES = ["neutral", "happy", "angry", "sad", "surprise", "fear", "disgust"]

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                   | Description                          |
# |---------------------------------------------|--------------------------------------|
# | test_build_keeps_seven_classes_of_test_sets | C/O/X and Train/Development skipped  |
# | test_build_resamples_to_16k                 | 44.1 kHz source becomes 16 kHz       |
# | test_build_writes_token_list_in_model_order | Order of the models' output layer    |
# | test_read_entries_rejects_unknown_code      | Unknown EmoClass raises              |
# | test_read_entries_allows_one_missing_audio  | One labelled file without audio      |
# | test_source_not_found_message               | Points at $MSPPODCAST                |
# | test_dataset_reads_manifest                 | speech and label of each row         |
# | test_dataset_rejects_unknown_split          | Only test1 and test2                 |

ROWS = [
    ("MSP-PODCAST_0001_0001.wav", "A", "Test1"),
    ("MSP-PODCAST_0001_0002.wav", "N", "Test1"),
    ("MSP-PODCAST_0001_0003.wav", "C", "Test1"),
    ("MSP-PODCAST_0001_0004.wav", "O", "Test1"),
    ("MSP-PODCAST_0001_0005.wav", "X", "Test1"),
    ("MSP-PODCAST_0002_0001.wav", "F", "Test2"),
    ("MSP-PODCAST_0002_0002.wav", "U", "Test2"),
    ("MSP-PODCAST_0003_0001.wav", "H", "Train"),
    ("MSP-PODCAST_0004_0001.wav", "S", "Development"),
]


def _write_corpus(root: Path, rows=ROWS, rate=16000, skip_audio=()) -> Path:
    audio = root / "Audios"
    audio.mkdir(parents=True)
    labels = root / "Labels" / "Labels"
    labels.mkdir(parents=True)
    with (labels / "labels_consensus.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["FileName", "EmoClass", "EmoAct", "SpkrID", "Split_Set"])
        for name, code, split in rows:
            writer.writerow([name, code, "4.0", "1", split])
            if name not in skip_audio:
                sf.write(audio / name, np.zeros(rate, dtype=np.float32), rate)
    return root


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    src = _write_corpus(tmp_path / "msp")
    monkeypatch.setenv("MSPPODCAST", str(src))
    monkeypatch.setenv("MSPPODCAST_EVAL_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def _manifest(out: Path, split: str) -> list[list[str]]:
    path = out / "manifest" / f"{split}.tsv"
    return [line.rstrip("\n").split("\t") for line in path.open()]


def test_build_keeps_seven_classes_of_test_sets(corpus):
    b = builder.MSPPodcastEvalBuilder()
    assert b.is_source_prepared()
    assert not b.is_built(recipe_dir=corpus)
    b.build(recipe_dir=corpus)
    assert b.is_built(recipe_dir=corpus)
    out = corpus / "out"
    test1 = _manifest(out, "test1")
    test2 = _manifest(out, "test2")
    assert [(r[0], r[2]) for r in test1] == [
        ("msppodcast-MSP-PODCAST_0001_0001", "angry"),
        ("msppodcast-MSP-PODCAST_0001_0002", "neutral"),
    ]
    assert [(r[0], r[2]) for r in test2] == [
        ("msppodcast-MSP-PODCAST_0002_0001", "fear"),
        ("msppodcast-MSP-PODCAST_0002_0002", "surprise"),
    ]
    assert len(list((out / "wav").glob("*.wav"))) == 4


def test_build_resamples_to_16k(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    src = _write_corpus(tmp_path / "msp", rate=44100)
    monkeypatch.setenv("MSPPODCAST", str(src))
    monkeypatch.setenv("MSPPODCAST_EVAL_OUTPUT", str(tmp_path / "out"))
    builder.MSPPodcastEvalBuilder().build(recipe_dir=tmp_path)
    wav = _manifest(tmp_path / "out", "test1")[0][1]
    info = sf.info(wav)
    assert (info.samplerate, info.channels) == (16000, 1)


def test_build_writes_token_list_in_model_order(corpus):
    builder.MSPPodcastEvalBuilder().build(recipe_dir=corpus)
    tokens = (corpus / "out" / "token_list").read_text().split()
    assert tokens == CLASSES + ["<unk>"]


def test_read_entries_rejects_unknown_code(tmp_path):
    src = _write_corpus(tmp_path / "msp", rows=[("MSP-PODCAST_9_9.wav", "Z", "Test1")])
    with pytest.raises(ValueError, match="Unknown emotion code"):
        builder.read_entries(src)


def test_read_entries_allows_one_missing_audio(tmp_path):
    src = _write_corpus(tmp_path / "msp", skip_audio={"MSP-PODCAST_0001_0001.wav"})
    entries = builder.read_entries(src)
    assert [e["label"] for e in entries] == ["neutral", "fear", "surprise"]
    src2 = _write_corpus(
        tmp_path / "msp2",
        skip_audio={"MSP-PODCAST_0001_0001.wav", "MSP-PODCAST_0001_0002.wav"},
    )
    with pytest.raises(FileNotFoundError, match="absent"):
        builder.read_entries(src2)


def test_source_not_found_message(tmp_path, monkeypatch):
    monkeypatch.setenv("MSPPODCAST", str(tmp_path / "nowhere"))
    assert not builder.MSPPodcastEvalBuilder().is_source_prepared()
    with pytest.raises(FileNotFoundError, match=r"\$MSPPODCAST"):
        builder.resolve_source_root()


def test_dataset_reads_manifest(corpus):
    builder.MSPPodcastEvalBuilder().build(recipe_dir=corpus)
    ds = MSPPodcastEvalDataset("test2", recipe_dir=corpus)
    assert len(ds) == 2
    item = ds[0]
    assert item["label"] == "fear"
    assert item["speech"].dtype == np.float32
    assert item["speech"].shape == (16000,)


def test_dataset_rejects_unknown_split(corpus):
    with pytest.raises(ValueError, match="Unknown split"):
        MSPPodcastEvalDataset("train", recipe_dir=corpus)
