"""Tests for the OpenBMI SingLEM recipe: preprocessing, windows, blob, dataset."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from egs3.openbmi.eegcls.dataset.source import make_source_relpath  # noqa: E402
from egs3.openbmi.singlem.dataset import Dataset, DatasetBuilder  # noqa: E402
from egs3.openbmi.singlem.dataset.builder import (  # noqa: E402
    compute_window_len,
    cut_clean_windows,
    load_config,
    make_window_id,
    parse_relpath,
    preprocess_signal,
    read_file_windows,
)

_CFG = load_config()["builder"]
_RATE = 1000
_CHANNELS = 2


def _write_task_file(path: Path, task: str, seconds: float, seed: int) -> None:
    """Write a `.mat` file holding the fields the builder reads."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    chan = np.empty((1, _CHANNELS), dtype=object)
    for i in range(_CHANNELS):
        chan[0, i] = f"C{i}"
    rest = rng.normal(scale=10.0, size=(int(20 * _RATE), _CHANNELS))
    structs = {}
    for phase in ("train", "test"):
        structs[f"EEG_{task}_{phase}"] = {
            "x": rng.normal(scale=10.0, size=(int(seconds * _RATE), _CHANNELS)),
            # The same resting period in both phases: read once.
            "pre_rest": rest,
            "post_rest": rest[::-1].copy(),
            "chan": chan,
            "fs": np.array([[_RATE]]),
        }
    savemat(str(path), structs)


def test_window_is_sixteen_tokens():
    assert compute_window_len(_CFG) == 15 * 96 + 128 == 1568


def test_cut_clean_windows_never_crosses_a_rejected_sample():
    channel = np.zeros(20)
    channel[7] = 150.0
    starts = [start for start, _ in cut_clean_windows(channel, 100.0, 3)]
    assert starts == [0, 3, 8, 11, 14, 17]
    for start in starts:
        assert not start <= 7 < start + 3


def test_preprocess_keeps_alpha_and_removes_mains():
    seconds = 60
    t = np.arange(seconds * _RATE) / _RATE
    alpha = 20.0 * np.sin(2 * np.pi * 10 * t)
    mains = 20.0 * np.sin(2 * np.pi * 60 * t)
    out = preprocess_signal(np.stack([alpha, mains], axis=1), _RATE, _CFG)
    assert out.shape == (seconds * 128, 2)
    # Amplitude at 10 Hz and 60 Hz, away from the edges (1 Hz bins).
    middle = out[10 * 128 : 50 * 128]
    amplitude = 2 * np.abs(np.fft.rfft(middle, axis=0)) / len(middle)
    freqs = np.fft.rfftfreq(len(middle), d=1 / 128)
    assert amplitude[freqs == 10.0, 0][0] == pytest.approx(20.0, rel=0.05)
    assert amplitude[freqs == 60.0, 1][0] < 0.2


def test_ids_and_paths():
    assert parse_relpath(make_source_relpath(7, 2, "_EEG_SSVEP.mat")) == (
        7,
        2,
        "SSVEP",
    )
    assert make_window_id(7, 2, "MI", "test", "x", 5, 12544) == (
        "s07_sess2_MI_test_x_ch05_0012544"
    )


def test_read_file_windows_scales_and_skips_repeated_rest(tmp_path):
    path = tmp_path / make_source_relpath(1, 1, "_EEG_MI.mat")
    _write_task_file(path, "MI", seconds=30, seed=0)
    result = read_file_windows((str(path), _CFG))
    window = compute_window_len(_CFG)
    # pre_rest and post_rest of the test phase repeat the train phase's.
    assert result["skipped_parts"] == 2
    assert result["channels"] == ["C0", "C1"]
    assert all(
        w.shape == (window,) and w.dtype == np.float32 for w in result["windows"]
    )
    # 1e-2 scaling after rejecting > 100 uV keeps every value within [-1, 1].
    assert max(np.abs(w).max() for w in result["windows"]) <= 1.0
    assert len({row["id"] for row in result["rows"]}) == len(result["rows"])
    assert {row["part"] for row in result["rows"]} == {"x", "pre_rest", "post_rest"}


def test_build_writes_a_blob_the_dataset_reads(tmp_path, monkeypatch):
    archives = tmp_path / "corpus" / "ARCHIVES"
    output = tmp_path / "out"
    for task in ("MI", "ERP", "SSVEP"):
        for session in (1, 2):
            _write_task_file(
                archives / make_source_relpath(1, session, f"_EEG_{task}.mat"),
                task,
                seconds=15,
                seed=session,
            )
    monkeypatch.setenv("OPENBMI", str(tmp_path / "corpus"))
    monkeypatch.setenv("OPENBMI_OUTPUT", str(output))

    builder = DatasetBuilder()
    assert not builder.is_built(recipe_dir=tmp_path)
    builder.build(recipe_dir=tmp_path, num_workers=1, subjects=[1])
    assert builder.is_built(recipe_dir=tmp_path)

    # Subject 1 is a training subject.
    train = Dataset(split="train", recipe_dir=tmp_path)
    assert len(train) > 0
    item = train[0]
    assert item["eeg"].shape == (compute_window_len(_CFG),)
    assert item["eeg"].dtype == np.float32
    assert np.abs(item["eeg"]).max() <= 1.0
    with pytest.raises(ValueError, match="no window"):
        Dataset(split="valid", recipe_dir=tmp_path)

    # The blob holds the scaled signal itself, to 16-bit precision.
    rows = read_file_windows(
        (str(archives / make_source_relpath(1, 1, "_EEG_ERP.mat")), _CFG)
    )
    first = sorted(zip((r["id"] for r in rows["rows"]), rows["windows"]))[0]
    ids = [
        line.split("\t")[0]
        for line in (output / "manifest/singlem/train.tsv").read_text().splitlines()
    ]
    np.testing.assert_allclose(train[ids.index(first[0])]["eeg"], first[1], atol=1e-4)


def test_unknown_split_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBMI_OUTPUT", str(tmp_path))
    with pytest.raises(ValueError, match="Unknown split"):
        Dataset(split="test")
