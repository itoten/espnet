"""Tests for the shared SingLEM preprocessing and the BIDS builder and dataset."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mne")
pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from espnet3.systems.singlem.src.bids import (
    BidsSingLEMBuilder,  # noqa: E402
    BidsSingLEMDataset,
    extract_sequences,
    find_flat_runs,
    pick_valid_persons,
    select_channels,
)
from espnet3.systems.singlem.src.preprocess import (  # noqa: E402
    DEFAULT_SETTINGS,
    preprocess_signal,
    sequence_samples,
)

RATE = 500
CFG = {
    "corpus": "toy",
    "openneuro_id": "ds000000",
    "source_env_var": "TOY",
    "output_env_var": "TOY_OUTPUT",
    "file_glob": "sub-*/eeg/*_eeg.vhdr",
    "line_freq_hz": 50.0,
    "build_workers": 1,
}


def write_brainvision(stem: Path, signal: np.ndarray, names, types=None) -> None:
    """Write ``(channels, time)`` microvolts as BrainVision, plus channels.tsv."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    base = stem.name + "_eeg"
    channels = "\n".join(f"Ch{i + 1}={n},,1,uV" for i, n in enumerate(names))
    (stem.parent / f"{base}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n\n[Common Infos]\n"
        f"Codepage=UTF-8\nDataFile={base}.eeg\nMarkerFile={base}.vmrk\n"
        "DataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(names)}\nSamplingInterval={1e6 / RATE:g}\n\n"
        f"[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n[Channel Infos]\n{channels}\n"
    )
    (stem.parent / f"{base}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\n"
        f"Codepage=UTF-8\nDataFile={base}.eeg\n\n[Marker Infos]\n"
    )
    signal.T.astype("<f4").tofile(stem.parent / f"{base}.eeg")
    rows = [f"{n}\t{t}\tuV" for n, t in zip(names, types or ["EEG"] * len(names))]
    (stem.parent / f"{stem.name}_channels.tsv").write_text(
        "\n".join(["name\ttype\tunits", *rows]) + "\n"
    )


def noise(channels: int, seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=10.0, size=(channels, int(seconds * RATE)))


def test_preprocess_passes_the_band_without_delay_and_removes_the_rest():
    t = np.arange(60 * RATE) / RATE
    waves = {f: 20.0 * np.sin(2 * np.pi * f * t) for f in (2, 10, 40, 50, 100)}
    drift = 20.0 * np.sin(2 * np.pi * 0.05 * t)
    out = preprocess_signal(np.stack([*waves.values(), drift]), RATE, 50.0)
    assert out.shape == (6, 60 * 128)
    middle = slice(15 * 128, 45 * 128)
    grid = np.arange(60 * 128) / 128
    for row, f in enumerate((2, 10, 40)):
        # Zero phase: the wave comes back where it was.
        np.testing.assert_allclose(
            out[row, middle], 20.0 * np.sin(2 * np.pi * f * grid[middle]), atol=0.6
        )
    assert np.abs(out[3:, middle]).max() < 0.6


def test_preprocess_rejects_bad_input():
    with pytest.raises(ValueError, match="finite"):
        preprocess_signal(np.array([[0.0, np.nan] * 2000]), RATE, 50.0)
    with pytest.raises(ValueError, match="whole number"):
        preprocess_signal(np.zeros((1, 4000)), 250.5, 50.0)


def test_select_channels():
    table = [{"name": "CPz", "type": "EEG"}, {"name": "EOG", "type": "EOG"}]
    assert select_channels(["EOG", "Cpz"], table, []) == [1]
    assert select_channels(["EOG", "Cpz"], table, ["EOG"]) == [0]
    with pytest.raises(ValueError, match="not among"):
        select_channels(["EOG"], table, [])


def test_find_flat_runs_at_the_edges():
    x = np.array([5, 5, 5, 1, 2, 7, 7, 7, 7])
    assert find_flat_runs(x, 3) == [(0, 3), (5, 9)]
    assert find_flat_runs(np.arange(5), 2) == []


def test_extract_takes_only_eeg_and_skips_flat_and_loud_parts(tmp_path):
    signal = noise(3, 60)
    signal[0, 20 * RATE : 40 * RATE] = 7.0  # device off
    signal[2] = 0.0  # never connected
    names = ["Cz", "EOG", "Pz"]
    write_brainvision(tmp_path / "sub-01_task-a", signal, names, ["EEG", "EOG", "EEG"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    result = extract_sequences((path, "sub-01", CFG))
    assert {row[3] for row in result["rows"]} == {"Cz"}
    for values, row in zip(result["sequences"], result["rows"]):
        assert values.dtype == np.float32 and np.abs(values).max() <= 1.0
        assert len(values) == sequence_samples(row[5], DEFAULT_SETTINGS)
        start, end = row[4], row[4] + len(values)
        assert end <= 20 * 128 or start >= 40 * 128
    assert result["flat"] == pytest.approx((20 + 60) * 128, abs=3)


def test_channel_groups_pick_the_one_a_recording_holds(tmp_path):
    write_brainvision(tmp_path / "sub-01_task-a", noise(3, 20), ["P1", "P2", "EMG"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    cfg = {**CFG, "channel_groups": [["H1", "H2"], ["P1", "P2", "P3"]]}
    rows = extract_sequences((path, "sub-01", cfg))["rows"]
    assert {row[3] for row in rows} == {"P1", "P2"}
    with pytest.raises(ValueError, match="0 channel groups"):
        extract_sequences((path, "sub-01", {**cfg, "channel_groups": [["H1"]]}))


def test_build_splits_by_person_and_the_dataset_reads_it(tmp_path, monkeypatch):
    archives = tmp_path / "corpus" / "ARCHIVES"
    # 13 people; person 10 (sorted) is held out and has two participant ids.
    persons = [f"{i:02d}" for i in range(13)] + ["10"]
    for i, _ in enumerate(persons):
        write_brainvision(
            archives / f"sub-{i:02d}/eeg/sub-{i:02d}_task-a", noise(4, 60, i), "ABCD"
        )
    lines = [f"sub-{i:02d}\t{p}" for i, p in enumerate(persons)]
    (archives / "participants.tsv").write_text(
        "\n".join(["participant_id\tpid", *lines]) + "\n"
    )

    class Builder(BidsSingLEMBuilder):
        cfg = {**CFG, "person_column": "pid"}
        recipe_root = tmp_path / "recipe"

    class Data(BidsSingLEMDataset):
        cfg = Builder.cfg
        recipe_root = Builder.recipe_root

    builder = Builder()
    monkeypatch.delenv("TOY", raising=False)
    monkeypatch.delenv("TOY_OUTPUT", raising=False)
    assert not builder.is_source_prepared()
    with pytest.raises(FileNotFoundError, match="ds000000"):
        builder.prepare_source()
    monkeypatch.setenv("TOY", str(tmp_path / "corpus"))
    assert builder.is_source_prepared() and not builder.is_built()
    with pytest.raises(FileNotFoundError, match="create_dataset"):
        Data(split="train")
    builder.build(recipe_dir="/elsewhere")
    assert builder.is_built()

    root = tmp_path / "recipe/data/manifest/singlem"
    split = {
        s: {line.split("\t")[1] for line in (root / f"{s}.tsv").open()}
        for s in ("train", "valid")
    }
    assert split["valid"] == {"pid-10"}
    assert len(split["train"]) == 12 and "pid-10" not in split["train"]

    train = Data(split="train")
    lengths = train.get_item_lengths()
    item = train[0]["eeg"]
    assert item.dtype == np.float32
    assert item.shape == (sequence_samples(int(lengths[0]), DEFAULT_SETTINGS),)
    first = sorted(
        zip(
            *[
                extract_sequences((str(builder.list_recordings()[0]), "", CFG))[k]
                for k in ("rows", "sequences")
            ]
        ),
        key=lambda pair: pair[0][0],
    )[0]
    np.testing.assert_allclose(item, first[1], atol=1e-4)
    with pytest.raises(ValueError, match="Unknown split"):
        Data(split="test")


def test_pick_valid_persons_ignores_repeats():
    people = [f"{i:03d}" for i in range(60)]
    assert pick_valid_persons(people * 2) == {"010", "030", "050"}
