"""Tests for the shared SingLEM preprocessing and the BIDS builder and dataset."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mne")
pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from espnet3.systems.singlem.src import bids  # noqa: E402, I001
from espnet3.systems.singlem.src.bids import (  # noqa: E402
    BidsSingLEMBuilder,
    BidsSingLEMDataset,
    extract_pieces,
    find_flat_runs,
    pick_valid_persons,
    select_channels,
)
from espnet3.systems.singlem.src.preprocess import (  # noqa: E402
    DEFAULT_SETTINGS,
    cut_clean_pieces,
    draw_sequence,
    preprocess_signal,
    scale_piece,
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


def test_extract_takes_only_eeg_and_skips_flat_and_loud_parts(tmp_path, monkeypatch):
    signal = noise(3, 60)
    signal[0, 20 * RATE : 40 * RATE] = 7.0  # device off
    signal[2] = 0.0  # never connected
    names = ["Cz", "EOG", "Pz"]
    write_brainvision(tmp_path / "sub-01_task-a", signal, names, ["EEG", "EOG", "EEG"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    result = extract_pieces((path, "sub-01_task-a", "sub-01", CFG))
    assert {row[3] for row in result["rows"]} == {"Cz"}
    for values, row in zip(result["pieces"], result["rows"]):
        assert values.dtype == np.float32 and np.abs(values).max() <= 1.0
        assert len(values) >= sequence_samples(row[5], DEFAULT_SETTINGS)
        start, end = row[4], row[4] + len(values)
        assert end <= 20 * 128 or start >= 40 * 128
    assert result["flat"] == pytest.approx((20 + 60) * 128, abs=3)

    # A long recording is preprocessed a few channels at a time.
    monkeypatch.setattr(bids, "VALUES_AT_ONCE", 1)
    again = extract_pieces((path, "sub-01_task-a", "sub-01", CFG))
    assert again["rows"] == result["rows"]
    assert again["samples"] == result["samples"] and again["kept"] == result["kept"]
    for one, other in zip(again["pieces"], result["pieces"]):
        np.testing.assert_allclose(one, other, atol=1e-6)


def test_no_piece_crosses_a_break(tmp_path, monkeypatch):
    signal = noise(1, 60)
    signal[0, 30 * RATE :] += 5000.0  # the offset changes at the break
    write_brainvision(tmp_path / "sub-01_task-a", signal, ["Cz"])
    path = tmp_path / "sub-01_task-a_eeg.vhdr"
    import mne

    raw = bids.read_recording(path)
    raw.set_annotations(mne.Annotations([0.0, 30.0], 0.0, ["boundary", "boundary"]))
    assert bids.find_boundaries(raw) == [30 * RATE]
    monkeypatch.setattr(bids, "read_recording", lambda _: raw)
    result = extract_pieces((str(path), "sub-01_task-a", "sub-01", CFG))
    assert result["boundaries"] == 1
    spans = [
        (row[4], row[4] + len(values))
        for row, values in zip(result["rows"], result["pieces"])
    ]
    assert all(end <= 30 * 128 or start > 30 * 128 for start, end in spans)
    # Filtered separately, the jump costs nothing on either side of it.
    assert result["kept"] > 0.99 * result["samples"]


def test_the_filling_of_the_last_second_does_not_leak(tmp_path):
    signal = noise(1, 30)
    signal[0, -200:] = -12000.0
    write_brainvision(tmp_path / "sub-01_task-a", signal, ["Cz"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    result = extract_pieces((path, "sub-01_task-a", "sub-01", CFG))
    last = result["rows"][-1][4] + len(result["pieces"][-1])
    assert last == pytest.approx((30 - 200 / RATE) * 128, abs=2)
    loud = max(np.abs(values).max() for values in result["pieces"])
    assert loud < 0.5


def test_trim_end_seconds_counts_from_the_filling(tmp_path):
    signal = noise(1, 30)
    signal[0, -200:] = -12000.0
    write_brainvision(tmp_path / "sub-01_task-a", signal, ["Cz"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    cfg = {**CFG, "trim_end_seconds": 5.0}
    result = extract_pieces((path, "sub-01_task-a", "sub-01", cfg))
    last = result["rows"][-1][4] + len(result["pieces"][-1])
    assert last == pytest.approx((25 - 200 / RATE) * 128, abs=2)


def test_a_channel_to_leave_out_must_exist(tmp_path):
    write_brainvision(tmp_path / "sub-01_task-a", noise(2, 5), ["Cz", "ECG1"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    cfg = {**CFG, "exclude_channels": ["ECG"]}
    with pytest.raises(ValueError, match="ecg"):
        extract_pieces((path, "sub-01_task-a", "sub-01", cfg))


def test_channel_groups_pick_the_one_a_recording_holds(tmp_path):
    write_brainvision(tmp_path / "sub-01_task-a", noise(3, 20), ["P1", "P2", "EMG"])
    path = str(tmp_path / "sub-01_task-a_eeg.vhdr")
    cfg = {**CFG, "channel_groups": [["H1", "H2"], ["P1", "P2", "P3"]]}
    rows = extract_pieces((path, "sub-01_task-a", "sub-01", cfg))["rows"]
    assert {row[3] for row in rows} == {"P1", "P2"}
    with pytest.raises(ValueError, match="0 channel groups"):
        cfg = {**cfg, "channel_groups": [["H1"]]}
        extract_pieces((path, "sub-01_task-a", "sub-01", cfg))


def test_dataset_that_does_not_follow_bids_names(tmp_path, monkeypatch):
    # sub-1/ses-1/Rest.vhdr: no `_eeg`, no channels.tsv, no participants.tsv.
    root = tmp_path / "extracted"
    for i in range(12):
        folder = root / f"sub-{i:02d}/ses-1"
        write_brainvision(folder / "x", noise(3, 20, i), ["Cz", "ECG", "Pz"])
        (folder / "x_channels.tsv").unlink()
        (folder / "x_eeg.vhdr").rename(folder / "Rest.vhdr")

    class Builder(BidsSingLEMBuilder):
        cfg = {
            **{k: v for k, v in CFG.items() if k != "openneuro_id"},
            "source_url": "https://example.org/toy",
            "source_subdir": "extracted",
            "file_glob": "sub-*/ses-*/*.vhdr",
            "exclude_channels": ["ecg"],
        }
        recipe_root = tmp_path / "recipe"

    monkeypatch.delenv("TOY_OUTPUT", raising=False)
    monkeypatch.setenv("TOY", str(tmp_path))
    builder = Builder()
    with pytest.raises(FileNotFoundError, match="example.org/toy"):
        builder.prepare_source()
    assert builder.is_source_prepared()
    builder.build()
    manifest = tmp_path / "recipe/data/manifest/singlem"
    train = [line.split("\t") for line in (manifest / "train.tsv").open()]
    assert {row[0].split("_")[3] for row in train} == {"Cz", "Pz"}
    assert {row[0].rsplit("_", 2)[0] for row in train} >= {"sub-00_ses-1_Rest"}
    valid = [line.split("\t") for line in (manifest / "valid.tsv").open()]
    assert {row[1] for row in valid} == {"sub-10"}
    assert len({row[1] for row in train}) == 11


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
    path = str(builder.list_recordings()[0])
    first = sorted(
        zip(
            *[
                extract_pieces((path, "sub-00_task-a", "", CFG))[k]
                for k in ("rows", "pieces")
            ]
        ),
        key=lambda pair: pair[0][0],
    )[0]
    # The item is some stretch of the stored piece, a new one each time.
    starts = set()
    for _ in range(20):
        item = train[0]["eeg"]
        errors = [
            np.abs(first[1][k : k + len(item)] - item).max()
            for k in range(len(first[1]) - len(item) + 1)
        ]
        assert min(errors) < 1e-4
        starts.add(int(np.argmin(errors)))
    assert len(starts) > 5
    valid = Data(split="valid")
    np.testing.assert_array_equal(valid[0]["eeg"], valid[0]["eeg"])
    with pytest.raises(ValueError, match="Unknown split"):
        Data(split="test")


def test_pick_valid_persons_ignores_repeats():
    people = [f"{i:03d}" for i in range(60)]
    assert pick_valid_persons(people * 2) == {"010", "030", "050"}


def test_pieces_cover_every_start_of_a_segment_once():
    cfg = {**DEFAULT_SETTINGS}
    channel = np.arange(40000) % 90 * 1.0
    channel[[9000, 9100, 9500]] = 500.0
    starts, segments = [], [(0, 9000), (9101, 9500), (9501, 40000)]
    for start, n_tokens, values in cut_clean_pieces(channel, cfg):
        span = sequence_samples(n_tokens, cfg)
        np.testing.assert_array_equal(values, channel[start : start + len(values)])
        starts += [(start + k, n_tokens) for k in range(len(values) - span + 1)]
    expected = []
    for (first, last), n_tokens in zip(segments, (16, 3, 16)):
        span = sequence_samples(n_tokens, cfg)
        expected += [(k, n_tokens) for k in range(first, last - span + 1)]
    # 9001-9099 is shorter than two tokens.
    assert starts == expected


def test_draw_sequence_reaches_both_ends():
    piece = np.arange(1568 + 3)
    drawn = {int(draw_sequence(piece, 16, random=True)[0]) for _ in range(200)}
    assert drawn == {0, 1, 2, 3}
    assert draw_sequence(piece, 16, random=False)[0] == 0


@pytest.mark.parametrize("marker", [b"wvpk", b"OggS"])
def test_scale_piece_avoids_the_markers_of_other_formats(marker, tmp_path):
    from espnet3.components.data.omniio_dataset import OmniIODataset, dump_blob

    piece = np.zeros(400)
    piece[:2] = np.frombuffer(marker, dtype="<i2") / 32768.0 * 100.0
    dump_blob(
        tmp_path / "blob",
        "audio",
        [(scale_piece(piece).reshape(-1, 1), 128)],
        ["a"],
        target_format="wav",
        target_bit_depth=16,
    )
    data = OmniIODataset(
        query="SELECT id, path AS eeg_path, start_byte AS eeg_start, "
        "end_byte - start_byte AS eeg_size FROM read_parquet('blob/metadata.parquet')",
        fields={"eeg": "audio"},
        dump_root=tmp_path,
    )
    stored = np.asarray(data[0]["eeg"]).reshape(-1)
    np.testing.assert_allclose(stored, piece * 0.01, atol=3e-4)
