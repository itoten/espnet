"""Tests for the dataset builder and dataset of the OpenBMI eegcls recipe."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

pytest.importorskip("omniio")
pytest.importorskip("duckdb")

from egs3.openbmi.eegcls.dataset import builder as builder_module  # noqa: E402
from egs3.openbmi.eegcls.dataset.builder import (  # noqa: E402
    DOWNLOADS_COLUMNS,
    OpenBMIBuilder,
    SourceFile,
    check_provenance,
    compute_peak,
    fetch_into_archives,
    make_url,
    read_downloads_record,
    read_file_list,
    read_trials,
    source_relpath,
    write_downloads_record,
)
from egs3.openbmi.eegcls.dataset.dataset import OpenBMIDataset  # noqa: E402

_NUM_CHANNELS = 3
_NUM_TRIALS = 2
_RATE = 1000


def _write_mat(path: Path, seed: int) -> None:
    """Write a small `.mat` file shaped like an OpenBMI motor-imagery file."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = np.empty((2, 2), dtype=object)
    classes[0, 0], classes[0, 1] = "1", "right"
    classes[1, 0], classes[1, 1] = "2", "left"
    chan = np.empty((1, _NUM_CHANNELS), dtype=object)
    for i in range(_NUM_CHANNELS):
        chan[0, i] = f"C{i}"
    structs = {}
    for phase in ("train", "test"):
        structs[f"EEG_MI_{phase}"] = {
            # (time, trials, channels) in microvolts
            "smt": rng.normal(scale=50.0, size=(400, _NUM_TRIALS, _NUM_CHANNELS)),
            "y_dec": np.array([[1, 2]]),
            "class": classes,
            "chan": chan,
            "fs": np.array([[_RATE]]),
        }
    savemat(str(path), structs)


def _write_sheet(directory: Path, verdict: str) -> None:
    """Write a provenance sheet covering the record's download prefix."""
    directory.mkdir(parents=True, exist_ok=True)
    sheet = {
        "keys": ["prefix:" + make_url("")],
        "file_urls": [],
        "verdict": verdict,
    }
    (directory / "openbmi.json").write_text(json.dumps(sheet))


def test_read_file_list_holds_every_motor_imagery_file():
    files = read_file_list()
    relpaths = {f.relpath for f in files}
    assert len(files) == 109
    assert "readme.txt" in relpaths
    assert source_relpath(54, 2) in relpaths


def test_check_provenance_allows_a_covered_download(tmp_path):
    _write_sheet(tmp_path, "ALLOW")
    check_provenance(tmp_path, [make_url(source_relpath(1, 1))])


@pytest.mark.parametrize("verdict", ["", "UNCLEAR", "EXCLUDE"])
def test_check_provenance_refuses_without_a_download_verdict(tmp_path, verdict):
    _write_sheet(tmp_path, verdict)
    with pytest.raises(PermissionError, match="downloading needs"):
        check_provenance(tmp_path, [make_url(source_relpath(1, 1))])


def test_check_provenance_refuses_an_uncovered_url(tmp_path):
    _write_sheet(tmp_path, "ALLOW")
    with pytest.raises(PermissionError, match="No provenance sheet"):
        check_provenance(tmp_path, ["https://example.org/other.mat"])


def test_downloads_record_round_trips(tmp_path):
    row = {key: "x" for key in DOWNLOADS_COLUMNS}
    row["name"] = "readme.txt"
    write_downloads_record(tmp_path, {"readme.txt": row})
    header = (tmp_path / "DOWNLOADS.tsv").read_text().splitlines()[0]
    assert header.split("\t") == list(DOWNLOADS_COLUMNS)
    assert read_downloads_record(tmp_path) == {"readme.txt": row}


def test_downloads_record_with_other_columns_is_rejected(tmp_path):
    (tmp_path / "DOWNLOADS.tsv").write_text("name\turl\nreadme.txt\thttp://x\n")
    with pytest.raises(ValueError, match="expected"):
        read_downloads_record(tmp_path)


def test_read_trials_decimates_and_reads_labels(tmp_path):
    mat_path = tmp_path / "a.mat"
    _write_mat(mat_path, seed=0)
    trials, labels, channels, rate = read_trials(mat_path, "train")
    assert trials.shape == (_NUM_TRIALS, 100, _NUM_CHANNELS)
    assert trials.dtype == np.float32
    assert labels == ["right", "left"]
    assert channels == ["C0", "C1", "C2"]
    assert rate == 250


def test_compute_peak_never_returns_zero():
    assert compute_peak(np.array([[-3.0, 2.0]])) == 3.0
    assert compute_peak(np.zeros((4, 2))) == 1.0


def test_fetch_into_archives_copies_checks_and_cleans_up(tmp_path, monkeypatch):
    def fake_download(url, dst_path, logger=None):
        _write_mat(Path(dst_path), seed=1)

    monkeypatch.setattr(builder_module, "download_url", fake_download)
    source = SourceFile(source_relpath(1, 1), 1)
    archives, download = tmp_path / "ARCHIVES", tmp_path / "download"
    checksum = fetch_into_archives(source, archives, download)
    assert checksum.startswith("md5:")
    assert (archives / source.relpath).is_file()
    assert not list(download.rglob("*.mat*"))
    assert not list(archives.rglob("*.part"))


def test_fetch_into_archives_rejects_an_unreadable_file(tmp_path, monkeypatch):
    def fake_download(url, dst_path, logger=None):
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        savemat(str(dst_path), {"other": np.zeros(2)})

    monkeypatch.setattr(builder_module, "download_url", fake_download)
    source = SourceFile(source_relpath(1, 1), 1)
    with pytest.raises(ValueError, match="lacks"):
        fetch_into_archives(source, tmp_path / "ARCHIVES", tmp_path / "download")
    assert not list((tmp_path / "download").rglob("*.mat*"))


def test_prepare_source_without_provenance_downloads_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(builder_module, "download_url", pytest.fail)
    recipe = tmp_path / "recipe"
    (recipe / "provenance").mkdir(parents=True)
    with pytest.raises(PermissionError):
        OpenBMIBuilder().prepare_source(recipe, source_dir=tmp_path / "openbmi")
    assert not (tmp_path / "openbmi" / "ARCHIVES").exists()


def test_build_writes_a_blob_the_dataset_reads_back(tmp_path, monkeypatch):
    corpus, output = tmp_path / "openbmi", tmp_path / "out"
    for subject in (1, 2):
        for session in (1, 2):
            _write_mat(
                corpus / "ARCHIVES" / source_relpath(subject, session),
                seed=subject * 10 + session,
            )
    monkeypatch.setattr(builder_module, "_NUM_SUBJECTS", 2)
    monkeypatch.setitem(builder_module._CFG, "test_subjects", [2])
    monkeypatch.setitem(builder_module._CFG, "valid_subjects", [])
    monkeypatch.setenv("OPENBMI_OUTPUT", str(output))

    builder = OpenBMIBuilder()
    assert not builder.is_built(tmp_path)
    builder.build(tmp_path, source_dir=corpus)
    assert builder.is_built(tmp_path)
    assert not list(output.rglob("*.npy"))

    dataset = OpenBMIDataset(split="test", recipe_dir=tmp_path)
    assert len(dataset) == 2 * 2 * _NUM_TRIALS
    item = dataset[0]
    assert sorted(item) == ["eeg", "label"]
    assert item["eeg"].shape == (100, _NUM_CHANNELS)

    # The first sorted id is s02_sess1_test_000: compare with the source.
    expected, labels, _, _ = read_trials(
        corpus / "ARCHIVES" / source_relpath(2, 1), "test"
    )
    np.testing.assert_allclose(item["eeg"], expected[0], rtol=1e-5, atol=1e-6)
    assert item["label"] == labels[0]


def test_dataset_without_manifest_points_to_create_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBMI_OUTPUT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="create_dataset"):
        OpenBMIDataset(split="train")


def test_dataset_rejects_an_unknown_split():
    with pytest.raises(ValueError, match="Unknown split"):
        OpenBMIDataset(split="dev")
