import io
import tarfile
import wave
import zipfile

import pytest

from egs3.msppodcast.cls.dataset import builder

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                    | Description                         |
# |----------------------------------------------|-------------------------------------|
# | test_build_writes_only_the_chosen_splits     | Test1 only, read from the archives  |
# | test_is_built_checks_only_the_chosen_splits  | is_built follows `splits`           |
# | test_rejects_unknown_split                   | A split the recipe does not write   |
# | test_resample_needs_ffmpeg                   | 44.1 kHz audio without ffmpeg       |
# | test_build_stops_when_much_audio_is_missing  | More absent than max_missing_audio  |
# | test_missing_release_names_both_archives     | No release under $MSPPODCAST        |

LABELS_CSV = (
    "FileName,EmoClass,EmoAct,EmoVal,EmoDom,SpkrID,Gender,Split_Set\n"
    "MSP-PODCAST_0001_0001.wav,H,4,5,4,1,Male,Test1\n"
    "MSP-PODCAST_0001_0002.wav,X,4,4,4,1,Male,Test1\n"
    "MSP-PODCAST_0001_0003.wav,S,2,2,2,2,Female,Test2\n"
    "MSP-PODCAST_0001_0004.wav,N,3,4,3,3,Female,Train\n"
)


def _wav(rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * rate)
    return buffer.getvalue()


def _release(root, audio):
    root.mkdir()
    with zipfile.ZipFile(root / "Labels.zip", "w") as archive:
        archive.writestr("Labels/labels_consensus.csv", LABELS_CSV)
    with tarfile.open(root / "Audios.tar.gz", "w:gz") as archive:
        for name, data in audio.items():
            info = tarfile.TarInfo(f"Audios/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return root


@pytest.fixture
def release(tmp_path, monkeypatch):
    audio = {f"MSP-PODCAST_0001_000{i}.wav": _wav(16000) for i in range(1, 5)}
    root = _release(tmp_path / "release", audio)
    monkeypatch.setenv("MSPPODCAST", str(root))
    monkeypatch.setenv("MSPPODCAST_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def test_build_writes_only_the_chosen_splits(release):
    builder.MSPPodcastBuilder().build(recipe_dir=release, splits=["test"])

    out = release / "out"
    lines = (out / "manifest/test.tsv").read_text().splitlines()
    utt_id, wav, label = lines[0].split("\t")
    assert len(lines) == 1  # the X row is dropped
    assert (utt_id, label) == ("msppodcast-MSP-PODCAST_0001_0001", "happy")
    assert open(wav, "rb").read() == _wav(16000)
    assert not (out / "manifest/test2.tsv").exists()
    assert sorted(p.name for p in (out / "wav").iterdir()) == [
        "msppodcast-MSP-PODCAST_0001_0001.wav"
    ]


def test_is_built_checks_only_the_chosen_splits(release):
    msp = builder.MSPPodcastBuilder()
    msp.build(recipe_dir=release, splits=["test", "test2"])
    assert msp.is_built(recipe_dir=release, splits=["test", "test2"])
    assert not msp.is_built(recipe_dir=release)


def test_rejects_unknown_split(release):
    with pytest.raises(ValueError, match="Unknown split"):
        builder.MSPPodcastBuilder().build(recipe_dir=release, splits=["test3"])


def test_resample_needs_ffmpeg(tmp_path, monkeypatch):
    audio = {"MSP-PODCAST_0001_0001.wav": _wav(44100)}
    root = _release(tmp_path / "release", audio)
    monkeypatch.setenv("MSPPODCAST", str(root))
    monkeypatch.setenv("MSPPODCAST_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(builder.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        builder.MSPPodcastBuilder().build(recipe_dir=tmp_path, splits=["test"])


def test_build_stops_when_much_audio_is_missing(tmp_path, monkeypatch):
    root = _release(tmp_path / "release", {})
    monkeypatch.setenv("MSPPODCAST", str(root))
    monkeypatch.setenv("MSPPODCAST_OUTPUT", str(tmp_path / "out"))
    with pytest.raises(FileNotFoundError, match="max_missing_audio"):
        builder.MSPPodcastBuilder().build(recipe_dir=tmp_path, splits=["test", "test2"])


def test_missing_release_names_both_archives(tmp_path, monkeypatch):
    monkeypatch.setenv("MSPPODCAST", str(tmp_path / "nowhere"))
    assert not builder.MSPPodcastBuilder().is_source_prepared(recipe_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Audios.tar.gz"):
        builder.resolve_source_root(tmp_path)
