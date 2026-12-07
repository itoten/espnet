import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from espnet3.utils.archive_utils import (
    iter_archive_members,
    list_archive_members,
    read_archive_member,
)

FILES = {"corpus/a/1.wav": b"one", "corpus/b/2.wav": b"two", "corpus/meta.csv": b"x"}


def _make_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("corpus/", "")
        for name, data in FILES.items():
            zf.writestr(name, data)
    return path


def _make_tar(path: Path, mode: str) -> Path:
    with tarfile.open(path, mode) as tar:
        directory = tarfile.TarInfo("corpus")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
        for name, data in FILES.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture(params=["zip", "tar", "tgz"])
def archive(request, tmp_path: Path) -> Path:
    if request.param == "zip":
        return _make_zip(tmp_path / "c.zip")
    if request.param == "tar":
        return _make_tar(tmp_path / "c.tar", "w")
    return _make_tar(tmp_path / "c.tgz", "w:gz")


def test_list_archive_members_returns_files_only(archive: Path):
    assert sorted(list_archive_members(archive)) == sorted(FILES)


def test_iter_archive_members_reads_selected(archive: Path):
    got = dict(iter_archive_members(archive, ["corpus/b/2.wav", "corpus/a/1.wav"]))
    assert got == {"corpus/a/1.wav": b"one", "corpus/b/2.wav": b"two"}


def test_iter_archive_members_reads_all(archive: Path):
    assert dict(iter_archive_members(archive)) == FILES


def test_read_archive_member(archive: Path):
    assert read_archive_member(archive, "corpus/meta.csv") == b"x"


def test_missing_member_raises(archive: Path):
    with pytest.raises(ValueError, match="not found"):
        list(iter_archive_members(archive, ["corpus/a/1.wav", "nope.wav"]))
    with pytest.raises(ValueError, match="not found"):
        read_archive_member(archive, "nope.wav")


def test_missing_archive_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Archive not found"):
        list_archive_members(tmp_path / "absent.zip")


def test_non_archive_raises(tmp_path: Path):
    path = tmp_path / "plain.zip"
    path.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="neither a zip nor a tar"):
        list_archive_members(path)
