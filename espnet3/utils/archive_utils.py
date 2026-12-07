"""Read files straight from a downloaded zip or tar archive, without extracting.

Recipes that keep a corpus as it was published (one archive, not one file per
utterance on disk) list and read the members with these helpers. Zip archives
allow random access; compressed tar archives are read front to back, so
``iter_archive_members`` yields the wanted members in archive order in a single
pass.

Example:
    >>> from pathlib import Path
    >>> from espnet3.utils.archive_utils import (
    ...     iter_archive_members, list_archive_members)
    >>> archive = Path("corpus.zip")
    >>> wavs = [n for n in list_archive_members(archive) if n.endswith(".wav")]
    >>> for name, data in iter_archive_members(archive, wavs):
    ...     print(name, len(data))
"""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path
from typing import Iterable, Iterator


def _check_archive(archive_path: Path) -> Path:
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    if not (zipfile.is_zipfile(archive_path) or tarfile.is_tarfile(archive_path)):
        raise ValueError(
            f"{archive_path} is neither a zip nor a tar archive; download it "
            "again or check the configured archive name."
        )
    return archive_path


def list_archive_members(archive_path: Path) -> list[str]:
    """Return the names of the regular files in a zip or tar archive.

    Directories, links and other special members are left out. Names are as
    stored in the archive (``/``-separated, relative).

    Args:
        archive_path (Path): A ``.zip`` or a ``.tar`` archive, compressed or not.

    Returns:
        list[str]: File member names in archive order.

    Raises:
        FileNotFoundError: If ``archive_path`` does not exist.
        ValueError: If the file is neither a zip nor a tar archive.
    """
    archive_path = _check_archive(archive_path)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            return [i.filename for i in zf.infolist() if not i.is_dir()]
    with tarfile.open(archive_path, "r:*") as tar:
        return [m.name for m in tar if m.isfile()]


def iter_archive_members(
    archive_path: Path, names: Iterable[str] | None = None
) -> Iterator[tuple[str, bytes]]:
    """Yield ``(name, content)`` for the files of an archive, in archive order.

    The archive is opened once and read in a single pass, which keeps
    compressed tar archives fast. Members not listed in ``names`` are skipped.

    Args:
        archive_path (Path): A ``.zip`` or a ``.tar`` archive, compressed or not.
        names (Iterable[str] | None): Member names to read; ``None`` reads every
            regular file.

    Yields:
        tuple[str, bytes]: Member name and its full content.

    Raises:
        FileNotFoundError: If ``archive_path`` does not exist.
        ValueError: If the file is not an archive, or a requested member is
            not in it.
    """
    archive_path = _check_archive(archive_path)
    wanted = None if names is None else set(names)
    found = set()
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.is_dir() or (
                    wanted is not None and info.filename not in wanted
                ):
                    continue
                found.add(info.filename)
                yield info.filename, zf.read(info)
    else:
        with tarfile.open(archive_path, "r:*") as tar:
            for member in tar:
                if not member.isfile() or (
                    wanted is not None and member.name not in wanted
                ):
                    continue
                fh = tar.extractfile(member)
                found.add(member.name)
                yield member.name, fh.read()
    if wanted is not None and wanted - found:
        missing = sorted(wanted - found)
        raise ValueError(
            f"{len(missing)} member(s) not found in {archive_path.name}, "
            f"e.g. {missing[:3]}"
        )


def read_archive_member(archive_path: Path, name: str) -> bytes:
    """Return the content of one file of an archive.

    For a compressed tar archive this reads up to the member, so use
    ``iter_archive_members`` to read many members.

    Args:
        archive_path (Path): A ``.zip`` or a ``.tar`` archive, compressed or not.
        name (str): Member name as stored in the archive.

    Returns:
        bytes: The member's content.

    Raises:
        FileNotFoundError: If ``archive_path`` does not exist.
        ValueError: If the file is not an archive or ``name`` is not in it.
    """
    for _name, data in iter_archive_members(archive_path, [name]):
        return data
    raise ValueError(f"{name} not found in {Path(archive_path).name}")
