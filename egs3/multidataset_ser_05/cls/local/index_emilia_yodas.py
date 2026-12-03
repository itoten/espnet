"""Index the utterances of Emilia-YODAS WebDataset tars without unpacking them.

Emilia-YODAS (``amphion/Emilia-Dataset``, the CC BY 4.0 part) ships each
language as WebDataset tars of ``<key>.mp3`` + ``<key>.json`` pairs. This
script reads every tar once, member headers and JSON only (the MP3 data is
skipped by seeking), and writes one Parquet file per tar with one row per
utterance:

``key``, ``video``, ``tar``, ``offset``, ``size``, ``duration``, ``dnsmos``,
``speaker``, ``text``

``offset``/``size`` locate the MP3 bytes inside the tar, so a dataset can read
an utterance with one seek and one read (see ``dataset/emilia_yodas.py``),
and no per-utterance files are created.

Usage:
    python local/index_emilia_yodas.py \
        --tar_dir <emilia>/Emilia-YODAS/EN --out_dir <data>/emilia_yodas_index \
        --workers 32 [--limit 4]

A tar whose Parquet file already exists is skipped, so an interrupted run
can be restarted.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import tarfile
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# `EN_<YouTube video id>_W<index>`; a YouTube id may itself hold underscores.
_KEY_PATTERN = re.compile(r"^(?P<lang>[A-Z]{2})_(?P<video>.+)_W\d+$")

SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("video", pa.string()),
        ("tar", pa.string()),
        ("offset", pa.int64()),
        ("size", pa.int64()),
        ("duration", pa.float32()),
        ("dnsmos", pa.float32()),
        ("speaker", pa.string()),
        ("text", pa.string()),
    ]
)


def parse_video_id(key: str) -> str:
    """Return the video id of an Emilia-YODAS key.

    Args:
        key: Utterance key such as ``EN_tKvmUvxYZXI_W000006``.

    Returns:
        The video id (``tKvmUvxYZXI``).

    Raises:
        ValueError: If the key does not follow ``<LANG>_<video>_W<index>``.

    Examples:
        >>> parse_video_id("EN_a_b_c-d_W000012")
        'a_b_c-d'
    """
    match = _KEY_PATTERN.match(key)
    if match is None:
        raise ValueError(f"Not an Emilia-YODAS key: {key!r}")
    return match.group("video")


def index_tar(tar_path: Path) -> list[dict]:
    """Return one row per utterance of a WebDataset tar.

    Args:
        tar_path: Path of the tar.

    Returns:
        Rows with the fields of ``SCHEMA``, in tar order.

    Raises:
        ValueError: If an MP3 has no JSON or a JSON has no MP3.
    """
    audio: dict[str, tuple[int, int]] = {}
    meta: dict[str, dict] = {}
    order: list[str] = []
    with tarfile.open(tar_path, "r:") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            key = key.rsplit("/", 1)[-1]
            if ext == "mp3":
                audio[key] = (member.offset_data, member.size)
                order.append(key)
            elif ext == "json":
                meta[key] = json.load(tar.extractfile(member))
    missing = set(audio) ^ set(meta)
    if missing:
        raise ValueError(
            f"{tar_path}: {len(missing)} keys without both mp3 and json, "
            f"e.g. {sorted(missing)[:3]}"
        )
    rows = []
    for key in order:
        offset, size = audio[key]
        info = meta[key]
        rows.append(
            {
                "key": key,
                "video": parse_video_id(key),
                "tar": tar_path.name,
                "offset": offset,
                "size": size,
                "duration": float(info["duration"]),
                "dnsmos": float(info["dnsmos"]),
                "speaker": str(info.get("speaker", "")),
                "text": str(info.get("text", "")).strip(),
            }
        )
    return rows


def write_index(task: tuple[Path, Path]) -> tuple[str, int, float]:
    """Index one tar into ``<out_dir>/<tar stem>.parquet``.

    Args:
        task: ``(tar_path, out_dir)``.

    Returns:
        ``(tar name, utterance count, hours)``; count -1 if it was skipped.
    """
    tar_path, out_dir = task
    out_path = out_dir / f"{tar_path.stem}.parquet"
    if out_path.exists():
        return tar_path.name, -1, 0.0
    rows = index_tar(tar_path)
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.rename(out_path)
    hours = sum(row["duration"] for row in rows) / 3600.0
    return tar_path.name, len(rows), hours


def main() -> None:
    """Parse the arguments and index the tars in parallel."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tar_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*.tar")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--limit", type=int, default=0, help="index only the first N tars"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    tars = sorted(args.tar_dir.glob(args.pattern))
    if not tars:
        raise FileNotFoundError(f"No {args.pattern} under {args.tar_dir}")
    if args.limit > 0:
        tars = tars[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(tar, args.out_dir) for tar in tars]
    total_utts, total_hours, done = 0, 0.0, 0
    with Pool(args.workers) as pool:
        for name, count, hours in pool.imap_unordered(write_index, tasks):
            done += 1
            if count >= 0:
                total_utts += count
                total_hours += hours
            if done % 50 == 0 or done == len(tasks):
                logger.info(
                    "%d/%d tars; new: %d utts, %.1f h (last %s)",
                    done,
                    len(tasks),
                    total_utts,
                    total_hours,
                    name,
                )


if __name__ == "__main__":
    main()
