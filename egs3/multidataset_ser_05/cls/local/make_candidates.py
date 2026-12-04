"""Pick the unlabeled utterances to pseudo-label from the Emilia-YODAS index.

Reads the Parquet index of ``local/index_emilia_yodas.py`` and

1. reports the distributions (DNSMOS, duration, utterances per video);
2. drops utterances whose transcript equals one of an evaluation set's
   (Emo-Emilia, also cut from Emilia), after lower-casing and removing
   everything but letters and digits, so no evaluation clip is trained on;
3. keeps utterances with ``--min_dnsmos`` <= DNSMOS and
   ``--min_duration`` <= duration <= ``--max_duration``;
4. keeps at most ``--max_per_video`` utterances per video (random, seeded),
   so a few long videos do not dominate;
5. optionally keeps a random ``--hours`` of the result (seeded);
6. writes ``candidates.parquet`` (one row per kept utterance: ``utt_id``,
   ``path`` (tar member address), ``video``, ``speaker``, ``duration``,
   ``dnsmos``, ``text``) and ``shards/shardNNN.tsv`` (``utt_id`` and
   ``path``, ``--shard_size`` rows each) for the inference stage.

Usage:
    python local/make_candidates.py --index_dir <index> --tar_dir <tars> \
        --out_dir <out> --exclude_text <emo_emilia jsonl> [--stats_only]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def normalize_text(text: str) -> str:
    """Lower-case and keep letters and digits only.

    Examples:
        >>> normalize_text("Hello, World! 2")
        'helloworld2'
    """
    return _NON_ALNUM.sub("", str(text).lower())


def read_exclude_texts(paths: list[Path]) -> set[str]:
    """Read the transcripts to exclude from JSONL files (field ``text``).

    Raises:
        ValueError: If a file holds no transcript.
    """
    texts: set[str] = set()
    for path in paths:
        count = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    text = normalize_text(json.loads(line).get("text", ""))
                    if text:
                        texts.add(text)
                        count += 1
        if count == 0:
            raise ValueError(f"No 'text' field in {path}")
    return texts


def describe(series: pd.Series, name: str) -> str:
    """Return one line of quantiles of ``series``."""
    qs = series.quantile([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).to_numpy()
    return f"{name}: " + " ".join(
        f"q{q}={v:.3g}" for q, v in zip([0, 5, 25, 50, 75, 95, 100], qs)
    )


def main() -> None:
    """Parse the arguments and write the candidates."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--index_dir", type=Path, required=True)
    parser.add_argument("--tar_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--exclude_text", type=Path, nargs="*", default=[])
    parser.add_argument("--min_dnsmos", type=float, default=3.3)
    parser.add_argument("--min_duration", type=float, default=0.5)
    parser.add_argument("--max_duration", type=float, default=30.0)
    parser.add_argument(
        "--max_per_video", type=int, default=20, help="0 keeps every utterance of a video"
    )
    parser.add_argument("--hours", type=float, default=0.0)
    parser.add_argument("--shard_size", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stats_only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    files = sorted(args.index_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet index under {args.index_dir}")
    columns = ["key", "video", "tar", "offset", "size", "duration", "dnsmos", "speaker"]
    if not args.stats_only or args.exclude_text:
        columns.append("text")
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    logger.info("%d utterances, %.1f h, %d videos", len(df), df.duration.sum() / 3600, df.video.nunique())
    logger.info(describe(df.dnsmos, "dnsmos"))
    logger.info(describe(df.duration, "duration"))
    per_video = df.groupby("video").size()
    logger.info(describe(per_video, "utts per video"))
    for threshold in (2.8, 3.0, 3.2, 3.3, 3.4, 3.5):
        kept = df[df.dnsmos >= threshold]
        logger.info(
            "dnsmos >= %.1f: %d utts, %.1f h, %d videos; capped at %d/video: %.1f h",
            threshold,
            len(kept),
            kept.duration.sum() / 3600,
            kept.video.nunique(),
            args.max_per_video,
            kept.groupby("video").duration.apply(
                lambda d: d.iloc[: args.max_per_video].sum()
            ).sum()
            / 3600,
        )

    if args.exclude_text:
        texts = read_exclude_texts(args.exclude_text)
        normalized = df.text.map(normalize_text)
        hit = normalized.isin(texts) & (normalized.str.len() > 0)
        logger.info(
            "%d utterances share a transcript with the %d excluded ones; e.g. %s",
            int(hit.sum()),
            len(texts),
            df.text[hit].head(5).tolist(),
        )
        df = df[~hit]
    if args.stats_only:
        return

    rng = np.random.default_rng(args.seed)
    df = df[
        (df.dnsmos >= args.min_dnsmos)
        & (df.duration >= args.min_duration)
        & (df.duration <= args.max_duration)
    ]
    df = df.iloc[rng.permutation(len(df))]
    if args.max_per_video > 0:
        df = df.groupby("video", sort=False).head(args.max_per_video)
    if args.hours > 0:
        cumulative = df.duration.cumsum() / 3600
        df = df[cumulative <= args.hours]
    df = df.sort_values(["tar", "offset"]).reset_index(drop=True)
    logger.info(
        "kept %d utterances, %.1f h, %d videos", len(df), df.duration.sum() / 3600, df.video.nunique()
    )

    out = pd.DataFrame(
        {
            "utt_id": "emiliayodas-" + df.key,
            "path": [
                f"{args.tar_dir / t}#{o}+{s}" for t, o, s in zip(df["tar"], df["offset"], df["size"])
            ],
            "video": df.video,
            "speaker": df.speaker,
            "duration": df.duration,
            "dnsmos": df.dnsmos,
            "text": df.text,
        }
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out_dir / "candidates.parquet", index=False)
    shard_dir = args.out_dir / "shards"
    shard_dir.mkdir(exist_ok=True)
    for number, start in enumerate(range(0, len(out), args.shard_size)):
        out.iloc[start : start + args.shard_size][["utt_id", "path"]].to_csv(
            shard_dir / f"shard{number:03d}.tsv", sep="\t", header=False, index=False
        )
    (args.out_dir / "settings.json").write_text(json.dumps(vars(args), default=str, indent=1))
    logger.info("wrote %s and %d shards", args.out_dir / "candidates.parquet", number + 1)


if __name__ == "__main__":
    main()
