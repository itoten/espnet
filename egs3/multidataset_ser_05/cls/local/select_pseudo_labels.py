"""Combine the speech and text teachers and select the pseudo-labeled utterances.

Inputs:

* ``--candidates``: ``candidates.parquet`` of ``local/make_candidates.py``
  (``utt_id``, ``path``, ``duration``, ...), with its ``shards/shardNNN.tsv``
  lists next to it.
* ``--speech_dir``: one directory per speech teacher, each holding that
  teacher's inference output per shard (``<dir>/shardNNN/score.scp``: the row
  number in the shard list and the class probabilities in ``token_list``
  order).
* ``--text``: one entry per text teacher, the table of ``local/label_text.py``
  (``utt_id`` and ``p_<class>``), or a directory of such tables
  (``part*.parquet``, read in name order).
* ``--token_list``: the speech teachers' ``token_list`` (its last entry,
  ``<unk>``, is not a class).

Every candidate must have every teacher's probabilities. Each teacher's
probabilities are held in single precision, floored at ``1e-8``, and the
teachers of one modality are combined by their geometric mean (the mean of
the log probabilities, normalised to sum to one):

    p_speech = geomean(speech teachers),  p_text = geomean(text teachers)

An utterance is kept if

1. ``argmax p_speech == argmax p_text``;
2. ``max p_speech >= --min_confidence``.

Its label is ``argmax p_speech``. Then every class keeps at most as many
kept utterances as ``--cap_class`` has, drawn uniformly at random (one
generator seeded with ``--seed``, used for the classes in ``token_list``
order); a class with fewer keeps all it has.

Outputs (``--out_dir``):

* ``pseudo.tsv``: ``utt_id``, path, label and ``p_speech`` (space-separated),
  in candidate order; the list ``MULTIDATASET_SER_05_PSEUDO`` takes;
* ``summary.json``: the settings and the counts and hours after each step.

Usage:
    python local/select_pseudo_labels.py --candidates <cand>/candidates.parquet \
        --speech_dir <labels>/whisper <labels>/hubert \
        --text <labels>/gemma4 <labels>/gptoss \
        --token_list <ser04 data>/token_list --cap_class sad --out_dir <out>
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FLOOR = 1e-8


def read_speech_scores(
    shard_dir: Path, speech_dir: Path, num_classes: int
) -> pd.DataFrame:
    """Return one speech teacher's probabilities per ``utt_id`` (float32).

    Each ``<shard_dir>/<shard>.tsv`` lists ``utt_id`` and path; its scores are
    in ``<speech_dir>/<shard>/score.scp``, keyed by row number.

    Raises:
        FileNotFoundError: If a shard has no scores.
        ValueError: If a shard's scores do not match its list.
    """
    frames = []
    listings = sorted(shard_dir.glob("*.tsv"))
    if not listings:
        raise FileNotFoundError(f"No shard lists under {shard_dir}")
    for listing in listings:
        score_path = speech_dir / listing.stem / "score.scp"
        if not score_path.is_file():
            raise FileNotFoundError(
                f"No speech scores for {listing.stem}: {score_path}"
            )
        utt_ids = pd.read_csv(listing, sep="\t", header=None, usecols=[0], dtype=str)[0]
        table = pd.read_csv(score_path, sep=" ", header=None).to_numpy()
        rows = table[:, 0].astype(np.int64)
        if len(rows) != len(utt_ids) or set(rows.tolist()) != set(range(len(utt_ids))):
            raise ValueError(
                f"{score_path}: {len(rows)} rows for {len(utt_ids)} utterances "
                f"in {listing}"
            )
        if table.shape[1] - 1 != num_classes:
            raise ValueError(
                f"{score_path}: {table.shape[1] - 1} scores, expected {num_classes}"
            )
        matrix = np.zeros((len(utt_ids), num_classes), dtype=np.float32)
        matrix[rows] = table[:, 1:]
        frames.append(pd.DataFrame(matrix, index=pd.Index(utt_ids, name="utt_id")))
    return pd.concat(frames)


def read_text_probs(path: Path, classes: list[str]) -> pd.DataFrame:
    """Return one text teacher's probabilities per ``utt_id`` (float32).

    ``path`` is a table or a directory of ``part*.parquet`` tables.

    Raises:
        FileNotFoundError: If the directory holds no table.
        ValueError: If a class column is missing.
    """
    files = sorted(path.glob("part*.parquet")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No part*.parquet under {path}")
    table = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    missing = [c for c in classes if f"p_{c}" not in table.columns]
    if missing:
        raise ValueError(f"{path}: no column for {missing}")
    matrix = table[[f"p_{c}" for c in classes]].to_numpy(dtype=np.float32)
    return pd.DataFrame(matrix, index=pd.Index(table.utt_id.astype(str), name="utt_id"))


def geometric_mean(matrices: list[np.ndarray]) -> np.ndarray:
    """Combine probability matrices by their floored geometric mean.

    Examples:
        >>> p = geometric_mean([np.array([[0.5, 0.5]]), np.array([[0.9, 0.1]])])
        >>> np.round(p, 3).tolist()
        [[0.75, 0.25]]
    """
    log_p = np.mean(
        [np.log(np.clip(m.astype(np.float64), FLOOR, None)) for m in matrices], axis=0
    )
    log_p -= log_p.max(axis=1, keepdims=True)
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)


def select(
    p_speech: np.ndarray,
    p_text: np.ndarray,
    classes: list[str],
    min_confidence: float,
    cap_class: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply the selection steps of the module docstring.

    Returns:
        The kept row indices (ascending), the label index of every row and
        the counts after each step.
    """
    label = p_speech.argmax(axis=1)
    keep = (label == p_text.argmax(axis=1)) & (p_speech.max(axis=1) >= min_confidence)
    counts = {
        "candidates": int(len(label)),
        "agreement": int((label == p_text.argmax(axis=1)).sum()),
        "after_rules": {
            name: int((keep & (label == k)).sum()) for k, name in enumerate(classes)
        },
    }
    cap = counts["after_rules"][cap_class]
    rng = np.random.default_rng(seed)
    chosen = []
    for k in range(len(classes)):
        rows = np.flatnonzero(keep & (label == k))
        chosen.append(rows[rng.permutation(len(rows))][:cap])
    kept = np.sort(np.concatenate(chosen))
    counts["cap_utts"] = int(cap)
    counts["selected"] = {
        name: int((label[kept] == k).sum()) for k, name in enumerate(classes)
    }
    return kept, label, counts


def main() -> None:
    """Parse the arguments, combine the teachers and write the selection."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--speech_dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--shard_dir",
        type=Path,
        default=None,
        help="the shard lists the speech teachers read "
        "(default: shards/ next to --candidates)",
    )
    parser.add_argument("--text", type=Path, nargs="+", required=True)
    parser.add_argument("--token_list", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--min_confidence", type=float, default=0.7)
    parser.add_argument(
        "--cap_class", required=True, help="the class whose count caps every class"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    classes = args.token_list.read_text(encoding="utf-8").split()[:-1]
    if args.cap_class not in classes:
        raise ValueError(f"--cap_class must be one of {classes}: {args.cap_class}")
    candidates = pd.read_parquet(
        args.candidates, columns=["utt_id", "path", "duration"]
    )
    utt_ids = pd.Index(candidates.utt_id.astype(str))
    if not utt_ids.is_unique:
        raise ValueError(f"{args.candidates}: duplicate utt_id")
    shard_dir = args.shard_dir or args.candidates.parent / "shards"

    def aligned(table: pd.DataFrame, name: Path) -> np.ndarray:
        if not table.index.is_unique or len(table) != len(utt_ids):
            raise ValueError(f"{name}: {len(table)} rows for {len(utt_ids)} candidates")
        matrix = table.reindex(utt_ids).to_numpy()
        if np.isnan(matrix).any():
            raise ValueError(f"{name}: some candidates have no probabilities")
        return matrix

    speech = [
        aligned(read_speech_scores(shard_dir, d, len(classes)), d)
        for d in args.speech_dir
    ]
    text = [aligned(read_text_probs(p, classes), p) for p in args.text]
    logger.info(
        "%d candidates, %d speech and %d text teachers",
        len(utt_ids),
        len(speech),
        len(text),
    )
    p_speech, p_text = geometric_mean(speech), geometric_mean(text)
    kept, label, counts = select(
        p_speech, p_text, classes, args.min_confidence, args.cap_class, args.seed
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = candidates.path.to_numpy()
    with open(args.out_dir / "pseudo.tsv", "w", encoding="utf-8") as fh:
        for i in kept:
            probs = " ".join(f"{v:.6f}" for v in p_speech[i])
            fh.write(f"{utt_ids[i]}\t{paths[i]}\t{classes[label[i]]}\t{probs}\n")
    hours = candidates.duration.to_numpy(dtype=np.float64) / 3600.0
    summary = {
        "settings": {k: str(v) for k, v in vars(args).items()},
        "counts": counts,
        "selected_hours": {
            name: round(float(hours[kept][label[kept] == k].sum()), 2)
            for k, name in enumerate(classes)
        },
        "hours": round(float(hours[kept].sum()), 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(
        "kept %d utterances, %.1f h: %s",
        len(kept),
        summary["hours"],
        counts["selected"],
    )


if __name__ == "__main__":
    main()
