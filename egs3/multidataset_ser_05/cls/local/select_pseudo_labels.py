"""Combine the speech and text teachers and select the pseudo-labeled utterances.

Inputs:

* ``--candidates``: ``candidates.parquet`` of ``local/make_candidates.py``
  (``utt_id``, ``path``, ``video``, ``duration``, ...), with its
  ``shards/shardNNN.tsv`` lists next to it.
* ``--speech_dir``: the speech teacher's inference output, one directory per
  shard (``<speech_dir>/shardNNN/score.scp``: the row number in the shard list
  and the class probabilities in ``token_list`` order).
* ``--text``: the text teachers' tables of ``local/label_text.py``
  (``utt_id`` and ``p_<class>``), any number.
* ``--token_list``: the teacher's ``token_list`` (its last entry, ``<unk>``,
  is not a class).

For each candidate, the text distribution is the mean of the text teachers'
and the target distribution is

    q = speech_weight * p_speech + (1 - speech_weight) * p_text

(``--speech_weight``; 1 uses the speech teacher only). An utterance is kept if

1. the speech teacher's and the text ensemble's top classes agree
   (``--require_agreement``, on by default when a text teacher is given);
2. ``max(q) >= --min_confidence``;
3. it is among the ``--max_per_video`` most confident of its video;
4. it is among the most confident of its class (``argmax q``) within the
   class's budget: ``--hours`` split equally over the classes (a class with
   less keeps all it has; the rest is not given to other classes, so the
   selection stays balanced).

Outputs (``--out_dir``):

* ``pseudo.tsv``: ``utt_id``, path, label (``argmax q``) and ``q``
  (space-separated), the list ``MULTIDATASET_SER_05_PSEUDO`` takes;
* ``selected.parquet``: the kept rows with every teacher's distribution, for
  analysis;
* ``summary.json``: the settings and the counts after each step.

Usage:
    python local/select_pseudo_labels.py --candidates <cand>/candidates.parquet \
        --speech_dir <speech labels> --text <olmo.parquet> <mistral.parquet> ... \
        --token_list <ser04 data>/token_list --hours 100 --out_dir <out>
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def read_speech_scores(shard_dir: Path, speech_dir: Path, num_classes: int) -> pd.DataFrame:
    """Return the speech teacher's probabilities per ``utt_id``.

    Each ``<shard_dir>/<shard>.tsv`` lists ``utt_id`` and path; its scores are
    in ``<speech_dir>/<shard>/score.scp``, keyed by row number.

    Raises:
        FileNotFoundError: If no shard has scores.
        ValueError: If a shard's scores do not match its list.
    """
    frames = []
    for listing in sorted(shard_dir.glob("*.tsv")):
        score_path = speech_dir / listing.stem / "score.scp"
        if not score_path.is_file():
            logger.warning("no speech scores for %s; its utterances are skipped", listing.stem)
            continue
        utt_ids = pd.read_csv(listing, sep="\t", header=None, usecols=[0], dtype=str)[0]
        scores = {}
        with open(score_path, encoding="utf-8") as fh:
            for line in fh:
                fields = line.split()
                if fields:
                    scores[int(fields[0])] = [float(v) for v in fields[1:]]
        if len(scores) != len(utt_ids) or set(scores) != set(range(len(utt_ids))):
            raise ValueError(
                f"{score_path}: {len(scores)} rows for {len(utt_ids)} utterances in {listing}"
            )
        matrix = np.asarray([scores[i] for i in range(len(utt_ids))], dtype=np.float64)
        if matrix.shape[1] != num_classes:
            raise ValueError(f"{score_path}: {matrix.shape[1]} scores, expected {num_classes}")
        frames.append(pd.DataFrame({"utt_id": utt_ids, "speech": list(matrix)}))
    if not frames:
        raise FileNotFoundError(f"No speech scores under {speech_dir}")
    return pd.concat(frames, ignore_index=True)


def read_text_probs(path: Path, classes: list[str]) -> pd.DataFrame:
    """Return one text teacher's probabilities per ``utt_id`` (``token_list`` order).

    Raises:
        ValueError: If a class column is missing.
    """
    table = pd.read_parquet(path)
    missing = [c for c in classes if f"p_{c}" not in table.columns]
    if missing:
        raise ValueError(f"{path}: no column for {missing}")
    matrix = table[[f"p_{c}" for c in classes]].to_numpy(dtype=np.float64)
    matrix = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1e-12, None)
    return pd.DataFrame({"utt_id": table.utt_id.astype(str), path.stem: list(matrix)})


def select(
    df: pd.DataFrame,
    classes: list[str],
    hours: float,
    min_confidence: float,
    max_per_video: int,
    require_agreement: bool,
) -> tuple[pd.DataFrame, dict]:
    """Apply the selection steps of the module docstring.

    Args:
        df: One row per candidate with ``q`` (target, ``(C,)`` arrays),
            ``speech``, optionally ``text`` (ensemble), ``video`` and
            ``duration``.

    Returns:
        The kept rows (with ``label`` and ``confidence``) and the counts
        after each step.
    """
    q = np.stack(df.q.to_numpy())
    df = df.assign(label=np.asarray(classes)[q.argmax(axis=1)], confidence=q.max(axis=1))
    counts = {"candidates": len(df)}
    if require_agreement:
        speech_top = np.stack(df.speech.to_numpy()).argmax(axis=1)
        text_top = np.stack(df.text.to_numpy()).argmax(axis=1)
        df = df[speech_top == text_top]
        counts["agreement"] = len(df)
    df = df[df.confidence >= min_confidence]
    counts["confidence"] = len(df)
    df = df.sort_values("confidence", ascending=False, kind="stable")
    if max_per_video > 0:
        df = df.groupby("video", sort=False).head(max_per_video)
        counts["per_video"] = len(df)
    budget = hours * 3600.0 / len(classes) if hours > 0 else float("inf")
    kept = []
    for name in classes:
        rows = df[df.label == name]
        kept.append(rows[rows.duration.cumsum() <= budget])
    df = pd.concat(kept)
    counts["per_class"] = len(df)
    counts["per_class_hours"] = {
        name: round(float(df.duration[df.label == name].sum()) / 3600.0, 2) for name in classes
    }
    return df, counts


def main() -> None:
    """Parse the arguments, combine the teachers and write the selection."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--speech_dir", type=Path, required=True)
    parser.add_argument(
        "--shard_dir",
        type=Path,
        default=None,
        help="the shard lists the speech teacher read (default: shards/ next to --candidates)",
    )
    parser.add_argument("--text", type=Path, nargs="*", default=[])
    parser.add_argument("--token_list", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--speech_weight", type=float, default=0.5)
    parser.add_argument("--min_confidence", type=float, default=0.5)
    parser.add_argument("--max_per_video", type=int, default=5)
    parser.add_argument("--hours", type=float, default=100.0)
    parser.add_argument(
        "--require_agreement",
        type=lambda v: v.lower() in ("1", "true", "yes"),
        default=None,
        help="default: true when a text teacher is given",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    classes = args.token_list.read_text(encoding="utf-8").split()[:-1]
    if not 0.0 <= args.speech_weight <= 1.0:
        raise ValueError(f"--speech_weight must be in [0, 1]: {args.speech_weight}")
    if args.speech_weight < 1.0 and not args.text:
        raise ValueError("--speech_weight < 1 needs at least one --text table")
    require_agreement = bool(args.text) if args.require_agreement is None else args.require_agreement
    if require_agreement and not args.text:
        raise ValueError("--require_agreement needs at least one --text table")

    candidates = pd.read_parquet(args.candidates, columns=["utt_id", "path", "video", "duration"])
    shard_dir = args.shard_dir or args.candidates.parent / "shards"
    speech = read_speech_scores(shard_dir, args.speech_dir, len(classes))
    df = candidates.merge(speech, on="utt_id", how="inner", validate="one_to_one")
    names = []
    for path in args.text:
        text = read_text_probs(path, classes)
        df = df.merge(text, on="utt_id", how="inner", validate="one_to_one")
        names.append(path.stem)
    logger.info("%d candidates have speech and %d text teachers' labels", len(df), len(names))
    speech_matrix = np.stack(df.speech.to_numpy())
    if names:
        text_matrix = np.mean([np.stack(df[n].to_numpy()) for n in names], axis=0)
        df["text"] = list(text_matrix)
        q = args.speech_weight * speech_matrix + (1.0 - args.speech_weight) * text_matrix
    else:
        q = speech_matrix
    q = q / q.sum(axis=1, keepdims=True)
    df["q"] = list(q)

    kept, counts = select(
        df, classes, args.hours, args.min_confidence, args.max_per_video, require_agreement
    )
    kept = kept.sort_values("utt_id").reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "pseudo.tsv", "w", encoding="utf-8") as fh:
        for row in kept.itertuples():
            probs = " ".join(f"{v:.6f}" for v in row.q)
            fh.write(f"{row.utt_id}\t{row.path}\t{row.label}\t{probs}\n")
    table = kept.drop(columns=[c for c in ["speech", "text", "q", *names] if c in kept])
    for column in ["speech", "text", "q", *names]:
        if column in kept:
            matrix = np.stack(kept[column].to_numpy()) if len(kept) else np.zeros((0, len(classes)))
            for index, name in enumerate(classes):
                table[f"{column}_{name}"] = matrix[:, index].astype(np.float32)
    table.to_parquet(args.out_dir / "selected.parquet", index=False)
    summary = {
        "settings": {k: str(v) for k, v in vars(args).items()},
        "require_agreement": require_agreement,
        "text_teachers": names,
        "counts": counts,
        "hours": round(float(kept.duration.sum()) / 3600.0, 2),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("kept %d utterances, %.1f h: %s", len(kept), summary["hours"], counts)


if __name__ == "__main__":
    main()
