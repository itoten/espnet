"""Training data of multidataset_ser_05: multidataset_ser_04 plus pseudo-labeled speech.

multidataset_ser_05 trains on the training set of multidataset_ser_04 and on
unlabeled speech labeled by a teacher (pseudo labels). It does not prepare any
corpus itself: it reads the length-filtered manifests multidataset_ser_04
wrote (``$MULTIDATASET_SER_04_OUTPUT/manifest_filtered``) and a pseudo-label
list written by ``local/select_pseudo_labels.py``, and writes, into
``$MULTIDATASET_SER_05_OUTPUT`` (one directory per data setting):

* ``manifest_filtered/train.tsv``: ``utt_id``, audio path, label and, for soft
  labels, the class probabilities (space-separated, ``token_list`` order).
  A pseudo-labeled utterance's audio is a tar member
  (``<tar>#<offset>+<size>``, see ``dataset/tar_audio.py``).
* ``manifest_filtered/valid.tsv``: multidataset_ser_04's validation set as is
  (or that of ``MULTIDATASET_SER_05_LABELED``).
* ``token_list``: multidataset_ser_04's, so the class order (and the teacher's
  probabilities) stay aligned.
* ``class_weights``: inverse class frequencies of this training set, counted
  on the (hard, argmax) labels as ``prepare_labels`` counts them.
* ``utt2corpus`` / ``corpus2utt``: as ``multidataset_ser_04/cls/local/
  make_corpus2utt.sh`` writes them; the pseudo-labeled utterances form one
  more corpus (the ``utt_id`` prefix up to the first ``-``).
* ``build_info.json``: the settings below, checked by ``is_built``.

The pseudo-labeled utterances are 0.5-30 s already (``select_pseudo_labels.py``
filters them), so the ``remove_long_short`` stage is not run for this recipe.

Settings (environment variables, read by ``build``):

* ``MULTIDATASET_SER_05_MODE``: ``joint`` (labeled + pseudo-labeled, the
  default), ``pseudo_only`` (pseudo-labeled only, for pre-training before a
  fine-tuning run) or ``labeled_only`` (multidataset_ser_04's training set,
  for that fine-tuning run).
* ``MULTIDATASET_SER_05_PSEUDO``: the pseudo-label list (needed unless
  ``labeled_only``).
* ``MULTIDATASET_SER_05_LABEL``: ``hard`` (the default; the argmax label
  only) or ``soft`` (keep the probabilities).
* ``MULTIDATASET_SER_05_LABELED``: a directory whose ``train.tsv`` and
  ``valid.tsv`` replace multidataset_ser_04's training and validation sets as
  the labeled data, e.g. MSP-Podcast's Train and Development partitions
  (``$MSPPODCAST_OUTPUT/manifest``). Rows whose label is not one of the
  classes of ``token_list`` are left out (and counted in the log); the rows
  must already be 0.5-30 s long. Unset: multidataset_ser_04's sets.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from espnet3.components.data.dataset_builder import DatasetBuilder
from espnet3.systems.cls.system import ClsSystem

logger = logging.getLogger(__name__)

MODES = ("joint", "pseudo_only", "labeled_only")
LABEL_TYPES = ("hard", "soft")


def resolve_data_root(recipe_root: Path) -> Path:
    """Return ``$MULTIDATASET_SER_05_OUTPUT``, or ``<recipe_dir>/data``."""
    env_value = os.environ.get("MULTIDATASET_SER_05_OUTPUT")
    if env_value:
        return Path(env_value).expanduser()
    return Path(recipe_root) / "data"


def resolve_source_root() -> Path:
    """Return multidataset_ser_04's data directory (``$MULTIDATASET_SER_04_OUTPUT``).

    Raises:
        FileNotFoundError: If it is unset or lacks the filtered manifests.
    """
    env_value = os.environ.get("MULTIDATASET_SER_04_OUTPUT")
    if not env_value:
        raise FileNotFoundError(
            "Set MULTIDATASET_SER_04_OUTPUT to the data directory of "
            "multidataset_ser_04 (run its data stages first)"
        )
    root = Path(env_value).expanduser()
    if not (root / "manifest_filtered" / "train.tsv").is_file():
        raise FileNotFoundError(
            f"{root}/manifest_filtered/train.tsv is missing; run the "
            "create_dataset and remove_long_short stages of multidataset_ser_04"
        )
    return root


def read_settings() -> dict:
    """Read and check the build settings from the environment.

    Raises:
        ValueError: If a setting has an unknown value or the pseudo-label list
            is missing.
    """
    mode = os.environ.get("MULTIDATASET_SER_05_MODE", "joint")
    label_type = os.environ.get("MULTIDATASET_SER_05_LABEL", "hard")
    pseudo = os.environ.get("MULTIDATASET_SER_05_PSEUDO", "")
    if mode not in MODES:
        raise ValueError(f"MULTIDATASET_SER_05_MODE must be one of {MODES}: {mode!r}")
    if label_type not in LABEL_TYPES:
        raise ValueError(
            f"MULTIDATASET_SER_05_LABEL must be one of {LABEL_TYPES}: {label_type!r}"
        )
    if mode != "labeled_only":
        if not pseudo or not Path(pseudo).is_file():
            raise ValueError(
                "Set MULTIDATASET_SER_05_PSEUDO to the pseudo-label list "
                f"(local/select_pseudo_labels.py) for mode {mode}: {pseudo!r}"
            )
        pseudo = str(Path(pseudo).resolve())
    else:
        pseudo = ""
    settings = {"mode": mode, "label": label_type, "pseudo": pseudo}
    labeled = os.environ.get("MULTIDATASET_SER_05_LABELED", "")
    if labeled:
        root = Path(labeled).expanduser().resolve()
        missing = [n for n in ("train.tsv", "valid.tsv") if not (root / n).is_file()]
        if missing:
            raise ValueError(
                f"MULTIDATASET_SER_05_LABELED={labeled!r} lacks {', '.join(missing)}"
            )
        settings["labeled"] = str(root)
    return settings


def keep_known_labels(
    rows: list[list[str]], classes: list[str], name: str
) -> list[list[str]]:
    """Return the rows whose label is one of ``classes``, logging the rest."""
    kept = [row for row in rows if row[2] in classes]
    dropped = Counter(row[2] for row in rows if row[2] not in classes)
    for label, count in sorted(dropped.items()):
        logger.info("%s: left out %d '%s' (not in token_list)", name, count, label)
    if not kept:
        raise ValueError(f"{name}: no row has a label in {classes}")
    return kept


def read_rows(path: Path) -> list[list[str]]:
    """Read a manifest as lists of tab-separated fields (blank lines skipped)."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.strip():
                rows.append(line.split("\t"))
    return rows


def check_pseudo_rows(rows: list[list[str]], classes: list[str]) -> None:
    """Check the pseudo-label rows: 4 fields, a known label, a distribution.

    Raises:
        ValueError: On the first malformed row.
    """
    for row in rows:
        if len(row) != 4:
            raise ValueError(f"A pseudo-label row needs 4 fields, got {row[:3]}...")
        utt_id, _path, label, probs = row
        if label not in classes:
            raise ValueError(f"{utt_id}: label {label!r} is not one of {classes}")
        values = [float(v) for v in probs.split()]
        if len(values) != len(classes) or abs(sum(values) - 1.0) > 1.0e-3:
            raise ValueError(
                f"{utt_id}: probabilities must be {len(classes)} values summing "
                f"to 1, got {probs!r}"
            )


def write_rows(path: Path, rows: list[list[str]]) -> None:
    """Write rows as a tab-separated manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write("\t".join(row) + "\n")


def write_corpus_maps(data_root: Path, rows: list[list[str]]) -> dict[str, int]:
    """Write ``utt2corpus`` and ``corpus2utt`` (keys are row numbers from 0)."""
    corpus2keys: dict[str, list[str]] = defaultdict(list)
    with open(data_root / "utt2corpus", "w", encoding="utf-8") as fh:
        for index, row in enumerate(rows):
            corpus = row[0].split("-", 1)[0]
            fh.write(f"{index} {corpus}\n")
            corpus2keys[corpus].append(str(index))
    with open(data_root / "corpus2utt", "w", encoding="utf-8") as fh:
        for corpus in sorted(corpus2keys):
            fh.write(f"{corpus} {' '.join(corpus2keys[corpus])}\n")
    return {corpus: len(keys) for corpus, keys in corpus2keys.items()}


class MultidatasetSer05Builder(DatasetBuilder):
    """Write the training data of one setting (see the module docstring)."""

    def is_source_prepared(self, **_kwargs) -> bool:
        """Return whether multidataset_ser_04's filtered manifests exist."""
        try:
            resolve_source_root()
        except FileNotFoundError:
            return False
        return True

    def prepare_source(self, **_kwargs) -> None:
        """Explain how to prepare the source; nothing is downloaded here.

        Raises:
            FileNotFoundError: Always, with what to run.
        """
        resolve_source_root()

    def is_built(self, recipe_dir: str | Path, **_kwargs) -> bool:
        """Return whether this setting's files exist and match the settings."""
        data_root = resolve_data_root(Path(recipe_dir))
        info_path = data_root / "build_info.json"
        if not info_path.is_file():
            return False
        try:
            settings = read_settings()
        except ValueError:
            return False
        return json.loads(info_path.read_text()) == settings

    def build(self, recipe_dir: str | Path, **_kwargs) -> None:
        """Write the manifests, label files and corpus maps of this setting.

        Raises:
            ValueError: If the settings or the pseudo-label list are invalid,
                or ``$MULTIDATASET_SER_05_OUTPUT`` already holds another setting.
        """
        settings = read_settings()
        source = resolve_source_root()
        data_root = resolve_data_root(Path(recipe_dir))
        info_path = data_root / "build_info.json"
        if info_path.is_file() and json.loads(info_path.read_text()) != settings:
            raise ValueError(
                f"{data_root} holds another data setting "
                f"({info_path.read_text().strip()}); use one directory "
                "(MULTIDATASET_SER_05_OUTPUT) per setting"
            )

        token_list = (source / "token_list").read_text(encoding="utf-8").split()
        classes = token_list[:-1]
        if "labeled" in settings:
            labeled_dir = Path(settings["labeled"])
            labeled = keep_known_labels(
                read_rows(labeled_dir / "train.tsv"), classes, "labeled train"
            )
            valid = keep_known_labels(
                read_rows(labeled_dir / "valid.tsv"), classes, "labeled valid"
            )
        else:
            labeled = read_rows(source / "manifest_filtered" / "train.tsv")
            valid = read_rows(source / "manifest_filtered" / "valid.tsv")
        pseudo: list[list[str]] = []
        if settings["mode"] != "labeled_only":
            pseudo = read_rows(Path(settings["pseudo"]))
            check_pseudo_rows(pseudo, classes)
            if settings["label"] == "hard":
                pseudo = [row[:3] for row in pseudo]

        if settings["mode"] == "joint":
            train = labeled + pseudo
        elif settings["mode"] == "pseudo_only":
            train = pseudo
        else:
            train = labeled
        if not train:
            raise ValueError("The training set is empty")

        data_root.mkdir(parents=True, exist_ok=True)
        write_rows(data_root / "manifest_filtered" / "train.tsv", train)
        write_rows(data_root / "manifest_filtered" / "valid.tsv", valid)
        shutil.copyfile(source / "token_list", data_root / "token_list")
        counter = Counter(row[2] for row in train)
        ClsSystem._write_class_weights(counter, token_list, data_root / "class_weights")
        corpora = write_corpus_maps(data_root, train)
        info_path.write_text(json.dumps(settings, indent=1) + "\n")
        logger.info(
            "multidataset_ser_05 %s/%s: %d training rows (%d labeled, %d pseudo) "
            "in %d corpora; labels %s",
            settings["mode"],
            settings["label"],
            len(train),
            len(train) - len(pseudo),
            len(pseudo),
            len(corpora),
            dict(counter),
        )
