from pathlib import Path

import pytest
import yaml

from egs3.multidataset_ser_04.cls.dataset import builder

RECIPE = Path(__file__).parents[4] / "egs3/multidataset_ser_04/cls"

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                      | Description                       |
# |------------------------------------------------|-----------------------------------|
# | test_held_out_corpora_takes_whole_corpora      | Held-out corpora go to valid      |
# | test_held_out_corpora_rejects_bad_lists        | Empty, repeated, unknown names    |
# | test_recipe_holds_out_the_five_dev_corpora     | The recipe's out-of-domain dev    |
# | test_in_domain_dev_takes_ratio_of_each_corpus  | 5 % per corpus, disjoint          |
# | test_in_domain_dev_ignores_other_corpora       | A corpus's choice is its own      |
# | test_dev_splits_names_both_devs                | 5 out-of-domain + 42 in-domain    |
# | test_config_lists_match_the_builder            | test_sets and remove_long_short   |
# | test_build_manifests_writes_both_devs          | Manifests of a small recipe       |
# | test_build_manifests_writes_eval_splits        | One set per chosen split          |
# | test_check_roles_rejects_eval_splits_overlap   | eval_splits corpus with a role    |
# | test_recipe_scores_msppodcast_test1_and_test2  | The recipe's eval_splits          |
# | test_dataset_knows_every_test_set              | eval.yaml names are dataset splits|
# | test_dataset_rejects_an_unknown_split          | Clear error                       |


def _rows():
    return {
        "a": {
            "train": [("a-1", "/a1.wav", "happy")],
            "test": [("a-2", "/a2.wav", "sad")],
        },
        "b": {
            "train": [("b-1", "/b1.wav", "angry")],
            "valid": [("b-2", "/b2.wav", "fear")],
        },
        "c": {"train": [("c-1", "/c1.wav", "neutral")]},
    }


def test_held_out_corpora_takes_whole_corpora():
    train, valid = builder.held_out_corpora(_rows(), {"corpora": ["b"]})
    assert sorted(valid) == [("b-1", "/b1.wav", "angry"), ("b-2", "/b2.wav", "fear")]
    assert sorted(u for u, _, _ in train) == ["a-1", "a-2", "c-1"]


@pytest.mark.parametrize(
    "corpora, message",
    [([], "at least one"), (["b", "b"], "repeats"), (["x"], "not training corpora")],
)
def test_held_out_corpora_rejects_bad_lists(corpora, message):
    with pytest.raises(ValueError, match=message):
        builder.held_out_corpora(_rows(), {"corpora": corpora})


def test_recipe_holds_out_the_five_dev_corpora():
    validation = builder._CFG["validation"]
    assert validation["method"] == "held_out_corpora"
    held = list(validation["held_out_corpora"]["corpora"])
    assert held == [
        "javanese_ser_2black0",
        "resd",
        "saraiki_ser",
        "thorsten",
        "uftbesd",
    ]
    assert set(held) <= set(builder.TRAIN_CORPORA)
    assert not set(held) & set(builder.EVAL_CORPORA)
    assert dict(validation["in_domain_dev"]) == {"ratio": 0.05, "seed": 0}
    assert len(builder.TRAIN_CORPORA) == 47
    assert len(builder.EVAL_CORPORA) == 31


def _corpus(name, n):
    return [(f"{name}-{i:03d}", f"/{name}{i}.wav", "happy") for i in range(n)]


def test_in_domain_dev_takes_ratio_of_each_corpus():
    rows = _corpus("a", 100) + _corpus("b", 10)
    corpus_of = {u: u.split("-")[0] for u, _, _ in rows}
    train, dev = builder.in_domain_dev(rows, corpus_of, {"ratio": 0.05, "seed": 0})
    assert len(dev["a"]) == 5
    assert len(dev["b"]) == 1  # at least one row per corpus
    dev_ids = {u for rows_ in dev.values() for u, _, _ in rows_}
    assert not dev_ids & {u for u, _, _ in train}
    assert len(train) + len(dev_ids) == len(rows)


def test_in_domain_dev_ignores_other_corpora():
    params = {"ratio": 0.05, "seed": 0}
    a = _corpus("a", 100)
    alone = builder.in_domain_dev(a, {u: "a" for u, _, _ in a}, params)[1]["a"]
    mixed_rows = _corpus("b", 50) + a
    mixed = builder.in_domain_dev(
        mixed_rows, {u: u.split("-")[0] for u, _, _ in mixed_rows}, params
    )[1]["a"]
    assert alone == mixed
    other = builder.in_domain_dev(
        a, {u: "a" for u, _, _ in a}, {"ratio": 0.05, "seed": 1}
    )
    assert other[1]["a"] != alone


def test_dev_splits_names_both_devs():
    splits = builder.dev_splits()
    ood = [s for s in splits if s.startswith("dev_ood_")]
    in_domain = [s for s in splits if s.startswith("dev_id_")]
    assert len(ood) == 5 and len(in_domain) == 42
    assert {splits[s] for s in in_domain} == set(builder.TRAIN_CORPORA) - {
        splits[s] for s in ood
    }


def test_config_lists_match_the_builder():
    dev = yaml.safe_load((RECIPE / "conf/test_sets/dev.yaml").read_text())
    # `valid` (the out-of-domain dev as one set) first, then one set per corpus.
    assert [t["name"] for t in dev["dataset"]["test"]] == ["valid"] + list(
        builder.dev_splits()
    )
    assert all(t["name"] == t["data_src_args"]["split"] for t in dev["dataset"]["test"])
    eval_names = builder.EVAL_CORPORA + list(builder.EVAL_SPLITS)
    ev = yaml.safe_load((RECIPE / "conf/test_sets/eval.yaml").read_text())
    assert [t["name"] for t in ev["dataset"]["test"]] == eval_names
    parts = []
    for part in ("multidialog", "dusha", "rest", "msppodcast"):
        text = (RECIPE / f"conf/test_sets/eval_{part}.yaml").read_text()
        parts += [t["name"] for t in yaml.safe_load(text)["dataset"]["test"]]
    assert sorted(parts) == sorted(eval_names)
    training = yaml.safe_load((RECIPE / "conf/training.yaml").read_text())
    splits = training["remove_long_short"]["splits"]
    dev_names = list(builder.dev_splits())
    assert splits == ["train", "valid"] + eval_names + dev_names
    assert set(training["remove_long_short"]["manifest_paths"]) == set(splits)


def test_build_manifests_writes_both_devs(tmp_path, monkeypatch):
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"")
    rows = {
        name: {
            "train": [(f"{name}-{i:02d}", str(wav), "happy") for i in range(40)],
            "valid": [],
            "test": [],
        }
        for name in ("a", "b", "h", "e")
    }
    cfg = dict(builder._CFG)
    cfg["validation"] = {
        "method": "held_out_corpora",
        "held_out_corpora": {"corpora": ["h"]},
        "in_domain_dev": {"ratio": 0.05, "seed": 0},
    }
    monkeypatch.setattr(builder, "_CFG", cfg)
    monkeypatch.setattr(builder, "TRAIN_CORPORA", ["a", "b", "h"])
    monkeypatch.setattr(builder, "EVAL_CORPORA", ["e"])
    monkeypatch.setattr(builder, "CORPORA", ["a", "b", "e", "h"])
    monkeypatch.setattr(builder, "EVAL_SPLITS", {})
    monkeypatch.setattr(
        builder,
        "read_corpus_rows",
        lambda name, splits=builder.CORPUS_SPLITS: {s: rows[name][s] for s in splits},
    )
    builder.build_manifests(tmp_path)

    def ids(name):
        text = (tmp_path / f"manifest/{name}.tsv").read_text()
        return [line.split("\t")[0] for line in text.splitlines()]

    assert sorted(builder.dev_splits()) == ["dev_id_a", "dev_id_b", "dev_ood_h"]
    assert len(ids("dev_id_a")) == 2 and len(ids("dev_id_b")) == 2
    assert ids("dev_ood_h") == ids("valid") and len(ids("valid")) == 40
    train = set(ids("train"))
    assert len(train) == 76
    assert not train & (set(ids("dev_id_a")) | set(ids("dev_id_b")) | set(ids("valid")))
    assert len(ids("e")) == 40
    assert builder.manifests_built(tmp_path)


def _small_recipe(tmp_path, monkeypatch, eval_splits):
    wav = tmp_path / "x.wav"
    wav.write_bytes(b"")
    rows = {
        name: {
            "train": [(f"{name}-{i:02d}", str(wav), "happy") for i in range(20)],
            "valid": [],
            "test": [],
        }
        for name in ("a", "b")
    }
    rows["m"] = {
        "test": [("m-1", str(wav), "sad"), ("m-2", str(wav), "contempt")],
        "test2": [("m-3", str(wav), "neutral")],
    }
    cfg = dict(builder._CFG)
    cfg["validation"] = {
        "method": "held_out_corpora",
        "held_out_corpora": {"corpora": ["b"]},
    }
    monkeypatch.setattr(builder, "_CFG", cfg)
    monkeypatch.setattr(builder, "TRAIN_CORPORA", ["a", "b"])
    monkeypatch.setattr(builder, "EVAL_CORPORA", [])
    monkeypatch.setattr(builder, "CORPORA", ["a", "b", "m"])
    monkeypatch.setattr(builder, "EVAL_SPLITS", eval_splits)
    monkeypatch.setattr(
        builder,
        "read_corpus_rows",
        lambda name, splits=builder.CORPUS_SPLITS: {s: rows[name][s] for s in splits},
    )


def test_build_manifests_writes_eval_splits(tmp_path, monkeypatch):
    _small_recipe(
        tmp_path,
        monkeypatch,
        {"m_test1": ("m", ("test",)), "m_test2": ("m", ("test2",))},
    )
    builder.build_manifests(tmp_path)

    def ids(name):
        text = (tmp_path / f"manifest/{name}.tsv").read_text()
        return [line.split("\t")[0] for line in text.splitlines()]

    # contempt is not one of the seven labels, so m-2 is left out.
    assert ids("m_test1") == ["m-1"]
    assert ids("m_test2") == ["m-3"]
    assert builder.build_settings()["eval_splits"]["m_test2"] == {
        "corpus": "m",
        "splits": ["test2"],
    }
    assert builder.manifests_built(tmp_path)
    (tmp_path / "manifest/m_test2.tsv").unlink()
    assert not builder.manifests_built(tmp_path)


def test_check_roles_rejects_eval_splits_overlap(tmp_path, monkeypatch):
    _small_recipe(tmp_path, monkeypatch, {"a_test": ("a", ("test",))})
    with pytest.raises(ValueError, match="eval_splits"):
        builder.check_roles()


def test_recipe_scores_msppodcast_test1_and_test2():
    assert builder.EVAL_SPLITS == {
        "msppodcast_test1": ("msppodcast", ("test",)),
        "msppodcast_test2": ("msppodcast", ("test2",)),
    }
    assert "msppodcast" not in builder.EVAL_CORPORA + builder.TRAIN_CORPORA
    assert builder._BUILD_ARGS["msppodcast"] == {"splits": ["test", "test2"]}
    builder.check_roles()


def test_dataset_knows_every_test_set():
    from egs3.multidataset_ser_04.cls.dataset import dataset

    names = [
        entry["data_src_args"]["split"]
        for entry in yaml.safe_load((RECIPE / "conf/test_sets/eval.yaml").read_text())[
            "dataset"
        ]["test"]
    ]
    assert "msppodcast_test1" in names and "msppodcast_test2" in names
    paths = dataset._SPLIT_MANIFEST_PATHS
    assert [n for n in names if n not in paths] == []
    eval_dir = dataset._EVAL_MANIFEST_DIR
    assert paths["msppodcast_test2"] == f"{eval_dir}/msppodcast_test2.tsv"


def test_dataset_rejects_an_unknown_split():
    from egs3.multidataset_ser_04.cls.dataset import dataset

    with pytest.raises(ValueError, match="Unknown split 'msppodcast_test3'"):
        dataset.MultidatasetSer04Dataset("msppodcast_test3")
