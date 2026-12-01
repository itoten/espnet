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
    ev = yaml.safe_load((RECIPE / "conf/test_sets/eval.yaml").read_text())
    assert [t["name"] for t in ev["dataset"]["test"]] == builder.EVAL_CORPORA
    training = yaml.safe_load((RECIPE / "conf/training.yaml").read_text())
    splits = training["remove_long_short"]["splits"]
    dev_names = list(builder.dev_splits())
    assert splits == ["train", "valid"] + builder.EVAL_CORPORA + dev_names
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
    monkeypatch.setattr(builder, "read_corpus_rows", lambda name: rows[name])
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
