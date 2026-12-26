import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from egs3.multidataset_ser_05.cls.dataset import builder
from egs3.multidataset_ser_05.cls.dataset.dataset import MultidatasetSer05Dataset
from egs3.multidataset_ser_05.cls.dataset.tar_audio import (
    format_tar_spec,
    is_tar_spec,
    parse_tar_spec,
    read_tar_audio,
)

RECIPE = Path(__file__).parents[4] / "egs3/multidataset_ser_05/cls"
CLASSES = ["neutral", "happy", "angry", "sad", "surprise", "fear", "disgust"]

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                  | Description                       |
# |--------------------------------------------|-----------------------------------|
# | test_tar_spec_round_trip                   | format/parse/is_tar_spec          |
# | test_parse_tar_spec_rejects_a_path         | A WAV path is not an address      |
# | test_read_tar_audio_resamples_to_16k       | 24 kHz MP3 and WAV members        |
# | test_read_tar_audio_rejects_a_short_tar    | Byte range past the end           |
# | test_index_tar_pairs_mp3_and_json          | Offsets read back the audio       |
# | test_index_tar_rejects_a_lone_member       | MP3 without JSON                  |
# | test_parse_video_id                        | Underscores in the video id       |
# | test_normalize_text                        | Case and punctuation              |
# | test_build_joint_soft                      | Manifests, weights, corpus maps   |
# | test_build_modes_and_hard_labels           | pseudo_only, labeled_only, hard   |
# | test_build_rejects_bad_settings            | Mode, list, label, another dir    |
# | test_build_takes_another_labeled_set       | MSP-style train/valid, contempt   |
# | test_build_rejects_incomplete_labeled_set  | No valid.tsv                      |
# | test_dataset_train_gives_label_prob        | Soft row and one-hot row          |
# | test_dataset_candidates_reads_the_tar      | Unlabeled list                    |
# | test_dataset_candidates_needs_a_list       | Clear error                       |
# | test_goemotions_mapping_covers_28_labels   | Every label has one class         |
# | test_first_token_ids_must_differ           | Shared first token is an error    |


def _load_local(name):
    path = RECIPE / "local" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"ser05_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _audio_bytes(fmt, sample_rate=24000, seconds=1.0):
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    wave = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format=fmt)
    return buf.getvalue()


def _add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _make_tar(path, keys, lone=None):
    with tarfile.open(path, "w") as tar:
        for key in keys:
            _add(tar, f"{key}.json", json.dumps(
                {"text": f" text of {key} ", "duration": 1.0, "dnsmos": 3.4,
                 "speaker": f"{key}_SPEAKER_00"}).encode())
            _add(tar, f"{key}.mp3", _audio_bytes("MP3"))
        if lone:
            _add(tar, lone, b"x")
    return path


def test_tar_spec_round_trip():
    spec = format_tar_spec("/x/EN-B000000.tar", 1536, 2048)
    assert is_tar_spec(spec)
    assert parse_tar_spec(spec) == ("/x/EN-B000000.tar", 1536, 2048)


def test_parse_tar_spec_rejects_a_path():
    assert not is_tar_spec("/x/a.wav")
    with pytest.raises(ValueError, match="Not a tar member"):
        parse_tar_spec("/x/a.wav")


@pytest.mark.parametrize("fmt", ["MP3", "WAV"])
def test_read_tar_audio_resamples_to_16k(tmp_path, fmt):
    tar_path = tmp_path / "a.tar"
    with tarfile.open(tar_path, "w") as tar:
        _add(tar, f"k.{fmt.lower()}", _audio_bytes(fmt))
    with tarfile.open(tar_path) as tar:
        member = tar.getmembers()[0]
    wave = read_tar_audio(format_tar_spec(tar_path, member.offset_data, member.size))
    assert wave.dtype == np.float32 and wave.ndim == 1
    assert abs(len(wave) - 16000) < 1200  # MP3 adds encoder padding
    assert 0.1 < np.abs(wave).max() < 0.5


def test_read_tar_audio_rejects_a_short_tar(tmp_path):
    tar_path = tmp_path / "a.tar"
    tar_path.write_bytes(b"0" * 100)
    with pytest.raises(ValueError, match="read 0 of 10 bytes"):
        read_tar_audio(format_tar_spec(tar_path, 200, 10))


def test_index_tar_pairs_mp3_and_json(tmp_path):
    index = _load_local("index_emilia_yodas")
    tar_path = _make_tar(tmp_path / "EN-B000000.tar", ["EN_ab_c-d_W000001", "EN_xyz_W000002"])
    rows = index.index_tar(tar_path)
    assert [r["key"] for r in rows] == ["EN_ab_c-d_W000001", "EN_xyz_W000002"]
    assert rows[0]["video"] == "ab_c-d" and rows[0]["text"] == "text of EN_ab_c-d_W000001"
    wave = read_tar_audio(format_tar_spec(tar_path, rows[1]["offset"], rows[1]["size"]))
    assert len(wave) > 15000
    (tmp_path / "out").mkdir()  # main() creates it
    name, count, hours = index.write_index((tar_path, tmp_path / "out"))
    assert count == 2 and (tmp_path / "out" / "EN-B000000.parquet").is_file()
    assert index.write_index((tar_path, tmp_path / "out"))[1] == -1


def test_index_tar_rejects_a_lone_member(tmp_path):
    index = _load_local("index_emilia_yodas")
    tar_path = _make_tar(tmp_path / "b.tar", ["EN_a_W000001"], lone="EN_b_W000002.mp3")
    with pytest.raises(ValueError, match="without both"):
        index.index_tar(tar_path)


def test_parse_video_id():
    index = _load_local("index_emilia_yodas")
    assert index.parse_video_id("EN_tKvmUvxYZXI_W000006") == "tKvmUvxYZXI"
    with pytest.raises(ValueError, match="Not an Emilia-YODAS key"):
        index.parse_video_id("nonsense")


def test_normalize_text():
    candidates = _load_local("make_candidates")
    assert candidates.normalize_text("Hello, World! 2") == "helloworld2"


def _source(tmp_path):
    src = tmp_path / "ser04"
    (src / "manifest_filtered").mkdir(parents=True)
    (src / "manifest_filtered" / "train.tsv").write_text(
        "a-1\t/a1.wav\thappy\na-2\t/a2.wav\tsad\nb-1\t/b1.wav\tneutral\n"
        "b-2\t/b2.wav\tangry\nb-3\t/b3.wav\tsurprise\nb-4\t/b4.wav\tfear\n"
        "b-5\t/b5.wav\tdisgust\n"
    )
    (src / "manifest_filtered" / "valid.tsv").write_text("v-1\t/v1.wav\tsad\n")
    (src / "token_list").write_text("\n".join(CLASSES + ["<unk>"]) + "\n")
    pseudo = tmp_path / "pseudo.tsv"
    pseudo.write_text(
        "emiliayodas-EN_x_W1\t/t/a.tar#0+10\thappy\t0.1 0.6 0.1 0.1 0.05 0.03 0.02\n"
        "emiliayodas-EN_y_W2\t/t/a.tar#10+10\tneutral\t0.7 0.1 0.1 0.05 0.03 0.01 0.01\n"
    )
    return src, pseudo


def _env(monkeypatch, tmp_path, src, pseudo, mode="joint", label="soft", out="out"):
    monkeypatch.setenv("MULTIDATASET_SER_04_OUTPUT", str(src))
    monkeypatch.setenv("MULTIDATASET_SER_05_OUTPUT", str(tmp_path / out))
    monkeypatch.setenv("MULTIDATASET_SER_05_MODE", mode)
    monkeypatch.setenv("MULTIDATASET_SER_05_LABEL", label)
    monkeypatch.setenv("MULTIDATASET_SER_05_PSEUDO", str(pseudo))
    return tmp_path / out


def test_build_joint_soft(tmp_path, monkeypatch):
    src, pseudo = _source(tmp_path)
    out = _env(monkeypatch, tmp_path, src, pseudo)
    b = builder.MultidatasetSer05Builder()
    assert b.is_source_prepared() and not b.is_built(recipe_dir=tmp_path)
    b.build(recipe_dir=tmp_path)
    assert b.is_built(recipe_dir=tmp_path)
    rows = (out / "manifest_filtered" / "train.tsv").read_text().splitlines()
    assert len(rows) == 9 and rows[-1].count("\t") == 3
    assert (out / "token_list").read_text().split() == CLASSES + ["<unk>"]
    weights = [float(v) for v in (out / "class_weights").read_text().split()]
    assert weights[1] == pytest.approx(9 / (7 * 2))  # happy: 2 of 9
    corpus2utt = dict(line.split(" ", 1) for line in (out / "corpus2utt").read_text().splitlines())
    assert corpus2utt["emiliayodas"] == "7 8"


def test_build_modes_and_hard_labels(tmp_path, monkeypatch):
    src, pseudo = _source(tmp_path)
    out = _env(monkeypatch, tmp_path, src, pseudo, mode="pseudo_only", label="hard", out="p0")
    # Two of seven classes: no class weight for the others
    with pytest.raises(ValueError, match="no training example"):
        builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    every = tmp_path / "every.tsv"
    every.write_text("".join(
        f"emiliayodas-EN_x_W{i}\t/t/a.tar#{i}+1\t{c}\t" + " ".join(
            "0.4" if j == i else "0.1" for j in range(7)) + "\n"
        for i, c in enumerate(CLASSES)))
    out = _env(monkeypatch, tmp_path, src, every, mode="pseudo_only", label="hard", out="p")
    builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    rows = (out / "manifest_filtered" / "train.tsv").read_text().splitlines()
    assert [r.count("\t") for r in rows] == [2] * 7
    out = _env(monkeypatch, tmp_path, src, "", mode="labeled_only", out="l")
    builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    assert len((out / "manifest_filtered" / "train.tsv").read_text().splitlines()) == 7


def test_build_rejects_bad_settings(tmp_path, monkeypatch):
    src, pseudo = _source(tmp_path)
    _env(monkeypatch, tmp_path, src, pseudo, mode="both")
    with pytest.raises(ValueError, match="MODE"):
        builder.read_settings()
    _env(monkeypatch, tmp_path, src, tmp_path / "none.tsv")
    with pytest.raises(ValueError, match="PSEUDO"):
        builder.read_settings()
    bad = tmp_path / "bad.tsv"
    bad.write_text("emiliayodas-x\t/t/a.tar#0+1\tcalm\t1 0 0 0 0 0 0\n")
    _env(monkeypatch, tmp_path, src, bad)
    with pytest.raises(ValueError, match="calm"):
        builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    _env(monkeypatch, tmp_path, src, pseudo, out="o2")
    builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    monkeypatch.setenv("MULTIDATASET_SER_05_LABEL", "hard")
    with pytest.raises(ValueError, match="another data setting"):
        builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)


def test_build_takes_another_labeled_set(tmp_path, monkeypatch):
    src, _ = _source(tmp_path)
    msp = tmp_path / "msp"
    msp.mkdir()
    # Every class needs a training example for the class weights.
    labels = ["angry", "happy", "sad", "surprise", "fear", "disgust", "neutral"]
    rows = [f"msppodcast-{i}\t/m{i}.wav\t{c}\n" for i, c in enumerate(labels)]
    rows.insert(2, "msppodcast-x\t/mx.wav\tcontempt\n")
    (msp / "train.tsv").write_text("".join(rows))
    (msp / "valid.tsv").write_text("msppodcast-9\t/m9.wav\tsad\n")
    out = _env(monkeypatch, tmp_path, src, "", mode="labeled_only", out="m")
    monkeypatch.setenv("MULTIDATASET_SER_05_LABELED", str(msp))
    msb = builder.MultidatasetSer05Builder()
    msb.build(recipe_dir=tmp_path)
    train = (out / "manifest_filtered" / "train.tsv").read_text().splitlines()
    assert [r.split("\t")[0] for r in train] == [f"msppodcast-{i}" for i in range(7)]
    valid = (out / "manifest_filtered" / "valid.tsv").read_text()
    assert valid == "msppodcast-9\t/m9.wav\tsad\n"
    assert (out / "corpus2utt").read_text() == "msppodcast 0 1 2 3 4 5 6\n"
    assert msb.is_built(recipe_dir=tmp_path)
    monkeypatch.delenv("MULTIDATASET_SER_05_LABELED")
    assert not msb.is_built(recipe_dir=tmp_path)


def test_build_rejects_incomplete_labeled_set(tmp_path, monkeypatch):
    src, _ = _source(tmp_path)
    msp = tmp_path / "msp"
    msp.mkdir()
    (msp / "train.tsv").write_text("msppodcast-1\t/m1.wav\thappy\n")
    _env(monkeypatch, tmp_path, src, "", mode="labeled_only")
    monkeypatch.setenv("MULTIDATASET_SER_05_LABELED", str(msp))
    with pytest.raises(ValueError, match="valid.tsv"):
        builder.read_settings()


def test_dataset_train_gives_label_prob(tmp_path, monkeypatch):
    src, pseudo = _source(tmp_path)
    _env(monkeypatch, tmp_path, src, pseudo)
    builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    dataset = MultidatasetSer05Dataset("train", recipe_dir=tmp_path)
    assert len(dataset) == 9 and dataset.labels[-1] == "neutral"
    soft = dataset.label_prob(dataset._rows[7])
    assert soft[1] == pytest.approx(0.6)
    one_hot = dataset.label_prob(dataset._rows[0])
    assert one_hot.tolist() == [0, 1, 0, 0, 0, 0, 0]


def test_dataset_valid_id_joins_the_in_domain_devs(tmp_path, monkeypatch):
    """`valid_id`: every dev_id_<corpus> of multidataset_ser_04, one-hot targets."""
    src, pseudo = _source(tmp_path)
    (src / "manifest_filtered" / "dev_id_b.tsv").write_text("b-9\t/b9.wav\tfear\n")
    (src / "manifest_filtered" / "dev_id_a.tsv").write_text(
        "a-8\t/a8.wav\thappy\na-9\t/a9.wav\tsad\n"
    )
    (src / "manifest_filtered" / "dev_ood_c.tsv").write_text("c-1\t/c1.wav\tsad\n")
    _env(monkeypatch, tmp_path, src, pseudo)
    builder.MultidatasetSer05Builder().build(recipe_dir=tmp_path)
    dataset = MultidatasetSer05Dataset("valid_id", recipe_dir=tmp_path)
    assert dataset.utt_ids == ["a-8", "a-9", "b-9"]
    assert dataset.labels == ["happy", "sad", "fear"]
    assert dataset.label_prob(dataset._rows[2]).tolist() == [0, 0, 0, 0, 0, 1, 0]


def test_dataset_valid_id_needs_the_built_setting(tmp_path, monkeypatch):
    src, pseudo = _source(tmp_path)
    _env(monkeypatch, tmp_path, src, pseudo)
    with pytest.raises(FileNotFoundError):
        MultidatasetSer05Dataset("valid_id", recipe_dir=tmp_path)


def test_dataset_candidates_reads_the_tar(tmp_path):
    tar_path = _make_tar(tmp_path / "EN-B000001.tar", ["EN_a_W000001"])
    with tarfile.open(tar_path) as tar:
        member = [m for m in tar.getmembers() if m.name.endswith(".mp3")][0]
    listing = tmp_path / "shard000.tsv"
    listing.write_text(f"emiliayodas-EN_a_W000001\t{format_tar_spec(tar_path, member.offset_data, member.size)}\n")
    dataset = MultidatasetSer05Dataset("candidates", candidates=listing)
    item = dataset[0]
    assert item["label"] == "neutral" and item["speech"].dtype == np.float32
    assert dataset.utt_ids == ["emiliayodas-EN_a_W000001"]


def test_dataset_candidates_needs_a_list():
    with pytest.raises(ValueError, match="candidates="):
        MultidatasetSer05Dataset("candidates")


def test_goemotions_mapping_covers_28_labels():
    label_text = _load_local("label_text")
    members = [m for group in label_text.EKMAN_MAPPING.values() for m in group]
    assert len(members) == 28 == len(set(members))
    assert set(label_text.EKMAN_MAPPING) == set(CLASSES)


def test_first_token_ids_must_differ():
    label_text = _load_local("label_text")

    class Tok:
        def __init__(self, table):
            self.table = table

        def encode(self, text, add_special_tokens=False):
            return [self.table[text[:2]]]

    distinct = Tok({c[:2]: i for i, c in enumerate(CLASSES)})
    assert label_text.first_token_ids(distinct, CLASSES) == list(range(7))
    with pytest.raises(ValueError, match="share first tokens"):
        label_text.first_token_ids(Tok({c[:2]: 0 for c in CLASSES}), CLASSES)


def _selection_inputs(tmp_path):
    cand = tmp_path / "cand"
    (cand / "shards").mkdir(parents=True)
    ids = [f"emiliayodas-EN_v{i % 3}_W{i}" for i in range(8)]
    pd.DataFrame({
        "utt_id": ids, "path": [f"/t/a.tar#{i}+1" for i in range(8)], "duration": [3600.0] * 8,
    }).to_parquet(cand / "candidates.parquet")
    (cand / "shards" / "shard000.tsv").write_text("".join(f"{u}\t/p\n" for u in ids))
    # neutral x3, happy x2, angry, sad, and a happy row below the confidence floor
    tops = [0, 0, 0, 1, 1, 2, 3, 1]
    for name in ("whisper", "hubert"):
        speech = np.full((8, 7), 0.01)
        speech[7] = 0.14
        for row, top in enumerate(tops):
            speech[row, top] = 0.94 if row < 7 else 0.16
        (tmp_path / name / "shard000").mkdir(parents=True)
        (tmp_path / name / "shard000" / "score.scp").write_text(
            "".join(f"{i} " + " ".join(map(str, speech[i])) + "\n" for i in range(8)))
    text_tops = [0, 0, 0, 1, 4, 2, 3, 1]  # row 4 disagrees
    for name in ("gemma", "gptoss"):
        text = pd.DataFrame({"utt_id": ids})
        for c, label in enumerate(CLASSES):
            text[f"p_{label}"] = [0.94 if t == c else 0.01 for t in text_tops]
        (tmp_path / name).mkdir()
        text.iloc[:4].to_parquet(tmp_path / name / "part000.parquet")
        text.iloc[4:].to_parquet(tmp_path / name / "part001.parquet")
    token_list = tmp_path / "token_list"
    token_list.write_text("\n".join(CLASSES + ["<unk>"]) + "\n")
    return cand, token_list


def test_select_pseudo_labels_end_to_end(tmp_path, monkeypatch):
    select = _load_local("select_pseudo_labels")
    cand, token_list = _selection_inputs(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "x", "--candidates", str(cand / "candidates.parquet"),
        "--speech_dir", str(tmp_path / "whisper"), str(tmp_path / "hubert"),
        "--text", str(tmp_path / "gemma"), str(tmp_path / "gptoss"), "--token_list", str(token_list),
        "--out_dir", str(tmp_path / "out"), "--cap_class", "happy"])
    select.main()
    rows = [line.split("\t") for line in (tmp_path / "out" / "pseudo.tsv").read_text().splitlines()]
    # rules keep neutral x3, happy x1 (row 4 disagrees, row 7 is not confident), angry, sad;
    # the cap (happy's count, 1) keeps one of each
    assert sorted(r[2] for r in rows) == ["angry", "happy", "neutral", "sad"]
    assert [r[0] for r in rows] == sorted((r[0] for r in rows), key=lambda u: int(u.split("W")[1]))
    assert all(abs(sum(map(float, r[3].split())) - 1) < 1e-3 for r in rows)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["counts"]["agreement"] == 7 and summary["counts"]["cap_utts"] == 1
    assert summary["counts"]["after_rules"]["neutral"] == 3


def test_select_geometric_mean_and_seed():
    select = _load_local("select_pseudo_labels")
    p = select.geometric_mean([np.array([[0.0, 1.0]]), np.array([[1.0, 0.0]])])
    assert np.allclose(p, [[0.5, 0.5]])  # both floored at 1e-8
    p_speech = np.tile(np.eye(7)[0] * 0.9 + 0.1 / 7, (10, 1))
    p_speech[9] = np.eye(7)[1] * 0.9 + 0.1 / 7
    a, label, counts = select.select(p_speech, p_speech, CLASSES, 0.7, "happy", 0)
    b, _, _ = select.select(p_speech, p_speech, CLASSES, 0.7, "happy", 0)
    assert counts["selected"]["neutral"] == 1 and len(a) == 2 and (a == b).all()


def test_select_speech_score_mismatch(tmp_path):
    select = _load_local("select_pseudo_labels")
    cand, _ = _selection_inputs(tmp_path)
    (tmp_path / "whisper" / "shard000" / "score.scp").write_text("0 " + " ".join(["0.1"] * 7) + "\n")
    with pytest.raises(ValueError, match="1 rows for 8"):
        select.read_speech_scores(cand / "shards", tmp_path / "whisper", 7)
