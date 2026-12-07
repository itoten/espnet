# Polish Speech Emotions speech emotion recognition (single-corpus baseline)

Trains the `cls` system (fine-tuned WavLM Large + attentive statistics pooling + FC
head) on this corpus alone and scores it on its own test split, classifying each
utterance into one of three emotions.

[Emotions in Polish speech recordings](https://doi.org/10.34808/h46c-hb44)
(Marzena Mięsikowska; published on MOST Wiedzy)
is acted Polish speech by five men aged 21 to 23. Each says six words (`nie`,
`oddaj`, `podaj`, `stop`, `tak`, `trzymaj`) five times in each of three emotions,
`angry`, `fear` and `neutral`: 450 recordings, 150 per emotion, 0.11 hours. Each
is 0.48 to 1.63 seconds long. There is no `disgust`, `happy`, `sad` or
`surprise`.

The label comes from the file name,
`<speaker>.<emotion>_<word>_<take>.wav` (e.g. `m1.a_nie_1.wav`); the emotion
codes are a (anger), s (fear) and n (neutral), as listed in the record's
description. The recordings are 44.1 kHz mono; `create_dataset` resamples them
to 16 kHz.

Two environment variables control where the data lives. Both are optional and
default to `download/` and `data/` under the recipe.

- `POLISHEMO` — the directory holding `Speech_emotions.zip` (kept as downloaded and not extracted), or where to download it to
- `POLISHEMO_OUTPUT` — where the converted audio and manifests are written

## The data

> These counts and observations were made by the recipe author while building this recipe,
> as a practical reference for users. They are not peer-reviewed measurements and should not be
> cited as research results; cite the corpus documentation instead.

Checked on 2026-11-01 against the MOST Wiedzy record `10.34808/h46c-hb44` (Emotions in Polish speech recordings, created in 2019 and published in 2020; downloaded around 2026-10-15). All counts cover every sample in the release, before any filtering by this recipe.

### Access

Direct download from MOST Wiedzy, no sign-in.

### Size of the release

| samples | speakers | total hours |
|---|---|---|
| 450 | 5 | 0.11 |

How these were counted: every `.wav` in the archive (44.1 kHz mono 16-bit, 0.48 to 1.63 s); hours from the file lengths. Speakers are `m1` to `m5` in the file names `<speaker>.<emotion>_<word>_<take>.wav` (five men aged 21 to 23). Each recording is a single word (`nie`, `oddaj`, `podaj`, `stop`, `tak`, `trzymaj`).

### Files per label

| emotion code in the file name | read as (record description) | samples | hours |
|---|---|---|---|
| a | anger | 150 | 0.038 |
| s | fear | 150 | 0.031 |
| n | neutral | 150 | 0.037 |

How these were counted: the letter before the underscore in each file name (five speakers x six words x five takes per emotion). The release has no disgust, happy, sad or surprise class. Hours per label are measured in the same way as the total hours above and summed over the rows of that label.

### Issues in the release

- Four pairs of files have byte-identical content: the same speaker, emotion and word in different takes (`m1.n_oddaj_2` and `_3`, `m1.n_tak_4` and `_5`, `m2.a_nie_3` and `_4`, `m4.a_oddaj_4` and `_5`).


## Download

`prepare_source` downloads the archive (`Speech_emotions.zip`, 28 MB) from MOST
Wiedzy Open Research Data, licensed CC BY 4.0, and keeps it as downloaded;
`create_dataset` reads the recordings straight from it, without extracting. The
record publishes no checksum, so the download is checked by its byte size and the
number of recordings (450).

## Splits

The corpus publishes no partition. Utterances are split 70/10/20 at random
within each label (`train_ratio`, `valid_ratio`, `test_ratio`, `split_seed` in
`dataset/config.yaml`). Speakers are not held out.

| split | utterances |
|---|---|
| train | 315 |
| valid | 45 |
| test | 90 |

## Quick start

Run the three commands separately. With several GPUs, `train` starts one
process per GPU by re-running its own command, so any other stage listed in the
same command would run once per GPU as well.

```bash
python run.py --stages create_dataset remove_long_short prepare_labels \
    collect_stats --training_config conf/training.yaml
python run.py --stages train \
    --training_config conf/training.yaml
python run.py --stages infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

**Duplicates.** 4 recording(s) are byte-identical to another one (one per group is kept). They are listed in `duplicate_ids` and are dropped only when `exclude_duplicates` in `dataset/config.yaml` is `true` (default `false`).
