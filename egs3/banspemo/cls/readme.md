# BanSpEmo speech emotion recognition (single-corpus baseline)

Trains the `cls` system (fine-tuned WavLM Large + attentive statistics pooling + FC
head) on BanSpEmo alone and scores it on BanSpEmo's own test split, classifying each
utterance into one of six emotions.

[BanSpEmo](https://data.mendeley.com/datasets/rdwn4bs5ky/1) (a Bangla emotional
speech corpus; arXiv:2312.14020) is acted Bangla speech: 22 non-professional
speakers (11 male, 11 female) each read one set of six sentences (18 speakers read set 1, 4 read set 2; 12 sentences in all) in the six
emotions `angry`, `disgust`, `fear`, `happy`, `sad` and `surprise`. There are 792
recordings (132 per emotion), 1.39 hours in total, each 2.4 to 11.9 seconds
long. There is no `neutral`.

The label comes from the file name,
`ss<set>_s<sentence>_sp<speaker>_<gender>_<emotion>.wav` (e.g.
`ss1_s2_sp13_m_01.wav` is sentence set 1, sentence 2, speaker 13, male,
anger); the emotion codes are 01 anger, 02 disgust, 03 fear, 04 happy, 05 sad
and 06 surprise, as in the paper's Table 5. The recordings are 44.1 or 48 kHz
stereo; `create_dataset` converts them to 16 kHz mono with ffmpeg.

Two environment variables control where the data lives. Both are optional and
default to `download/` and `data/` under the recipe.

- `BANSPEMO` — the directory holding the downloaded archive (`BanSpEmo.zip`, kept as downloaded and not extracted), or where to download it to
- `BANSPEMO_OUTPUT` — where the resampled audio and manifests are written

## The data

> These counts and observations were made by the recipe author while building this recipe,
> as a practical reference for users. They are not peer-reviewed measurements and should not be
> cited as research results; cite the corpus documentation instead.

Checked on 2026-11-01 against the Mendeley Data record `rdwn4bs5ky` version 1 (BanSpEmo; version 2 holds only an added MFCC table, `dataMFCC.xlsx`, and no audio; downloaded around 2026-10-15). All counts cover every sample in the release, before any filtering by this recipe.

### Access

Direct download from Mendeley Data, no sign-in.

### Size of the release

| samples | speakers | total hours |
|---|---|---|
| 792 | 22 | 1.39 |

How these were counted: every `.wav` in the archive (stereo; 44.1 kHz in 432 files and 48 kHz in 360; 2.4 to 11.9 s); hours from the file lengths. Speakers are the 22 speaker numbers in the file names `ss<set>_s<sentence>_sp<speaker>_<gender>_<emotion>.wav` (11 male, 11 female; 18 read sentence set 1 and 4 read set 2).

### Files per label

| emotion code in the file name | read as (paper's Table 5) | samples | hours |
|---|---|---|---|
| 01 | anger | 132 | 0.211 |
| 02 | disgust | 132 | 0.230 |
| 03 | fear | 132 | 0.235 |
| 04 | happy | 132 | 0.238 |
| 05 | sad | 132 | 0.243 |
| 06 | surprise | 132 | 0.230 |

How these were counted: the last field of each file name. The release has no neutral class. Hours per label are measured in the same way as the total hours above and summed over the rows of that label.

### Issues in the release

- Version 2 of the Mendeley record has no audio, only the added MFCC table; the audio is in version 1.


## Download

`prepare_source` downloads the archive that Mendeley Data builds on request
(582 MB) and keeps it as downloaded; `create_dataset` reads the WAV files
straight from it, without extracting them. The corpus is CC BY 4.0. Mendeley publishes no
checksum for it, so completeness is checked by counting the 792 files.

## Splits

The corpus publishes no partition. Utterances are split 70/10/20 at random
within each label (`train_ratio`, `valid_ratio`, `test_ratio`, `split_seed` in
`dataset/config.yaml`). Speakers are not held out, so the splits share all
22 speakers.

| split | utterances |
|---|---|
| train | 558 |
| valid | 78 |
| test | 156 |

## Listening test

The paper reports a perception test with 10 raters (5 men, 5 women; not among the speakers, with acting experience, untrained), each of whom rated every recording: the most frequently chosen emotion equals the intended one for 76.05% of the clips. Only the confusion matrix is in the paper; the ratings are not distributed.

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
