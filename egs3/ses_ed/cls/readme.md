# SES-ED speech emotion recognition (single-corpus baseline)

Trains the `cls` system (fine-tuned WavLM Large + attentive statistics pooling + FC
head) on SES-ED alone and scores it on SES-ED's own test split, classifying each
utterance into one of six emotions.

[SES-ED](https://www.kaggle.com/datasets/angeluxarmenta/ses-ed) is an acted
English corpus of 53 university students who read five sentences in six
emotions, `angry`, `disgust`, `fear`, `happy`, `neutral` and `sad`. According to the
Kaggle page, the recordings were made in an acoustically treated classroom with a
facilitator present, and a take was repeated when the quality was judged
insufficient. The release holds 1586 wav files (2.13 hours in total, 3.99 to
5.99 seconds each, 44.1 kHz mono, 16-bit); the file counts match the
number stated on the Kaggle page. The emotion counts are 265 `disgust` and `fear` and 264 each of the other four.

The label is the intended emotion, taken from the file name
`<speaker>_<sentence>_<emotion>_ENG.wav` (speaker 1 to 53, sentence code
`DFA`/`IEO`/`IWW`/`TAI`/`TSI`, emotion code `ANG`/`DIS`/`FEA`/`HAP`/`NEU`/`SAD`);
`dataset/config.yaml` maps the emotion codes to labels. `create_dataset` converts
the recordings to 16 kHz with ffmpeg.

**The sentences are shared with CREMA-D.** Four of the five sentence codes (`DFA`
"Don't forget a jacket", `IEO` "It's eleven o'clock", `IWW` "I wonder what this is
about", `TAI` "The airplane is almost full") carry the same text and the same
code as CREMA-D sentences (the CREMA-D readme lists the 12 sentences with these
codes). The fifth, `TSI`, has the same code but a different text: "The sun is very
bright" here, "The surface is slick" in CREMA-D. This was found by transcribing 8
files per code with Whisper large-v3 (not checked by hand); neither the Kaggle page
nor the files say that the sentences were borrowed. When SES-ED and CREMA-D are
used together, the same texts occur in both corpora.

Three environment variables control where the data lives. The last two are optional
and default to `download/` and `data/` under the recipe.

- `SES_ED` — the directory holding `ses-ed.zip` (kept as Kaggle delivers it, not extracted), or where to download it to
- `SES_ED_OUTPUT` — where the converted audio and manifests are written

## The data

> These counts and observations were made by the recipe author while building this recipe,
> as a practical reference for users. They are not peer-reviewed measurements and should not be
> cited as research results; cite the corpus documentation instead.

Checked on 2026-11-01 against the Kaggle dataset `angeluxarmenta/ses-ed` (downloaded around 2026-10-15). All counts cover every sample in the release, before any filtering by this recipe.

### Access

Kaggle download with a free account and API token.

### Size of the release

| samples | speakers | total hours |
|---|---|---|
| 1,586 | 53 | 2.13 |

How these were counted: every `.wav` in the archive (44.1 kHz mono 16-bit, 3.99 to 5.99 s); hours from the file lengths. Speakers are the 53 speaker numbers in the file names `<speaker>_<sentence>_<emotion>_ENG.wav` (university students; no gender or age information).

### Files per label

| emotion code in the file name | samples | hours |
|---|---|---|
| ANG | 264 | 0.354 |
| DIS | 265 | 0.356 |
| FEA | 265 | 0.356 |
| HAP | 264 | 0.354 |
| NEU | 264 | 0.354 |
| SAD | 264 | 0.354 |

How these were counted: the emotion code of each file name. Hours per label are measured in the same way as the total hours above and summed over the rows of that label.

### Issues in the release

- Four of the five sentence codes (`DFA` "Don't forget a jacket", `IEO` "It's eleven o'clock", `IWW` "I wonder what this is about", `TAI` "The airplane is almost full") carry the same text and the same code as CREMA-D sentences; `TSI` has the same code but a different text ("The sun is very bright" here, "The surface is slick" in CREMA-D). Found by transcribing 8 files per code with Whisper large-v3, not checked by hand; neither the page nor the files say the sentences were borrowed.
- Four speaker-sentence-emotion combinations are missing (one each for speakers 12, 15, 3 and 6). The description mentions five sentences in one place and six in another; the files hold five.
- The speakers appear to be those of SES-SD (same speaker numbers).
- Observation by the recipe author (2026-10-20 at the latest): a listening check found that how clearly the emotion is acted in the voice depends on the speaker; some speakers perform the emotion convincingly and some less so.


## Download

`prepare_source` downloads the zip from
[Kaggle](https://www.kaggle.com/datasets/angeluxarmenta/ses-ed) with the Kaggle CLI
(`kaggle`, which needs an API token from https://www.kaggle.com/settings/api in
`~/.kaggle/access_token` or `$KAGGLE_API_TOKEN`), as `egs3/jlcorpus/cls` does, and
keeps it as Kaggle delivers it (`ses-ed.zip`, not extracted); `create_dataset` reads
the wav files straight from the zip (they may be at any depth inside it). A zip
downloaded by hand also works: put it, unextracted, into `$SES_ED` as `ses-ed.zip`.
Measured on one run:
about 16 seconds to download the 0.4 GB zip with the Kaggle REST API;
`create_dataset`, `remove_long_short` and `prepare_labels` together took about 2
minutes (four recipes were prepared at the same time).

## Splits

The release publishes no partition. Whole speakers are held out so that no speaker
appears in two splits: 11 speakers for test, 5 for valid and 37 for train
(`n_test_groups`, `n_valid_groups`, `split_seed` in `dataset/config.yaml`). The
speakers are drawn with `split_seed: 0` from the speaker numbers, so SES-ED and
SES-SD get the same speaker numbers in each split.

| split | utterances | after `remove_long_short` |
|---|---|---|
| train | 1106 | 1106 |
| valid | 150 | 150 |
| test | 330 | 330 (not filtered) |

## License and citation

The Kaggle page lists the license as ODC Attribution License (ODC-By); attribute
the dataset to its author, Roberto Angel Melendez-Armenta (2025), Kaggle.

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
