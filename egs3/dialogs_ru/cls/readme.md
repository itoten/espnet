# Dialogs speech emotion recognition (single-corpus baseline)

Trains the `cls` system (fine-tuned WavLM Large + attentive statistics pooling + FC
head) on Dialogs alone and scores it on Dialogs' own test split, classifying each
utterance into one of its 12 labels.

[Dialogs](https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations)
is a studio-quality corpus of expressive, conversational Russian speech, recorded
by three professional theatre actors (two female, one male) performing scripted
dialogs face to face. It was built for dialog-oriented and emotional
text-to-speech. The dataset card states 11,796 utterances (20.6 hours, 44.1 kHz,
16-bit) and 12 "style/emotion" labels per utterance, in the `emotion` column of
the pipe-delimited split files `train.csv`, `val.csv` and `test.csv`.

According to the paper (Sec. 3.4), the labels were given after recording by
crowd workers on Yandex Tasks: three annotators judged each utterance, the
majority label was taken, and when all three differed the globally least
frequent of their labels was chosen, to favour rare styles. The individual
judgements are not released, so it is not known which utterances were decided
by this tie rule. The scripts were written with the help of GPT-3.5 and the
actors were free to improvise on them (Sec. 3.1).

The recipe keeps all 12 labels of the `emotion` column as they are written in the
split files: `neutral`, `happy`, `surprise`, `sad`, `angry`, `disgust`, `fear`,
`arrogance`, `laughing`, `poem`, `sgorogovrki` and `whisper`. The tongue-twister
label is spelled `sgorogovrki` (a transliteration of the Russian word) in the
split files, not `tongue-twister` as on the card; the recipe keeps the spelling
of the files. An unknown label stops the build with an error.

`create_dataset` converts the recordings to 16 kHz mono with ffmpeg.

Two environment variables control where the data lives. Both are optional and
default to `download/` and `data/` under the recipe.

- `DIALOGS_RU` — the directory holding `dialogs_ru_001.tar` (the release packed into one tar), or where to download and pack it to
- `DIALOGS_RU_OUTPUT` — where the converted audio and manifests are written

## Download

`prepare_source` downloads `wavs/*.wav`, the three split files, `README.md` and
`LICENSE.md` from Hugging Face at a pinned commit
(`a74ff44d8d27ca3d21098ea3ed4d31a32923fbdd`) with `huggingface_hub.snapshot_download`;
no login is needed. The audio takes several GB. `metadata.csv` (all splits in one
file) and `preview.parquet` (60 sample clips) are not needed and not downloaded.
The files are downloaded into a staging folder; since the release is about
10,000 single files, they are then packed into one uncompressed tar,
`dialogs_ru_001.tar`, with members named by their repository path
(`wavs/<name>.wav`, `train.csv`, ...), and the staging folder is removed.
`create_dataset` reads the recordings from the tar without extracting it. Files
already in the staging folder are not fetched again, so an interrupted download
can be resumed by running `prepare_source` again.

## The data

> These counts and observations were made by the recipe author while building this recipe,
> as a practical reference for users. They are not peer-reviewed measurements and should not be
> cited as research results; cite the corpus documentation instead.

Checked on 2026-11-18 against the Hugging Face dataset `langswap/dialogs-ru-emotional-conversations` (repository revision `a74ff44d8d27ca3d21098ea3ed4d31a32923fbdd`, last modified 2026-10-12). All counts cover every file in the release, before any filtering by this recipe.

### Access

Hugging Face, direct download, no sign-in.

### Size of the release

| utterances listed | utterances with audio | speakers | hours of audio |
|---|---|---|---|
| 11,796 | 9,996 | 3 | 17.42 |

How these were counted: rows of `train.csv` (11,428), `val.csv` (180) and `test.csv` (188); files under `wavs/` (every one is listed in a split file); hours from the WAV headers (0.41 to 36.73 s). All are 44.1 kHz mono. Speakers are the `speaker_id` values `M`, `S` and `D`.

### Files per label

| `emotion` column | files with audio | hours |
|---|---|---|
| neutral | 5,264 | 9.023 |
| happy | 2,603 | 4.972 |
| surprise | 716 | 1.121 |
| sad | 389 | 0.813 |
| angry | 181 | 0.266 |
| disgust | 152 | 0.247 |
| fear | 105 | 0.130 |
| poem | 187 | 0.131 |
| laughing | 151 | 0.261 |
| arrogance | 115 | 0.187 |
| sgorogovrki | 81 | 0.177 |
| whisper | 52 | 0.091 |

How these were counted: the `emotion` column of the split files, for the files present under `wavs/`. Hours per label are measured in the same way as the total hours above and summed over the files of that label.

### Issues in the release

- The audio of 1,800 listed utterances is missing: 1,742 of `train.csv` (1,664 with an emotion label, mostly neutral 961 and happy 440), 32 of `val.csv` and 26 of `test.csv`. `wavs/` holds 9,996 files. The split files' `duration` column puts the missing audio at 3.2 hours. The recipe skips these utterances.
- The dataset card calls one label `tongue-twister`; the split files spell it `sgorogovrki`.
- `masha_sveta_part10_1765` and `masha_sveta_part10_1821` (both neutral, same transcript, both in train) have byte-identical content; the second is listed in `duplicate_ids`.
- The labels were changed after the first upload: the repository commit `00331bcbd9` (2026-06-15, "apply emotion_final relabel (12 styles, drop yawn)") changed the `emotion` of 2,402 of the 11,796 utterances, compared with the files of commit `bf2303eb62` just before it. The largest changes were neutral to happy (550), happy to neutral (238), surprise to happy (183), surprise to neutral (160) and neutral to sad (112); the 51 utterances labelled `yawn` were moved to other labels. The repository gives no reason or procedure for the change. This recipe uses the labels after it.


## Splits

The published split is used as it is, with `val` as the validation set. The
dataset card gives 11,428 / 180 / 188 utterances for train / validation / test
and says that validation and test were drawn stratified, five utterances per
speaker per label. All three speakers appear in every split, so the split is
not speaker-independent, and validation and test are small. The utterances
without audio in the release (see "The data") are skipped:

| split | listed in the split file | used by this recipe |
|---|---|---|
| train | 11,428 | 9,686 |
| valid | 180 | 148 |
| test | 188 | 162 |

`remove_long_short` drops train and valid clips outside 0.2 to 30 s; test stays
unfiltered.

## License and citation

OpenRAIL (see `LICENSE.md` of the dataset): use, modification, redistribution and
commercial use are allowed, subject to the use restrictions listed in the license.
Please cite:

```
@inproceedings{shigabeev2026dialogs,
  title     = {Dialogs: A Studio-Quality Expressive Conversational Russian Speech Corpus for Dialog Assistants},
  author    = {Shigabeev, Ilya and Latyshev, Ilya},
  booktitle = {Proc. Interspeech},
  url       = {https://arxiv.org/abs/2607.14310},
  year      = {2026}
}
```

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
