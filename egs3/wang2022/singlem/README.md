# Test-retest resting and cognitive state EEG singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OpenNeuro
[ds004148](https://doi.org/10.18112/openneuro.ds004148.v1.0.1)
(Wang et al., Sci. Data 9, 566, 2022).
Rest (eyes open, eyes closed), subtraction, music and memory states of 60
people in three sessions; 61 channels, 500 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0. Download it as published into
`<dir>/ARCHIVES` and set `WANG2022=<dir>`:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004148 <dir>/ARCHIVES \
  --exclude "derivatives/*" --exclude "sourcedata/*"
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 50 Hz) and
writes the pieces of clean signal to `$WANG2022_OUTPUT`, else `data/`. Every 20th person is
held out as `valid`, of which every 20th piece is kept.

## Training

```bash
. ./path.sh
export WANG2022=<dir> WANG2022_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
