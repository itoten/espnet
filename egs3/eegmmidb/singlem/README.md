# EEG Motor Movement/Imagery Dataset singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OpenNeuro
[ds004362](https://doi.org/10.18112/openneuro.ds004362.v1.0.1)
(Schalk et al., IEEE Trans. Biomed. Eng. 51(6), 1034-1043, 2004).
Motor execution and imagery and two resting runs of 109 people; 64 channels,
160 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0. Download it as published into
`<dir>/ARCHIVES` and set `EEGMMIDB=<dir>`:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004362 <dir>/ARCHIVES \
  --exclude "derivatives/*" --exclude "sourcedata/*"
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 60 Hz) and
writes the pieces of clean signal to `$EEGMMIDB_OUTPUT`, else `data/`. Every 20th person is
held out as `valid`, of which every 20th piece is kept.

## Training

```bash
. ./path.sh
export EEGMMIDB=<dir> EEGMMIDB_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
