# Bitbrain Open Access Sleep dataset singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OpenNeuro
[ds005555](https://doi.org/10.18112/openneuro.ds005555.v1.1.3)
(Lopez-Larraz et al., OpenNeuro ds005555, 2025).
128 nights of 100 people, each recorded at the same time by a polysomnograph
(6 EEG channels) and a forehead headband (2 channels); 256 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0. Download it as published into
`<dir>/ARCHIVES` and set `BOAS=<dir>`:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds005555 <dir>/ARCHIVES \
  --exclude "derivatives/*" --exclude "sourcedata/*"
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 50 Hz) and
writes the pieces of clean signal to `$BOAS_OUTPUT`, else `data/`. Every 20th person is
held out as `valid`, of which every 20th piece is kept.

The EEG channels are taken by name, because `channels.tsv` types the EOG, EMG
and breathing signals as EEG too. The split is by person (`pid` in
`participants.tsv`), not by night.

## Training

```bash
. ./path.sh
export BOAS=<dir> BOAS_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
