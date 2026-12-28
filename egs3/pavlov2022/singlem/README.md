# Digit span task with EEG singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OpenNeuro
[ds003838](https://doi.org/10.18112/openneuro.ds003838.v1.0.6)
(Pavlov et al., Sci. Data 9, 325, 2022).
Rest and an auditory digit span task. 86 people took part and 65 of them have
EEG: 63 channels, 1000 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0 (`dataset_description.json`). Download it as published into
`<dir>/ARCHIVES` and set `PAVLOV2022=<dir>`:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds003838 <dir>/ARCHIVES \
  --exclude "derivatives/*" --exclude "sourcedata/*" \
  --exclude "*/pupil/*" --exclude "*/ecg/*"
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 50 Hz) and
writes the pieces of clean signal to `$PAVLOV2022_OUTPUT`, else `data/`. Every 20th
person is held out as `valid`, of which every 20th piece is kept.

The signal files are MATLAB v7.3 `.set` files, which `mne` reads only with
`pymatreader` installed (`pip install pymatreader`). Some mark breaks in the
recording; the parts on either side are filtered separately and no piece
crosses a break. The pupil and ECG folders are not needed.

## Training

```bash
. ./path.sh
export PAVLOV2022=<dir> PAVLOV2022_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
