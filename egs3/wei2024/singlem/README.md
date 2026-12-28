# ANPHY-Sleep singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OSF [r26fh](https://osf.io/r26fh/)
(Wei et al., Sci. Data 11, 896, 2024).
One night of sleep of 29 people; 83 EEG channels with polysomnography, 1000 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0 1.0 (OSF project). Download its zip files,
unpack them into `<dir>/extracted` and set `WEI2024=<dir>`:

```bash
for f in EPCTL*.zip; do unzip -q "$f" -d <dir>/extracted; done
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 60 Hz) and
writes the pieces of clean signal to `$WEI2024_OUTPUT`, else `data/`. Every 20th
person is held out as `valid`, of which every 20th piece is kept.

The EMG, ECG and EOG channels are left out by name, because there is no
`channels.tsv`. A few files write some electrodes as `F4-` or `F6-Ref`; the
names are kept as they are.

## Training

```bash
. ./path.sh
export WEI2024=<dir> WEI2024_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
