# COG-BCI database singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on Zenodo
[7413650](https://doi.org/10.5281/zenodo.7413650), version 4
(Hinss et al., Sci. Data 10, 85, 2023).
Rest and four cognitive tasks (vigilance, flanker, n-back, MATB) of 29 people in
three sessions; 62 or 63 EEG channels, 500 Hz.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC BY 4.0 (Zenodo record). Download its zip files,
unpack them into `<dir>/extracted` and set `HINSS2023=<dir>`:

```bash
for f in sub-*.zip; do unzip -q "$f" -d <dir>/extracted; done
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 50 Hz) and
writes the pieces of clean signal to `$HINSS2023_OUTPUT`, else `data/`. Every 20th
person is held out as `valid`, of which every 20th piece is kept.

The files are not named as BIDS has it and there is no `channels.tsv`. The
channel `ECG1` is left out by name. `Cz` was not recorded for the first nine
people.

## Training

```bash
. ./path.sh
export HINSS2023=<dir> HINSS2023_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
