# BMI-HDEEG dataset 1 singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on OpenNeuro
[ds004444](https://doi.org/10.18112/openneuro.ds004444.v1.0.1)
(Iwama et al., Sci. Data 10, 385, 2023).
Sensorimotor-rhythm brain-computer interfacing of 30 people; 128 channels and
the reference, 1000 Hz. The article describes several datasets, of which this
is the first.
It is one of the 71 datasets of the SingLEM paper.

## Data Preparation

The dataset is released under CC0 (`dataset_description.json`). Download it as published into
`<dir>/ARCHIVES` and set `IWAMA2023=<dir>`:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004444 <dir>/ARCHIVES \
  --exclude "derivatives/*" --exclude "sourcedata/*"
```

`create_dataset` reads every recording in place, applies the shared
preprocessing (`egs3/TEMPLATE/singlem/README.md`; mains frequency 50 Hz) and
writes the pieces of clean signal to `$IWAMA2023_OUTPUT`, else `data/`. Every 20th
person is held out as `valid`, of which every 20th piece is kept.

`Cz` is the reference and zero throughout, so it is left out.

The EDF files fill up their last second with a constant, and the signal already
moves towards it, by thousands of microvolts, seconds before. The last 5 seconds
of the signal of every recording are left out (`trim_end_seconds`).

## Training

```bash
. ./path.sh
export IWAMA2023=<dir> IWAMA2023_OUTPUT=<output>
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

To pretrain on several datasets together, see `egs3/multidataset_eeg_01/singlem`.
