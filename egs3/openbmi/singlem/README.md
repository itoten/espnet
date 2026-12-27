# OpenBMI singlem recipe

Pretrains SingLEM (see `egs3/TEMPLATE/singlem/README.md`) on every recording
of OpenBMI ([Lee et al., 2019](https://doi.org/10.1093/gigascience/giz002),
GigaDB [10.5524/100542](https://doi.org/10.5524/100542)): the motor-imagery,
ERP and SSVEP tasks of 54 subjects in 2 sessions, 324 `.mat` files.

OpenBMI is one of the 71 datasets of the SingLEM paper and not one of the
three that its downstream evaluation uses, so a model pretrained here can be
evaluated on them without overlap.

## Data Preparation

### Source and licence

The files are the ones the OpenBMI classification recipe uses
(`egs3/openbmi/eegcls`): its `dataset/files.tsv` lists them, its
`dataset/config.yaml` sets where they are kept, and its source code downloads
and records them. Set `OPENBMI` to the corpus directory; the files are kept
under its `ARCHIVES/` as GigaDB publishes them. See that recipe's README for
the download, the provenance sheet (also in `provenance/` here) and the
licence: the DataCite record of the DOI gives the data as CC0 1.0.

### Windows (`build`)

From each `EEG_<TASK>_{train,test}` struct the builder reads the continuous
recording `x` and the resting periods `pre_rest` and `post_rest` (a resting
period repeated in the same file is read once). Each signal is

1. band-pass filtered at 0.5-50 Hz (zero-phase FIR with the defaults of
   `mne.filter.filter_data`; the builder needs `mne`),
2. notch-filtered at 60 Hz, the mains frequency where OpenBMI was recorded,
3. resampled from 1000 Hz to 128 Hz,
4. split, channel by channel, at every sample above 100 microvolts, and
5. cut, inside each clean segment, into sequences of consecutive tokens
   (128 samples every 96 samples): from the start of the segment, groups of
   16 tokens (1568 samples, 12.25 s), then one shorter sequence of the rest
   if it holds at least 2 tokens; then multiplied by 1e-2.

The sequences go into one omniio blob,
`omniio/eeg/openbmi/singlem/`, with `sequences.parquet` recording the
subject, session, task, phase, part, channel, start and number of tokens of
each sequence; the manifests carry the number of tokens, which batches are
grouped by. The output
directory is `$OPENBMI_OUTPUT`, else `data/`.

### Split

The nine validation subjects of the classification recipe
(`valid_subjects` in its `dataset/config.yaml`) form `valid`, of which every
20th sequence is kept; the other 45 subjects form `train`.

## Training

```bash
. ./path.sh
export OPENBMI=/path/to/openbmi OPENBMI_OUTPUT=/path/to/output
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

`create_dataset` reads the files in 16 processes (`build_workers` in
`dataset/config.yaml`) and holds every sequence in memory before writing the
blob. Run it once, before `train`, so that the processes of a multi-GPU run do
not repeat it.

## Results

Not yet trained.
