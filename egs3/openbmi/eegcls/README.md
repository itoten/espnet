# OpenBMI eegcls recipe

Classifies each 4-second EEG trial of the OpenBMI motor-imagery task
([Lee et al., 2019](https://doi.org/10.1093/gigascience/giz002), GigaDB
[10.5524/100542](https://doi.org/10.5524/100542)) into `right` or `left` hand
imagery with the `eegcls` system: a [braindecode](https://braindecode.org/)
`Deep4Net` trained from scratch.

The record also holds an ERP (P300 speller) and an SSVEP task from the same
subjects. Each task has its own dataset package under `dataset/` and its own
configs under `conf/`. ERP and SSVEP have their dataset packages (0.8 s and
4 s from the stimulus, `smt` of the files, decimated to 250 Hz) but no configs
yet.

| task | dataset (`data_src`) | configs |
|---|---|---|
| MI | `egs3.openbmi.eegcls.dataset.mi` | `conf/{training,inference,metrics}_mi.yaml` |
| ERP | `egs3.openbmi.eegcls.dataset.erp` | not yet |
| SSVEP | `egs3.openbmi.eegcls.dataset.ssvep` | not yet |

`dataset/source.py` and `dataset/config.yaml` hold what the tasks share: the
download, the record of the files, the split and the output layout;
`dataset/task.py` reads a task's trials and builds its blob, so a task package
only holds its `config.yaml`. The
package `egs3.openbmi.eegcls.dataset` itself re-exports the MI task.

## Data Preparation

### Source and licence

The MI task uses the motor-imagery files: 54 subjects x 2 sessions, 108 `.mat`
files, about 65 GB, plus the record's `readme.txt`. Each file holds a train and
a test phase of 100 trials, so every subject has 400 trials. Each trial is 62
channels at 1000 Hz. `dataset/files.tsv` lists the files and the sizes GigaDB
gives for them; each task fetches only the files whose name ends with its
`file_suffix` (`dataset/mi/config.yaml`), plus `readme.txt`. The list also
holds the 108 ERP files (about 100 GB) and the 108 SSVEP files (about 60 GB)
for the tasks to come.

The DataCite record of the DOI gives the data as CC0 1.0. The data article is
CC BY 4.0; the OpenBMI toolbox (not downloaded) is GPL 3.0. The recordings
were approved by the Korea University Institutional Review Board, with written
informed consent from every participant (data article, "Ethical Approval").
`provenance/openbmi.json` collects these statements in the format of
[data-provenance-check](https://github.com/wavlab-speech/data-provenance-check).

### Download (`prepare_source`)

Set `OPENBMI` to the corpus directory. The files are kept under its
`ARCHIVES/`, exactly as GigaDB publishes them, e.g.
`ARCHIVES/session1/s1/sess01_subj01_EEG_MI.mat`, and are read from there; they
are never extracted or converted in place.

Missing files are downloaded only when a provenance sheet in `provenance/`
covers the download URL with the verdict `ALLOW` or `DOWNLOAD_ONLY`. The
verdict is a person's decision; record it with the tool:

```bash
python3 data-provenance-check/plugin/scripts/provenance_check.py verdict \
    provenance/openbmi.json ALLOW --reason "<why>" --by "<who decided>"
```

Each file is fetched into `${OPENBMI_OUTPUT}/download/`, checked against the
server's Content-Length, copied into `ARCHIVES/`, and read back (the checksum
of the copy must match the download, and the `.mat` file must list the
task's train and test structs, e.g. `EEG_MI_train` and `EEG_MI_test`). The downloaded copy is then removed. Every
file gets one row in `ARCHIVES/DOWNLOADS.tsv` with the columns
`corpus source record name url size checksum licence result date`; rows of
the other tasks' files are kept. `result` is
`ok`, `ok (present)` for a file that was already there, or the error. GigaDB
publishes no checksums, so the MD5 recorded is the one computed on download.
A download is not resumed: an interrupted file is fetched again from the
start.

### Build (`build`)

`OPENBMI_OUTPUT` sets where everything is written (default: `./data`).
The MI `build` reads each trial directly from the `.mat` files, decimates it to 250 Hz
(`scipy.signal.decimate`, which low-pass filters first) and writes all 21,600
trials into one [omniio](https://pypi.org/project/omniio/) blob, not one file
per trial:

```text
${OPENBMI_OUTPUT}/
  omniio/eeg/openbmi/mi/blob_*.bin, metadata.parquet  # trials, (1000, 62) each
  omniio/eeg/openbmi/mi/trials.parquet  # subject, session, phase, label, peak, channels
  manifest/mi/{train,valid,test}.tsv    # id, subject, label
  mi/token_list                         # written by prepare_labels
```

Each trial is stored as a 32-bit PCM WAV item divided by its peak absolute
value, because PCM holds values in [-1, 1]; the peak is kept in
`trials.parquet`, and the dataset multiplies it back, so training sees the
signal in microvolts. Nothing else is applied: no band-pass filter and no
normalisation. The output takes about 5.4 GB.

### Split

The split is fixed and subject independent, the same for every task
(`dataset/config.yaml`). It is fold 0 of a
leave-one-subject-out run with the subjects shuffled by seed 0.

| split | subjects | MI trials |
|---|---|---|
| train | the other 44 | 17600 |
| valid | 3, 12, 27, 31, 33, 34, 43, 46, 49 | 3600 |
| test | 54 | 400 |

All 400 trials of the test subject are scored.

## Commands

Run the three commands separately. Lightning starts extra processes for
multi-GPU training by re-running the original command, so a combined command
would repeat data preparation and inference once per GPU.

```bash
. ./path.sh
export OPENBMI=/path/to/openbmi OPENBMI_OUTPUT=/path/to/output

# 1) Download, build the blob and manifests, label list, statistics
python run.py --stages create_dataset prepare_labels collect_stats \
    --training_config conf/training_mi.yaml

# 2) Train
python run.py --stages train --training_config conf/training_mi.yaml

# 3) Infer and score
python run.py --stages infer measure \
    --training_config conf/training_mi.yaml \
    --inference_config conf/inference_mi.yaml \
    --metrics_config conf/metrics_mi.yaml
```

`NUM_DEVICE` sets the number of GPUs. Training that is slow on a many-core
machine may be thread oversubscription: try `OMP_NUM_THREADS=1`.

## Results

### MI: Deep4Net, fixed split

Configs: `conf/training_mi.yaml`, `conf/inference_mi.yaml`, `conf/metrics_mi.yaml`.

| setting | GPUs | epochs | WA (%) | UA (%) | MacroF1 (%) |
|---|---|---|---|---|---|
| Deep4Net, fixed split, seed 20200205 | 3 | 200 | 70.25 | 70.25 | 70.21 |

Single run. Test set: all 400 trials of subject 54 (200 left, 200 right).
Checkpoint: average of the best 1 by validation loss (epoch 101 of 200).

This result was obtained on 2026-10-05 with an earlier version of the recipe,
which stored each trial as a `.npy` file, and an older ESPnet. It has not been
reproduced with the current data preparation. No pretrained model is
published.
