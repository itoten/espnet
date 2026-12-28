# SingLEM system

`singlem` pretrains SingLEM, the single-channel EEG foundation model of
Sukhbaatar et al., "SingLEM: Single-Channel Large EEG Model", IEEE Journal of
Biomedical and Health Informatics, 2026
([arXiv 2509.17920](https://arxiv.org/abs/2509.17920),
[code](https://github.com/ttlabtuat/SingLEM)).

## What the system does

SingLEM encodes one EEG channel at a time. A sequence of one channel at
128 Hz is cut into 1-second tokens (128 samples) that start every 96 samples; half
of the token embeddings are masked, and the model reconstructs every token,
masked or not.

| stage | what it does |
|---|---|
| `create_dataset` | The recipe's `DatasetBuilder` writes single-channel pieces of clean signal (an omniio blob and one manifest per split). |
| `train` | Fits `SingLEMPretrainModel`. |

Sequences hold 2 to 16 tokens. As in the paper (Sec. III-E), the length
varies between batches but not within one: `SameLengthBatchSampler`
(`src/sampler.py`) groups the items by the lengths the dataset reports, under
a plain PyTorch `DataLoader`; there is no `collect_stats` stage. ESPnet's own
samplers sort by length but fill batches across lengths, and the official
network has no padding mask, so they cannot be used.

## Code

- `espnet3/systems/singlem/src/model.py`: the official network, copied
  unchanged from the authors' repository (MIT licence; the header records
  the commit).
- `espnet3/systems/singlem/src/sampler.py`: batches of sequences of one
  length.
- `espnet3/systems/singlem/src/pretrain_model.py`: tokenisation and the
  pretraining loss, which the official repository does not publish. It follows
  Sec. III-D of the paper: a Huber loss over the masked tokens, a Huber loss
  over the unmasked tokens, and a squared error between the 13-50 Hz
  components of the input and the reconstruction.

## Settings the paper does not give

The defaults in `conf/training.yaml` follow the paper (Sec. IV-E: AdamW with
betas 0.9/0.95 and weight decay 0.1, cosine decay from 1e-4 to 1e-6, batch
1024, 16 epochs). The paper does not state the following; the values used
are choices:

| setting | value used |
|---|---|
| weights of the three loss terms | 1, 1, 1 |
| Huber threshold | 1.0 (the PyTorch default) |
| 13-50 Hz filter | zero-phase FFT mask over each token (1 Hz bins at 128 Hz) |
| reduction of the band error of a token | sum over its samples (the squared norm) |
| sequence lengths | 16 tokens, or as many as fit in a shorter clean segment, at least 2 (the paper says only that lengths vary between batches) |
| reduction of the Huber loss of a token | mean over its samples |
| learning-rate schedule | cosine over epochs, no warm-up |
| gradient clipping | 1.0 |

Sequences are drawn at random within a clean segment, as in the paper: the
blob holds pieces of segments (`cut_clean_pieces` in `src/preprocess.py`), and
the training dataset draws a start in a piece each time it reads it.

## Data a recipe provides

Each item is `{"eeg": float32 array of shape (time,)}`: one sequence of one channel,
band-passed at 0.5-50 Hz (zero-phase FIR), notch-filtered at the mains frequency, resampled to
128 Hz, with samples above 100 microvolts removed (no sequence crosses them),
and scaled to microvolts times 1e-2. The dataset also returns each item's
number of tokens from `get_item_lengths()` (for an `OmniIODataset`, a
`length` column in its query), for the batch sampler. See
`egs3/openbmi/singlem` for an example.

## Recipes on BIDS datasets

`src/preprocess.py` holds the preprocessing above and `src/bids.py` a builder
and a dataset for any BIDS dataset in EDF, EEGLAB or BrainVision format, read
with [MNE-Python](https://mne.tools). A recipe adds a `config.yaml` and two
subclasses; see `egs3/eegmmidb/singlem`. The band-pass is MNE's default
zero-phase FIR design; the paper says zero-phase FIR and gives only the band.

Two steps are not in the paper. Both come before the filters:

- a stretch of at least 1 second in which a channel's value does not change
  at all is cut out, and so is a shorter one at either end of a recording. It
  carries no signal (the device was off, or the file was padded: EDF files
  fill up their last second with a constant);
- a recording is split where its file marks a break (EEGLAB's `boundary`).

What lies on either side is filtered separately, so that a jump between the two
does not spread, and no piece runs from one into the other.

`egs3/multidataset_eeg_01/singlem` trains on several datasets together.
