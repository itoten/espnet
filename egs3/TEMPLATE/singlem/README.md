# SingLEM system

`singlem` pretrains SingLEM, the single-channel EEG foundation model of
Sukhbaatar et al., "SingLEM: Single-Channel Large EEG Model", IEEE Journal of
Biomedical and Health Informatics, 2026
([arXiv 2509.17920](https://arxiv.org/abs/2509.17920),
[code](https://github.com/ttlabtuat/SingLEM)).

## What the system does

SingLEM encodes one EEG channel at a time. A window of one channel at 128 Hz
is cut into 1-second tokens (128 samples) that start every 96 samples; half
of the token embeddings are masked, and the model reconstructs every token,
masked or not.

| stage | what it does |
|---|---|
| `create_dataset` | The recipe's `DatasetBuilder` writes single-channel windows (an omniio blob and one manifest per split). |
| `train` | Fits `SingLEMPretrainModel`. |

Every window has the same length, so batches come from a plain PyTorch
`DataLoader`; there is no `collect_stats` stage.

## Code

- `espnet3/systems/singlem/src/model.py`: the official network, copied
  unchanged from the authors' repository (MIT licence; the header records
  the commit).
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
| sequence length | 16 tokens in every batch (the official `max_seq_len`) |
| learning-rate schedule | cosine over epochs, no warm-up |
| gradient clipping | 1.0 |

## Data a recipe provides

Each item is `{"eeg": float32 array of shape (window,)}`: one channel,
band-passed at 0.5-50 Hz, notch-filtered at the mains frequency, resampled to
128 Hz, with samples above 100 microvolts removed (no window crosses them),
and scaled to microvolts times 1e-2. See `egs3/openbmi/singlem` for an
example.
