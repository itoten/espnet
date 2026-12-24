# Multi-dataset speech emotion recognition (multidataset_ser_04)

Experiment `multidataset_ser_04` trains speech emotion recognition models on
corpora whose license allows commercial use and measures them on corpora never
seen in training (out of domain). It follows `multidataset_ser_03`, with these
changes:

- **More corpora.** Seven corpora were added: two for training (beat,
  santaliesc) and five for evaluation (dialogs_ru, ears, emo_emilia, emota,
  vesus).
- **Two development sets.** An out-of-domain dev (five training corpora held
  out whole, as before, chosen again), which training validates on and which
  chooses the weights, and an in-domain dev (5 % of every corpus that is
  trained on), scored per corpus for reference (see "Development sets and
  choosing the weights").
- **Eight models.** Four pre-trained encoders, each fine-tuned (Whisper:
  adapted with LoRA) or frozen, with Vox-Profile's head (three pointwise
  convolutions, the mean over the valid frames and two linear layers).
- **Defaults.** No data augmentation, corpus up-sampling with beta 0.5, peak
  lr 1e-4, 20 epochs, validated every epoch. Batches are never cut to their
  shortest utterance (`max_train_crop: 0`).

The encoder is chosen with `MULTIDATASET_SER_04_FRONTEND`
(`conf/frontend/<name>.yaml`), for training and inference alike:

| Frontend | Encoder | What learns | The head reads |
|---|---|---|---|
| `hubert_large_ft` / `hubert_large_frozen` | HuBERT Large (`facebook/hubert-large-ll60k`) on the waveform | the whole encoder, its convolutional feature encoder included / nothing | a learned weighted sum of all 25 hidden states, the last after the final layer normalisation |
| `wavlm_large_ft` / `wavlm_large_frozen` | WavLM Large (`microsoft/wavlm-large`) on the waveform | as above | as above |
| `whisper_large_v3_lora` / `whisper_large_v3_frozen` | Whisper-large-v3's encoder (`openai/whisper-large-v3`) on 128-dim log-mel, padded to 30 s | LoRA adapters (rank 16, alpha 1) on the feed-forward layers of layers 17 to 31, as in Vox-Profile / nothing | the last layer |
| `emotion2vec_plus_large_ft` / `emotion2vec_plus_large_frozen` | emotion2vec+ large (`emotion2vec/emotion2vec_plus_large`, loaded through FunASR) on the waveform | the whole encoder / nothing | a learned weighted sum of the input to its 8 blocks and each block's output |

In every case the weighted sum (if any) and the head learn. LayerDrop and the
encoders' own time masking are off (the `specaug_builtin` augmentation turns
the masking back on). The waveform encoders standardise each waveform on its
own (ESPnet's `UtteranceMVN`). `conformer` (a Conformer trained from scratch on
log-mel, `conf/training_conformer.yaml`) is kept as a lower bound without
pre-training.

It uses the 72 corpora that the dataset filter of ser_dataset_db keeps for
`multidataset_ser_01` (`local/dataset_filtering/output/multidataset_ser_01/`,
generated 2026-11-09 from DB commit 3ff353c) and the seven added on
2026-11-27. They are listed in `dataset/config.yaml`; one of them is on hold
(see below), so 78 are prepared. Every corpus is downloaded and converted by
its own `egs3/<corpus>/cls` recipe; corpora already prepared for another
recipe are reused as they are.

## Training, development and evaluation data

| Role | Corpora |
|---|---|
| Training | 42 corpora whose license allows commercial use with no share-alike condition, less 5 % of each (the in-domain dev) |
| Out-of-domain dev | 5 more such corpora, held out whole: javanese_ser_2black0, resd, saraiki_ser, thorsten, uftbesd |
| In-domain dev | 5 % of each of the 42 training corpora, at random |
| Evaluation, one test set per corpus | the 31 others: aesdd, brytserc, cafe, cbesd, cremad, dailytalk, dialogs_ru, dusha, ears, emo_emilia, emospeech_keywords, emota, emotiontalk, emovdb, jnv, jvnv, legov2, mcaespps, meld, multidialog, nemo, nonverbaltts, pavoque, ravdess, shemo, tess, thaiser, turevdb, utemo, vesus, vivae |
| Evaluation, one test set per partition | MSP-Podcast's Test1 and Test2 (msppodcast_test1, msppodcast_test2); its Train and Development partitions are not used |

The 47 corpora that may be trained on hold 320,282 utterances (518.6 hours)
with one of the seven labels and 0.5 to 30 s long; the out-of-domain dev holds
6,434 of them (6.7 hours). eNTERFACE'05 (MIT) is left out while its site is
down.

MSP-Podcast's two public test partitions are scored apart because they were
drawn differently: Test1 by the corpus's emotion retrieval, as its training
data was, and Test2 from every speaking turn of 117 podcasts without it, so
that most of its labels are neutral (Busso et al., The MSP-Podcast corpus,
Section V-A).

- **Roles.** Training uses the corpora whose license allows commercial use and
  puts no condition on what is made from them (CC0, CC BY, MIT, Apache,
  ODC-By), so that the trained model can be released under any license.
  Every other corpus is used for evaluation only: non-commercial and
  research-only licenses, and those with a share-alike condition, which are
  treated the same way (CC BY-SA: cbesd, dailytalk, jnv, jvnv, thaiser;
  Dusha's own license, a modified CC BY-SA; GPL-3.0: meld; ODbL: cremad), and
  licenses with use restrictions (OpenRAIL: dialogs_ru). The licenses are
  those recorded in ser_dataset_db (discussion 0003). The lists are
  `train_corpora` and `eval_corpora` in `dataset/config.yaml`; every corpus
  must have exactly one role.
- **Every split of a corpus is used.** Each corpus recipe's `train`, `valid`
  and `test` manifests are read unfiltered and pooled.
- **Duration.** `remove_long_short` keeps the utterances of 0.5 to 30 s, in
  training, validation, every development set and every evaluation set alike
  (`manifest_filtered/`). Some evaluation corpora hold clips of a few
  milliseconds, too short for the encoders, and others of several minutes.
- **Labels.** Only seven classes are used, in training and evaluation alike:
  neutral, happy, sad, angry, fear, surprise and disgust (`labels`). A row
  with any other label (calm, boredom, contempt, RASA's text styles, ...) is
  left out of every manifest; the build log counts them per corpus and label.
  An evaluation corpus that lacks some of the seven is scored over the ones it
  has. `label_map` renames labels that plainly mean one of the seven: RASA's
  `anger` becomes `angry`, EmoGator's `surprise_negative` and
  `surprise_positive` become `surprise`, LEGOv2's `slightly_angry` and
  `very_angry` become `angry`, EARS's `sadness` becomes `sad`.
- **Out-of-domain dev** (`validation.method: held_out_corpora`). Five training
  corpora are held out whole and never trained on, so that this dev measures
  what evaluation measures: performance on corpora the model has never seen.
  They were chosen from the 47 by a fixed rule without random numbers.
  Candidates are acted or read speech (corpora with spontaneous or elicited
  speech, whose labels are less reliable as a measure, are left out), not
  taken from film or TV, and of at least 1,000 rows (emogator, ses_ed and
  ses_sd were also left out of the candidates). Among the sets of five whose
  rows hold all seven labels and are at most 10 % of the training rows, the
  knee of the trade-off between the balance of the labels (coefficient of
  variation of the label counts) and the balance of the corpus sizes
  (effective number of corpora) was taken. No evaluation corpus is used.
  Holding them out removes Javanese, Russian and Saraiki from training.
- **In-domain dev** (`validation.in_domain_dev`). 5 % of the rows of each of
  the 42 corpora that are trained on, chosen uniformly at random by `seed` (0),
  the corpus name and its rows only, regardless of speakers (so a speaker of
  the dev is usually also trained on), and taken out of training. It measures
  how well the training corpora themselves are learned.
- Other validation methods (`random_per_corpus`, `corpus_valid_split`) are
  kept in `dataset/builder.py` (`VALIDATION_METHODS`); with them there is no
  out-of-domain dev.

`create_dataset` writes, under `$MULTIDATASET_SER_04_OUTPUT`,
`manifest/train.tsv`, `manifest/valid.tsv` (the out-of-domain dev, all five
corpora), `manifest/<eval corpus>.tsv`, one manifest per development set
(`manifest/dev_ood_<corpus>.tsv`, `manifest/dev_id_<corpus>.tsv`), and the
settings they were built with to `manifest/build_settings.json`. If the
roles, labels or validation settings change, the next `create_dataset`
rewrites the manifests.

## Model and training

Shared (`conf/training.yaml`, `conf/training_hubert_large.yaml`, which every
pre-trained frontend uses): Vox-Profile's head (`head_type: pointwise_conv`,
256 filters, dropout 0.1); cross-entropy weighted by inverse class frequency;
AdamW (weight decay 0.01) with TristageLR (warm-up over the first 10 % of the
updates, hold for 40 %, decay over the last 50 %); gradient clipping at 5;
one GPU, bf16 mixed precision, `torch.compile` and SDPA attention wherever the
encoder allows; 20 epochs by default (`MULTIDATASET_SER_04_EPOCHS`), with no
early stopping. Inference runs in fp32.

Batches hold up to 21 minutes of audio (padding included) per update. Where
that does not fit in a GPU (141 GB), smaller batches are accumulated
(`MULTIDATASET_SER_04_BATCH_BINS`, `MULTIDATASET_SER_04_ACCUM_GRAD`):

| Frontend | Batch | Updates |
|---|---|---|
| `wavlm_large_ft` | 6,720,000 samples (7 min) | 3 batches per update |
| `emotion2vec_plus_large_ft` | 10,080,000 samples (10.5 min) | 2 batches per update |
| `whisper_large_v3_*` | 21 min and at most 512 utterances (`MULTIDATASET_SER_04_MAX_BATCH_SIZE=512`): Whisper pads every utterance to 30 s, so a batch costs its number of utterances | 1 |
| the others | 21 min | 1 |

`lr_schedule.max_steps` counts the optimizer updates of the whole run: the
number of epochs times the updates of one epoch (see "Epochs and updates"
below). Set `MULTIDATASET_SER_04_MAX_STEPS` together with
`MULTIDATASET_SER_04_EPOCHS` and the batch.

Set `MULTIDATASET_SER_04_LR` to try another peak lr and
`MULTIDATASET_SER_04_SEED` to train with another seed.

## Development sets and choosing the weights

Training validates every epoch on `valid`, the five out-of-domain corpora
pooled (ESPnet3, like ESPnet2, takes one validation set). The five corpora are
of about the same size and each is about balanced over its classes, so the
accuracy over the pooled utterances is the measure. ESPnet3 keeps the five
checkpoints with the best validation accuracy and writes their average,
`exp/<tag>/valid.acc.ave_5best.pth`: the weights the results use (and the
default of `MULTIDATASET_SER_04_WEIGHTS`).

`MULTIDATASET_SER_04_TEST_SETS=dev` scores the development sets of
`conf/test_sets/dev.yaml` into `exp/<tag>/inference_dev/<weights>/`: `valid`
as one set (its accuracy compares runs with each other), the out-of-domain
dev per corpus (`dev_ood_<corpus>`) and the in-domain dev per corpus
(`dev_id_<corpus>`, 5 % of each training corpus, taken out of training). The
evaluation corpora are never used to choose anything.

## Data augmentation

Chosen with `MULTIDATASET_SER_04_AUGMENT` (`conf/augment/<name>.yaml`; none
by default), in training only. Speed perturbation runs in ESPnet2's
`CommonPreprocessor`; SpecAugment is ESPnet2's `SpecAug`.

| Name | What |
|---|---|
| `speed` | speed perturbation (0.9 or 1.1) on two thirds of the utterances |
| `specaug_logmel` | SpecAugment on the log-mel features, with the settings most ESPnet2 Conformer recipes use (time warping, two frequency masks of up to 30 bins, two time masks of up to 40 frames) |
| `specaug_hubert` | HuBERT's own masking, with the values of fairseq's HuBERT fine-tuning example (`base_10h`) |
| `specaug_builtin` | the time masking built into HuBERT and WavLM, at their defaults (`mask_time_prob: 0.075`, `mask_time_length: 10`); a frozen encoder runs in evaluation mode, where it does nothing |
| `specaug_whisper` | SpecAugment on the Whisper frontends' log-mel features (30-second window), with the settings of ESPnet2's Whisper recipes (time warping, two frequency masks of up to 40 bins, five time masks of up to 12 % of the window) |
| `specaug_emotion2vec` | the fine-tuned emotion2vec+ model's own time masking, at the values of `specaug_builtin` (`mask_time_prob: 0.075`, `mask_time_length: 10`); the frozen frontend refuses it |

## Up-sampling small corpora

`MULTIDATASET_SER_04_SAMPLER=corpus_pow050` (the default; also
`corpus_pow075`, `corpus_pow025`, `corpus_pow000`) draws each epoch corpus by
corpus, with each corpus's share of the audio raised to the power beta, so
that small corpora are seen more often; `numel` turns it off. It needs
`${MULTIDATASET_SER_04_OUTPUT}/corpus2utt`, written by
`local/make_corpus2utt.sh ${MULTIDATASET_SER_04_OUTPUT}` after
`remove_long_short`.

## What `create_dataset` does

For each corpus in turn, it calls the corpus recipe's `DatasetBuilder`:
`prepare_source` downloads the corpus and `build` writes the 16 kHz audio and
manifests. A corpus already prepared is skipped, so the stage can be run again
after a failure. When every corpus is ready, this recipe's own merged
manifests are written (see above); with `MULTIDATASET_SER_04_ONLY` set they
are not.

- **One corpus at a time**, so that no server receives many downloads at once.
- **Retries.** A network error that can pass (connection reset, timeout, HTTP
  5xx/408/429, a failed `git` or `kaggle` call) is retried after 60 s, then
  120 s and 240 s (`retry` in `dataset/config.yaml`). HTTP 4xx, an untrusted or
  expired server certificate, a missing token and the like fail at once.
- **A failure does not stop the others.** The stage ends with a summary of the
  corpora that are ready and, for each one that is not, its error; it then
  fails, so the run shows that something is missing.

Downloading all 78 takes hours and needs no GPU; run it where long network
transfers and CPU-heavy audio conversion are allowed.

## Where the data goes

Each corpus keeps the locations of its own recipe, set by two environment
variables named after it (see each `egs3/<corpus>/cls/readme.md`):

- `<CORPUS>` — the downloaded corpus, or where to download it to
  (e.g. `RAVDESS`); default `download/` under that corpus's recipe
- `<CORPUS>_OUTPUT` — where the converted audio and manifests are written
  (e.g. `RAVDESS_OUTPUT`); default `data/` under that corpus's recipe

The variable name is the corpus name in upper case. No audio is copied into
this recipe: the merged manifests point at the files the corpus recipes wrote.

One more variable belongs to this recipe:

- `MULTIDATASET_SER_04_OUTPUT` — where this recipe writes its stage logs, its
  merged manifests, the label list and the class weights; default `data/`
  under this recipe. Use a different place from the other `multidataset_ser_*` recipes:
  the corpora and the development sets differ, so the merged manifests differ.

## Requirements

Tools some corpus recipes and frontends call:

| Tool | Needed by |
|---|---|
| `cryptography` (Python) | aesdd (MEGA) |
| `git-lfs`, after `git lfs install` | cremad |
| `bsdtar` (libarchive) | oreau (RAR) |
| `kaggle` (Python package; some builds also need `six`) | baser, cbesd, emospeech_keywords, eseravd, jlcorpus, saraiki_ser, ses_ed, ses_sd, telugu_emotion_kaggle |
| `ffmpeg` | most recipes |
| `funasr` (Python) | the `emotion2vec_plus_large_*` frontends |
| `loralib` (Python) | `whisper_large_v3_lora` |

Accounts and tokens:

- **Kaggle** (the 9 corpora above): a free account and an API token from
  https://www.kaggle.com/settings/api, in `~/.kaggle/access_token` or
  `$KAGGLE_API_TOKEN`.
- **Hugging Face, gated** (emotiontalk and rasa): see below. emota is gated
  too, with a form (name, affiliation, country, intended use) and its own
  license to accept; see `egs3/emota/cls/readme.md`.
- **VESUS** cannot be downloaded by a script: request it with the form named
  in `egs3/vesus/cls/readme.md` and put `VESUS.zip` in `$VESUS`.
- **MSP-Podcast** cannot be downloaded by a script: request it from the MSP
  lab (see `egs3/msppodcast/cls/readme.md`) and set `$MSPPODCAST` to the
  directory holding the release files `Audios.tar.gz` and `Labels.zip`.

### Hugging Face: emotiontalk and rasa

Both datasets are public but gated: the files download only for an account that
has agreed on the dataset page. Access is granted at once, with no review
(`gated: auto` in the Hugging Face API, checked 2026-11-09). Do this once per
account:

1. Sign in to Hugging Face (https://huggingface.co/login; create an account
   at https://huggingface.co/join if needed).
2. Open each dataset page and, in the box at the top that asks you to agree to
   share your contact information, accept the conditions:
   - emotiontalk: https://huggingface.co/datasets/BAAI/Emotiontalk (CC BY-NC-SA 4.0)
   - rasa: https://huggingface.co/datasets/ai4bharat/Rasa (CC BY 4.0)

   Once accepted, the page shows that you have been granted access, and the
   "Files and versions" tab lists the files.
3. Create a token at https://huggingface.co/settings/tokens. A token of type
   **Read** works. A **Fine-grained** token works only with "Read access to
   contents of all public gated repos you can access" ticked.
4. Make the token available on the machine that runs the recipe, in either of
   the places the recipes read:
   - `hf auth login` (from the `huggingface_hub` package; older versions call it
     `huggingface-cli login`), which writes `~/.cache/huggingface/token`, or
   - the environment variable `HF_TOKEN`.

If the agreement or the token is missing, the recipe fails with
"Access to ... was refused" and names the page to agree on.

### dusha: expired certificate

The certificate of dusha's CDN expired on 2026-11-04 and had not been renewed on
2026-11-10. Until it is, set `DUSHA_ALLOW_EXPIRED_CERTIFICATE=1` when running
`create_dataset`; otherwise dusha fails with "certificate has expired" (the other
corpora are not affected). The setting skips only the check of the certificate's
validity dates; the issuer chain and the host name are still verified. Details are in
`egs3/dusha/cls/readme.md`.

## Corpora on hold (as of 2026-11-10)

This one is commented out in `dataset/config.yaml`. Once its server works
again, put it back in `corpora` and add it to `train_corpora` (MIT).

| Corpus | Why |
|---|---|
| enterface05 | https://enterface.net/enterface05/emotion.html answered no request on 2026-11-09, from three different networks; it was reachable on 2026-11-01. On 2026-11-10 the server accepted the TLS connection but sent no page within 90 s. The server also sends a wrong certificate chain (its certificate is issued by Let's Encrypt YR2, but it sends a GEANT/HARICA chain), which is why `egs3/enterface05/cls` asks for a browser download; the chain does verify once the missing certificates are fetched from the addresses in the certificates (`http://yr2.i.lencr.org/`, then `http://yr.i.lencr.org/`, which is cross-signed by ISRG Root X1). When the site is back, download `project2_database.zip` in a browser and put it in `$ENTERFACE05` |

## Troubleshooting

**Zenodo downloads fail with `SSL: UNEXPECTED_EOF_WHILE_READING` after about
60 s.** OpenSSL 3.5 and later offer a post-quantum key exchange (ML-KEM) by
default, which makes the TLS ClientHello about 1.5 KB, more than one packet. On
some networks a ClientHello of that size does not get through to zenodo.org,
while a small one does (seen on 2026-11-09: `openssl s_client` with its default
groups failed after 65 s, with `-groups X25519` it connected in 1 s). If this
happens, give Python an OpenSSL configuration without ML-KEM:

```
openssl_conf = openssl_init

[openssl_init]
ssl_conf = ssl_sect

[ssl_sect]
system_default = system_default_sect

[system_default_sect]
Groups = X25519:secp256r1:X448:secp384r1
```

and set `OPENSSL_CONF` to that file when running `create_dataset`. Check first
with `openssl s_client -connect zenodo.org:443` (with and without
`-groups X25519`).

## Epochs and updates

`lr_schedule.max_steps` must equal the number of epochs times the optimizer
updates of one epoch. ESPnet3 does not count them: count the batches of the
sampler of `conf/sampler/<name>.yaml` (ESPnet2's
`CategoryPowerNumElementsSampler`, or `NumElementsBatchSampler` for `numel`)
on `exp/stats/train/feats_shape` after `collect_stats`, with the run's
`batch_bins` and `max_batch_size`, and divide by the batches accumulated per
update. The sampler draws a different epoch each time, so count every epoch.

## Running

Run each line as its own command. Data preparation needs no GPU; training
and inference use one GPU each. `collect_stats` writes the statistics of
the waveforms (HuBERT) and of the log-mel features (the log-mel models),
and the utterance lengths; it is run once with a log-mel model's config.

```bash
python run.py --stages create_dataset remove_long_short prepare_labels collect_stats \
    --training_config conf/training_conformer.yaml
local/make_corpus2utt.sh ${MULTIDATASET_SER_04_OUTPUT:-data}
# Train (HuBERT Large fine-tuned, the defaults); set MULTIDATASET_SER_04_MAX_STEPS first
python run.py --stages train --training_config conf/training_hubert_large.yaml
# Another encoder: the same configs with MULTIDATASET_SER_04_FRONTEND, e.g.
#   MULTIDATASET_SER_04_FRONTEND=wavlm_large_frozen
# Score the development sets with the chosen weights (valid.acc.ave_5best)
MULTIDATASET_SER_04_TEST_SETS=dev python run.py --stages infer measure \
    --training_config conf/training_hubert_large.yaml \
    --inference_config conf/inference_hubert_large.yaml \
    --metrics_config conf/metrics.yaml
# Score the evaluation sets
python run.py --stages infer measure \
    --training_config conf/training_hubert_large.yaml \
    --inference_config conf/inference_hubert_large.yaml \
    --metrics_config conf/metrics.yaml
```

Results go to `exp/<exp_tag>/inference/<weights>/` and, for the development
sets, `exp/<exp_tag>/inference_dev/<weights>/` (`exp_tag` defaults to
`train_hubert_large`). Set `MULTIDATASET_SER_04_EXP_TAG` to use another directory
under `exp/` (for `train` and for `infer measure` alike).

To prepare only some corpora, name them in `MULTIDATASET_SER_04_ONLY` (the
merged manifests are then not written):

```bash
MULTIDATASET_SER_04_ONLY="ravdess emodb" \
    python run.py --stages create_dataset --training_config conf/training_conformer.yaml
```
