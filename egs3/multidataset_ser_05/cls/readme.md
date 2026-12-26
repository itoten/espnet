# Multi-dataset speech emotion recognition with pseudo labels (multidataset_ser_05)

Experiment `multidataset_ser_05` adds unlabeled in-the-wild English speech,
labeled by teachers (pseudo labels), to the training set of
`multidataset_ser_04`, and asks whether that helps on natural speech. It
reuses `multidataset_ser_04`'s data (its filtered manifests, label list,
development and evaluation sets): prepare that recipe first.

- **Unlabeled speech.** Emilia-YODAS English (`amphion/Emilia-Dataset`, the
  CC BY 4.0 part built from YODAS2 with the Emilia pipeline): about 92,000
  hours in 1,362 WebDataset tars of MP3 and JSON pairs. The audio is read
  from the tars in place (`<tar>#<offset>+<size>`, `dataset/tar_audio.py`).
- **Teachers.** Two speech teachers and two text teachers.
  - Speech: two models of this recipe trained on the labeled data alone
    (`labeled_only`, seed 0). One is Whisper large-v3 with LoRA, the
    `labeled_only` Whisper run itself (8 GPUs, `batch_bins` 1,260,000,
    lr 1e-3). The other is HuBERT Large fine-tuned on 8 GPUs with
    `batch_bins` 2,520,000 and lr 1e-4. This HuBERT teacher is a run of its
    own: the `labeled_only` HuBERT Large model that is evaluated uses 1 GPU
    and `batch_bins` 20,160,000.
  - Text: Gemma 4 31B instruct (`google/gemma-4-31B-it`) and gpt-oss-20b
    (`openai/gpt-oss-20b`) on the Emilia transcripts. They are asked for one
    of the seven classes, listed in the prompt in the order `neutral, happy,
    angry, sad, surprise, fear, disgust` (`label_text.py`'s default, the
    `token_list` order), and the distribution is their probability over the
    first token of each class name.
  - The pre-trained models behind the teachers (Whisper large-v3, HuBERT
    Large, Gemma 4 31B instruct and gpt-oss-20b) are released under the
    Apache 2.0 license, as their Hugging Face model cards state.
- **Comparison.** Initial models train on the labeled data alone
  (`labeled_only`). Final models train on the labeled data and the
  pseudo-labeled set together (`joint`, hard labels: 206,952 clips, 538 h),
  starting from the pre-trained encoder like the Initial models. Both are
  trained with four encoders (Whisper large-v3 with LoRA, HuBERT Large,
  WavLM Large, emotion2vec base) and seeds 0 to 4.
- **Amount of pseudo-labeled data.** An additional comparison trains Final
  Whisper models (seed 0) on smaller and larger pseudo-labeled sets, capped
  at the count of `fear` (58,303 clips, 145 h) and of `happy` (703,975
  clips, 1,894 h) instead of `sad`.

## Steps

| Step | Command | Output |
|---|---|---|
| 1. Index the tars | `local/index_emilia_yodas.py --tar_dir <Emilia-YODAS/EN> --out_dir <index>` | one Parquet per tar: key, video, offset, size, duration, DNSMOS, speaker, text |
| 2. Choose candidates | `local/make_candidates.py --index_dir <index> --tar_dir <Emilia-YODAS/EN> --out_dir <cand> --exclude_text <Emo-Emilia jsonl> --min_dnsmos 0 --max_per_video 0 --shard_size 100000 --seed 0` | `candidates.parquet`, `shards/shardNNN.tsv` |
| 3. Speech teachers | `run.py --stages infer --training_config conf/training_hubert_large.yaml --inference_config conf/inference_label.yaml`, once per teacher and shard, with the teacher's frontend and augmentation settings (see the config's header) | `<dir>/<teacher>/<shard>/score.scp` |
| 4. Text teachers | `local/label_text.py --candidates <cand>/candidates.parquet --backend vllm --model <model> --out <file>` (`--part K/N` labels the K-th of N parts) | one Parquet per model, or a directory of `part*.parquet` |
| 5. Select | `local/select_pseudo_labels.py --candidates <cand>/candidates.parquet --speech_dir <dir>/<Whisper> <dir>/<HuBERT> --text <Gemma 4> <gpt-oss> --token_list <ser04 data>/token_list --cap_class sad --seed 0 --out_dir <sel>` | `pseudo.tsv`, `summary.json` |
| 6. Data setting | `run.py --stages create_dataset collect_stats --training_config conf/training_hubert_large.yaml` with the settings below | `$MULTIDATASET_SER_05_OUTPUT` |
| 7. Train and score | `local/count_updates.py --data_dir $MULTIDATASET_SER_05_OUTPUT` for `MULTIDATASET_SER_05_MAX_STEPS`, then the `train`, `infer` and `measure` stages as in `multidataset_ser_04` | `exp/<tag>` |

Step 4 needs vLLM and Transformers, which are not in ESPnet's environment;
run it in its own environment. The answer of the LLMs is limited to the
classes' first tokens (`allowed_token_ids`), and the probabilities are read
after that limit (`logprobs_mode=processed_logprobs`). gpt-oss is asked
without reasoning (`--assistant_prefix "<|channel|>final<|message|>"`);
Mistral Small needs `--mistral_format`.

**Candidates.** The candidates are every Emilia-YODAS English clip of 0.5 to
30 s: no DNSMOS threshold is added to Emilia-YODAS's own (2.4; Emilia itself
uses 3.0), and there is no limit per video or on the total hours. Clips whose
transcript equals one of Emo-Emilia's (an evaluation set cut from Emilia) are
dropped; both transcripts are compared after lower-casing and keeping letters
and digits only, and transcripts that are empty after that are not compared.
The random order of `--seed 0` is drawn, and the candidates are written in
tar and offset order.

**Selection** (`select_pseudo_labels.py`): each teacher's probabilities are
floored at 1e-8, and the two speech teachers and the two text teachers are
each combined by their geometric mean (`p_speech`, `p_text`). A clip is kept
if `argmax p_speech == argmax p_text` and `max p_speech` is at least 0.7
(`--min_confidence`). Its label is `argmax p_speech`, and `p_speech` is the
distribution written to `pseudo.tsv`. Then every class keeps at most as many
clips as `--cap_class` has, drawn at random with `--seed` (one generator, the
classes in `token_list` order). The pseudo-labeled set of the experiment uses
`--cap_class sad --seed 0`; `fear` and `happy` give the smaller and the
larger set.

## Data settings

`create_dataset` writes one data setting into `$MULTIDATASET_SER_05_OUTPUT`
(use one directory per setting; `collect_stats` keeps its shape files there
too):

| Variable | Values |
|---|---|
| `MULTIDATASET_SER_05_MODE` | `joint` (labeled + pseudo-labeled), `pseudo_only`, `labeled_only` |
| `MULTIDATASET_SER_05_LABEL` | `hard`, `soft` |
| `MULTIDATASET_SER_05_PSEUDO` | `pseudo.tsv` of step 5 (not for `labeled_only`) |
| `MULTIDATASET_SER_04_OUTPUT` | the data directory of `multidataset_ser_04` |

The pseudo-labeled clips form one more corpus (`emiliayodas`) for the corpus
up-sampling sampler. The class weights are counted on the hard labels, so
every class needs at least one clip. The validation set and the development
and evaluation sets are `multidataset_ser_04`'s.

The runs:

| Run | Data setting |
|---|---|
| Initial | `labeled_only` |
| Final | `joint`, `hard`, the pseudo-labeled set of `--cap_class sad` |
| Amount (Whisper, seed 0) | `joint`, `hard`, the sets of `--cap_class fear` and `happy` |

Every run trains with `conf/training_hubert_large.yaml` and these settings:

- Head: Vox-Profile's (`MULTIDATASET_SER_05_HEAD=pointwise_conv`), on a
  freshly initialised head and the pre-trained encoder.
- Loss: class-weighted cross entropy, the weights counted on the run's
  training set.
- Optimiser: AdamW, weight decay 0.01, gradient clipping 1.0, bf16 mixed
  precision.
- Schedule: tri-stage (`conf/lr_schedule/tristage.yaml`: 10 % warm-up from
  0.01 of the peak, 40 % hold, 50 % decay to 0.05 of the peak) over 20
  epochs of the run's training set (`MULTIDATASET_SER_05_MAX_STEPS` from
  `local/count_updates.py`).
- Sampler: no corpus up-sampling (`MULTIDATASET_SER_05_SAMPLER=corpus_pow100`).
- Weights: the average of the five checkpoints with the best `valid/acc`
  (`valid.acc.ave_5best.pth`), validated every epoch.
- Every update holds 20,160,000 samples (21 minutes of 16 kHz audio):

| Encoder | `MULTIDATASET_SER_05_FRONTEND` | `MULTIDATASET_SER_05_AUGMENT` | Peak lr | GPUs | `batch_bins` per GPU | `max_batch_size` | Accumulation |
|---|---|---|---|---|---|---|---|
| Whisper large-v3 + LoRA | `whisper_large_v3_lora_wsn` | `specaug_whisper` | 1e-3 | 8 | 1,260,000 | 32 | 2 |
| HuBERT Large | `hubert_large_ft` | `specaug_builtin` | 1e-4 | 1 | 20,160,000 | none | 1 |
| WavLM Large | `wavlm_large_ft` | `specaug_builtin` | 1e-4 | 1 | 6,720,000 | none | 3 |
| emotion2vec base | `emotion2vec_base_ft` | `specaug_emotion2vec` | 1e-4 | 1 | 10,080,000 | none | 2 |
