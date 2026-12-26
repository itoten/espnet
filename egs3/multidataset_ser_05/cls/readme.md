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
- **Targets.** Hard (the top class) or soft (the combined distribution).
  Soft targets train with the class-weighted cross entropy against the
  distribution, which equals the usual loss for a one-hot target
  (`ClsModel`, `label_prob`).
- **Training.** Either (A) one run on the labeled and the pseudo-labeled
  data together, or (B) a run on the pseudo-labeled data only, whose weights
  then initialise a run on the labeled data (`MULTIDATASET_SER_05_INIT`).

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

The four runs:

| Run | Data setting | Initialisation |
|---|---|---|
| A-hard / A-soft | `joint`, `hard` / `soft` | the public HuBERT Large |
| B-hard / B-soft, first run | `pseudo_only`, `hard` / `soft` | the public HuBERT Large |
| B-hard / B-soft, second run | `labeled_only` | the first run's `valid.acc.ave_5best.pth` (`MULTIDATASET_SER_05_INIT`) |

The model, head, lr schedule and the other settings are
`multidataset_ser_04`'s (see its readme).
