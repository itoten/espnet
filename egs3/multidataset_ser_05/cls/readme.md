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
- **Teachers.** One speech teacher, a `multidataset_ser_04` model (HuBERT
  Large fine-tuned), and four text teachers on the Emilia transcripts:
  OLMo 2 13B Instruct, Mistral Small 3.2 24B Instruct, gpt-oss-20b (LLMs,
  asked for one of the seven classes; the distribution is their probability
  over the first token of each class name) and RoBERTa-base GoEmotions (its
  28 labels summed into the seven with GoEmotions' Ekman mapping). Every
  teacher has an open license.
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
| 2. Choose candidates | `local/make_candidates.py --index_dir <index> --tar_dir <Emilia-YODAS/EN> --out_dir <cand> --exclude_text <Emo-Emilia jsonl> --min_dnsmos 3.3 --max_per_video 20 --hours 2000` | `candidates.parquet`, `shards/shardNNN.tsv` |
| 3. Speech teacher | `run.py --stages infer --training_config conf/training_hubert_large.yaml --inference_config conf/inference_label.yaml`, once per shard (see the config's header) | `<dir>/<shard>/score.scp` |
| 4. Text teachers | `local/label_text.py --candidates <cand>/candidates.parquet --model <model> --backend vllm\|goemotions --out <file>` | one Parquet per model |
| 5. Select | `local/select_pseudo_labels.py --candidates ... --speech_dir ... --text ... --token_list <ser04 data>/token_list --hours 100 --out_dir <sel>` | `pseudo.tsv`, `selected.parquet`, `summary.json` |
| 6. Data setting | `run.py --stages create_dataset collect_stats --training_config conf/training_hubert_large.yaml` with the settings below | `$MULTIDATASET_SER_05_OUTPUT` |
| 7. Train and score | `local/count_updates.py --data_dir $MULTIDATASET_SER_05_OUTPUT` for `MULTIDATASET_SER_05_MAX_STEPS`, then the `train`, `infer` and `measure` stages as in `multidataset_ser_04` | `exp/<tag>` |

Step 4 needs vLLM and Transformers, which are not in ESPnet's environment;
run it in its own environment. The answer of the LLMs is limited to the
classes' first tokens (`allowed_token_ids`), and the probabilities are read
after that limit (`logprobs_mode=processed_logprobs`). gpt-oss is asked
without reasoning (`--assistant_prefix "<|channel|>final<|message|>"`);
Mistral Small needs `--mistral_format`.

**Candidates.** Emilia-YODAS keeps clips with DNSMOS of at least 2.4 (Emilia
itself uses 3.0); `make_candidates.py` keeps 3.3 and above, at most 20 clips
per video (some videos hold thousands of clips) and 0.5 to 30 s. Clips whose
transcript equals one of Emo-Emilia's (an evaluation set cut from Emilia)
after removing case and punctuation are dropped.

**Selection** (`select_pseudo_labels.py`): the text distribution is the mean
of the text teachers', and the target is
`q = w * p_speech + (1 - w) * p_text` (`--speech_weight`, 0.5). A clip is
kept if the speech teacher and the text ensemble agree on the top class,
`max(q)` is at least `--min_confidence`, it is among the `--max_per_video`
most confident clips of its video, and it fits in its class's share of
`--hours` (split equally over the seven classes, most confident first).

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
