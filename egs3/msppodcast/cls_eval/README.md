# MSP-Podcast cls_eval recipe

This recipe trains nothing. It scores released speech emotion recognition
models on the two public test partitions of MSP-Podcast (Test1 and Test2) in
seven classes: neutral, happy, angry, sad, surprise, fear and disgust. It
uses the `cls` system (`espnet3/systems/cls`).

Six models are configured, three for each of two foundation models:

- `inference_whisper_initial.yaml`, `inference_wavlm_initial.yaml`:
  Whisper-large-v3 with LoRA and fine-tuned WavLM Large, trained on the
  labeled set only (Initial models, seed 0).
- `inference_whisper_final.yaml`, `inference_wavlm_final.yaml`: the same
  networks, trained on the labeled set and the pseudo-labeled set (Final
  models, seed 0).
- `inference_vox_profile_whisper.yaml`, `inference_vox_profile_wavlm.yaml`:
  the released Vox-Profile categorical-emotion models on Whisper-large-v3
  (`tiantiaf/whisper-large-v3-msp-podcast-emotion`) and WavLM Large
  (`tiantiaf/wavlm-large-categorical-emotion`), which are trained on
  MSP-Podcast. Their nine output labels are restricted to the seven classes:
  the probabilities of the seven are renormalised, and Contempt and Other are
  discarded.

The Initial and Final models were trained with
`egs3/multidataset_ser_05/cls`. `conf/inference_whisper_lora.yaml` and
`conf/inference_wavlm_ft.yaml` hold their networks and the inference settings
that recipe used for its evaluation sets (fp32, no `torch.compile`).

## Data Preparation

MSP-Podcast is distributed by the MSP lab under a licence agreement
(<https://www.lab-msp.com/MSP/MSP-Podcast.html>); this recipe never
downloads it. Set `MSPPODCAST` to the directory that holds:

```text
Audios/MSP-PODCAST_*.wav
Labels/Labels/labels_consensus.csv
```

The `create_dataset` stage reads the `FileName`, `EmoClass` and `Split_Set`
columns of `labels_consensus.csv` and keeps the rows of `Test1` and `Test2`
whose consensus class is one of the seven:

| `EmoClass` | class |
|---|---|
| A | angry |
| D | disgust |
| F | fear |
| H | happy |
| N | neutral |
| S | sad |
| U | surprise |

Rows coded `C` (contempt), `O` (other) and `X` (no agreement) are not
scored; the stage logs how many were left out. Test3 is not used because its
labels are not public. The kept recordings are resampled to 16 kHz mono with
`ffmpeg`. The manifests, the token list and the audio are written to
`$MSPPODCAST_EVAL_OUTPUT` (default `./data`).

The weights of the Initial and Final models are not part of this repository.
Place each model's `valid.acc.ave_5best.pth` at:

```text
exp/models/whisper_initial/valid.acc.ave_5best.pth
exp/models/whisper_final/valid.acc.ave_5best.pth
exp/models/wavlm_initial/valid.acc.ave_5best.pth
exp/models/wavlm_final/valid.acc.ave_5best.pth
```

The pre-trained Whisper-large-v3 and WavLM Large encoders and the Vox-Profile
models are downloaded from the Hugging Face Hub when the models are built.

## Commands

Run from `egs3/msppodcast/cls_eval` in an environment where this checkout is
installed (`pip install -e "../../..[train,cls]"`) together with
`loralib==0.1.2` and `ffmpeg`, with Python 3.12 or 3.13. One GPU is enough. The
predictions were checked to be the same with torch 2.13.0 and transformers
5.22.2 (the versions the models were scored with) and with torch 2.14.1 and
transformers 5.27.1, which a plain `pip install -e "../../..[train,cls]"`
installed on 2026-12-23. With an environment made by ESPnet's `tools/`
installer, `. ./path.sh` sets everything up; with any other environment,
activate it and add the checkout to `PYTHONPATH` instead.

```bash
. ./path.sh   # or: export PYTHONPATH=../../..:${PYTHONPATH:-}
export MSPPODCAST=/path/to/MSP-Podcast

python run.py --stages create_dataset --training_config conf/training.yaml

for model in whisper_initial whisper_final vox_profile_whisper \
             wavlm_initial wavlm_final vox_profile_wavlm; do
  python run.py --stages infer measure \
    --training_config conf/training.yaml \
    --inference_config conf/inference_${model}.yaml \
    --metrics_config conf/metrics.yaml
done
```

Each model writes to `exp/cls_eval/inference_<model>/`:

- `metrics.json`: WA, UA, macro-F1 and mean average precision (%) of `test1`
  and `test2`. UA and macro-F1 average over the classes present in each
  test set.
- `<test set>/hyp.scp` and `<test set>/score.scp`: the predicted class and
  the probabilities of the seven classes (in the order of the token list) of
  each utterance, indexed by its row in `$MSPPODCAST_EVAL_OUTPUT/manifest/<test set>.tsv`.

## Results

No results on MSP-Podcast are available yet.
