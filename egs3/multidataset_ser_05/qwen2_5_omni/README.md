# Zero-shot Qwen2.5-Omni on multidataset_ser_05 (VoxEmo protocol)

A zero-shot baseline for the `cls` recipe of this experiment: Qwen2.5-Omni-7B,
as released, labels the evaluation corpora of `../cls` without any training
on them. The prompts, decoding, parsing, ensemble and scores are those of
`egs3/multidataset_ser_02/qwen2_5_omni` (VoxEmo: Zhang et al., "VoxEmo:
Benchmarking Speech Emotion Recognition with Speech LLMs",
arXiv:2603.08936); see its README for the protocol and the assumptions.
This recipe changes the data and how the model is run.

## Data

The test sets are the evaluation sets of `../cls`
(`../cls/conf/test_sets/eval.yaml`) except `emo_emilia`, with the same rows,
read through `MultidatasetSer05Dataset`: one per corpus, and MSP-Podcast's
Test1 and Test2 as two. Each set is prompted with a closed label set, by
default its own (`MULTIDATASET_SER_05_LLM_LABEL_SET=corpus`, as VoxEmo does):
the seven labels of the experiment that occur in it. With
`MULTIDATASET_SER_05_LLM_LABEL_SET=all` every set is prompted with all seven,
the choice the models of `../cls` make. The labels are listed in the order of
`multidataset_ser_04`'s label list (`neutral, happy, sad, angry, fear,
surprise, disgust`), which differs from the order the text teachers of
`../cls` are given.
`MULTIDATASET_SER_05_LLM_MAX_UTTERANCES` keeps at most that many utterances
per corpus, drawn uniformly at random with `seed`; the label set still comes
from the whole corpus.

## Running the model

By default the model is served by [vLLM](https://docs.vllm.ai/) and this
recipe sends it requests (`espnet3.systems.qwen2_5_omni.server`). vLLM
schedules all requests it holds together (continuous batching) and keeps
their attention caches in pages, so an answer that ends early does not wait
for the longest answer of its batch. Install vLLM in a separate environment:
its PyTorch and transformers versions need not match ESPnet's.

Start the server, and wait until `curl localhost:8000/v1/models` answers:

```
vllm serve Qwen/Qwen2.5-Omni-7B \
    --dtype bfloat16 --max-model-len 8192 --max-num-seqs 256 \
    --limit-mm-per-prompt '{"audio": 1, "image": 0, "video": 0}' \
    --port 8000
```

vLLM loads only the text model of Qwen2.5-Omni (the thinker), which is all
that text output needs. Then run the recipe:

```
python run.py --stages infer measure \
    --inference_config conf/inference.yaml \
    --metrics_config conf/metrics.yaml
```

With `MULTIDATASET_SER_05_LLM_BACKEND=transformers` the model runs in this
process instead, as in `egs3/multidataset_ser_02/qwen2_5_omni`
(`conf/generator/transformers.yaml`; set
`MULTIDATASET_SER_05_LLM_BATCH_SIZE=8`). Both use the same chat template
and greedy decoding.

Outputs, under `exp/<exp_tag>/inference/<corpus>/`, and the scores in
`exp/<exp_tag>/inference/metrics.json`, are those of
`egs3/multidataset_ser_02/qwen2_5_omni`.
