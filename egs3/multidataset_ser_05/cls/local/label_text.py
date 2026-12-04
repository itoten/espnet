"""Label transcripts with an emotion distribution from a text model.

The text half of the pseudo labels: each candidate's transcript (the
``text`` column of ``candidates.parquet``, from ``local/make_candidates.py``)
gets a probability distribution over the seven classes, in the order of
``--classes`` (give multidataset_ser_04's ``token_list`` order).

Models (``--model``):

* An instruction-tuned LLM run by vLLM (``--backend vllm``): the prompt asks
  for one of the classes; the answer is limited to the first token of each
  class name (``allowed_token_ids``) and the distribution is the model's
  probabilities over those tokens (``logprobs_mode=processed_logprobs``,
  i.e. after the limit, so they sum to one). ``--assistant_prefix`` is
  appended after the chat template's generation prompt (gpt-oss: open the
  ``final`` channel directly, without reasoning).
* A GoEmotions classifier (``--backend goemotions``, e.g.
  ``SamLowe/roberta-base-go_emotions``): its 28 sigmoid scores are summed
  into the seven classes with GoEmotions' own Ekman mapping
  (``goemotions/data/ekman_mapping.json``; ``neutral`` stays ``neutral``)
  and normalised.

Output: ``--out`` (Parquet) with ``utt_id`` and one ``p_<class>`` column per
class.

Usage:
    python local/label_text.py --candidates <dir>/candidates.parquet \
        --model allenai/OLMo-2-1124-13B-Instruct --backend vllm --out <file>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CLASSES = ["neutral", "happy", "angry", "sad", "surprise", "fear", "disgust"]

# GoEmotions' Ekman mapping (google-research/goemotions/data/ekman_mapping.json),
# with its names turned into ours (joy -> happy, sadness -> sad,
# anger -> angry) and neutral added.
EKMAN_MAPPING = {
    "angry": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "happy": [
        "joy", "amusement", "approval", "excitement", "gratitude", "love",
        "optimism", "relief", "pride", "admiration", "desire", "caring",
    ],
    "sad": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}

PROMPT = (
    "Here is a transcript of one utterance of spontaneous spoken English.\n"
    'Transcript: "{text}"\n\n'
    "Which emotion does the speaker most likely express? Choose exactly one of: "
    "{choices}.\nAnswer with that one word only."
)


def first_token_ids(tokenizer, classes: list[str]) -> list[int]:
    """Return the first token id of each class name, checking they differ.

    Raises:
        ValueError: If two classes start with the same token.
    """
    ids = [tokenizer.encode(name, add_special_tokens=False)[0] for name in classes]
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"The class names share first tokens {ids} under this tokenizer; "
            "rename the classes in the prompt"
        )
    return ids


def label_with_vllm(args, texts: list[str], classes: list[str]) -> np.ndarray:
    """Return ``(N, C)`` class probabilities from an LLM (see module docstring)."""
    from vllm import LLM, SamplingParams

    kwargs = {}
    if args.mistral_format:
        kwargs = {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.9,
        logprobs_mode="processed_logprobs",
        seed=0,
        **kwargs,
    )
    tokenizer = llm.get_tokenizer()
    token_ids = first_token_ids(tokenizer, classes)
    choices = ", ".join(classes)
    messages = [
        [{"role": "user", "content": PROMPT.format(text=text, choices=choices)}]
        for text in texts
    ]
    params = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        logprobs=len(classes),
        allowed_token_ids=token_ids,
    )
    if args.assistant_prefix:
        prompts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            + args.assistant_prefix
            for m in messages
        ]
        outputs = llm.generate(prompts, params)
    else:
        outputs = llm.chat(messages, params)
    probs = np.zeros((len(texts), len(classes)), dtype=np.float64)
    position = {token: column for column, token in enumerate(token_ids)}
    for row, output in enumerate(outputs):
        for token, logprob in output.outputs[0].logprobs[0].items():
            if token in position:
                probs[row, position[token]] = np.exp(logprob.logprob)
    totals = probs.sum(axis=1, keepdims=True)
    if (totals < 0.99).any():
        logger.warning("%d rows hold < 0.99 of the mass over the classes", int((totals < 0.99).sum()))
    return probs / np.clip(totals, 1e-12, None)


def label_with_goemotions(args, texts: list[str], classes: list[str]) -> np.ndarray:
    """Return ``(N, C)`` class probabilities from a GoEmotions classifier."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).cuda().eval()
    id2label = model.config.id2label
    groups = np.zeros((len(id2label), len(classes)))
    for index, name in id2label.items():
        target = [c for c, members in EKMAN_MAPPING.items() if name in members]
        if len(target) != 1:
            raise ValueError(f"GoEmotions label {name!r} has no Ekman class")
        groups[int(index), classes.index(target[0])] = 1.0
    probs = []
    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            batch = tokenizer(
                texts[start : start + args.batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to("cuda")
            scores = torch.sigmoid(model(**batch).logits.float()).cpu().numpy()
            probs.append(scores @ groups)
    probs = np.concatenate(probs)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)


def main() -> None:
    """Parse the arguments, label the transcripts and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=["vllm", "goemotions"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--assistant_prefix", default="")
    parser.add_argument("--mistral_format", action="store_true")
    parser.add_argument("--max_model_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--part",
        default="",
        help="K/N: label only the K-th (0-based) of N equal, contiguous parts of the rows",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    table = pd.read_parquet(args.candidates, columns=["utt_id", "text"])
    if args.part:
        index, parts = (int(v) for v in args.part.split("/"))
        if not 0 <= index < parts:
            raise ValueError(f"--part {args.part}: K must be in [0, N)")
        bounds = np.linspace(0, len(table), parts + 1).astype(int)
        table = table.iloc[bounds[index] : bounds[index + 1]].reset_index(drop=True)
    if args.limit > 0:
        table = table.head(args.limit)
    texts = [str(t).strip() for t in table.text]
    if args.backend == "vllm":
        probs = label_with_vllm(args, texts, args.classes)
    else:
        probs = label_with_goemotions(args, texts, args.classes)
    out = pd.DataFrame({"utt_id": table.utt_id})
    for column, name in enumerate(args.classes):
        out[f"p_{name}"] = probs[:, column].astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    top = pd.Series(np.asarray(args.classes)[probs.argmax(axis=1)]).value_counts()
    logger.info("wrote %d rows to %s; argmax counts %s", len(out), args.out, top.to_dict())


if __name__ == "__main__":
    main()
