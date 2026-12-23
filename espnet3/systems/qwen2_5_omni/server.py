"""Text generation from audio and a prompt, through a vLLM server.

This is the served sibling of ``inference.Qwen2_5OmniInference``: the same
conversation (one user turn holding the audio clip and then the prompt) and
greedy decoding, but answered by a model behind an OpenAI-compatible
``/v1/chat/completions`` endpoint, such as ``vllm serve``, instead of
transformers in this process.

The split follows ``espnet2/bin/speechlm_inference.py`` (Bagpiper's
``from_server``): vLLM runs in its own environment, because its PyTorch and
transformers versions need not match ESPnet's, and this side only sends
requests. ESPnet has no in-process vLLM backend for speech LLMs.

vLLM schedules every request it holds at once (continuous batching), so a
batch is sent as concurrent requests rather than as one padded batch: an
answer that ends early frees its slot for the next request instead of
waiting for the longest answer of the batch.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf

__all__ = ["ChatServerInference"]

logger = logging.getLogger(__name__)


class ChatServerInference:
    """Answer a text prompt about an audio clip with a served model, greedily.

    Each request holds one conversation: ``system_prompt`` as a system turn
    when one is given (otherwise the model's chat template inserts its
    default), then one user turn with the audio clip and the prompt, in that
    order. The clip is sent as a 32-bit float WAV data URL, so the server
    reads the samples unchanged. Decoding is greedy (``temperature`` 0) with
    at most ``max_new_tokens`` tokens.

    Args:
        url: Base URL of the OpenAI-compatible API, ending in ``/v1``.
        model_name: Model name the server was started with (``vllm serve
            <model_name>``); checked against ``/v1/models``.
        max_new_tokens: Maximum number of generated tokens per answer.
        system_prompt: Text of the system turn; ``None`` keeps the chat
            template's default.
        concurrency: Requests in flight at once. Set it at least as large as
            the server's ``--max-num-seqs`` so that the server stays full.
        timeout: Seconds to wait for one answer.
        wait_seconds: Seconds to wait for the server to come up before the
            first request; 0 checks once.
        device: Ignored (the model runs in the server); accepted because the
            inference provider injects it.

    Raises:
        RuntimeError: If the server does not answer within ``wait_seconds``,
            or serves another model.

    Examples:
        .. code-block:: yaml

            generator:
              _target_: espnet3.systems.qwen2_5_omni.server.ChatServerInference
              _partial_: true
              url: http://127.0.0.1:8000/v1
              model_name: Qwen/Qwen2.5-Omni-7B
              max_new_tokens: 512

        >>> model = ChatServerInference()  # doctest: +SKIP
        >>> model.generate([waveform], ["What is the emotion?"])  # doctest: +SKIP
        ['Happy.']
    """

    sample_rate = 16000

    def __init__(
        self,
        url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen/Qwen2.5-Omni-7B",
        max_new_tokens: int = 256,
        system_prompt: Optional[str] = None,
        concurrency: int = 256,
        timeout: float = 600.0,
        wait_seconds: float = 0.0,
        device: str = "cpu",
    ) -> None:
        """Check that the server is up and serves ``model_name``."""
        self.url = url.rstrip("/")
        self.model_name = model_name
        self.max_new_tokens = int(max_new_tokens)
        self.system_prompt = system_prompt
        self.concurrency = int(concurrency)
        self.timeout = float(timeout)
        served = self._served_models(float(wait_seconds))
        if model_name not in served:
            raise RuntimeError(
                f"{self.url} serves {served}, not {model_name!r}; start it with "
                f"`vllm serve {model_name}`"
            )

    def _served_models(self, wait_seconds: float) -> List[str]:
        """Return the model names the server lists, waiting for it if asked."""
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                with urllib.request.urlopen(f"{self.url}/models", timeout=30) as r:
                    return [entry["id"] for entry in json.load(r)["data"]]
            except (urllib.error.URLError, ConnectionError, OSError) as e:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Nothing answers at {self.url}; start the server first "
                        f"(`vllm serve {self.model_name}`)"
                    ) from e
                time.sleep(10)

    def build_messages(self, audio_url: str, prompt: str) -> List[dict]:
        """Return the chat messages for one clip and one prompt.

        Args:
            audio_url: The clip as a data URL.
            prompt: The user's text, placed after the audio clip.

        Returns:
            list[dict]: Messages for ``/v1/chat/completions``.
        """
        messages = []
        if self.system_prompt is not None:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": audio_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        return messages

    def answer(self, waveform: Any, prompt: str) -> str:
        """Return the answer to one prompt about one clip.

        Args:
            waveform: A 16 kHz mono waveform.
            prompt: The prompt.

        Returns:
            str: The generated text, without special tokens.
        """
        payload = {
            "model": self.model_name,
            "messages": self.build_messages(_wav_data_url(waveform), prompt),
            "max_tokens": self.max_new_tokens,
            "temperature": 0.0,
        }
        response = self._post(payload)
        return response["choices"][0]["message"]["content"] or ""

    def generate(self, speech: Sequence[Any], prompts: Sequence[str]) -> List[str]:
        """Answer one prompt per clip, as concurrent requests.

        Args:
            speech: 16 kHz mono waveforms, one per prompt.
            prompts: The prompts, aligned with ``speech``.

        Returns:
            list[str]: The answers, aligned with ``prompts``.

        Raises:
            ValueError: If ``speech`` and ``prompts`` differ in length.
        """
        if len(speech) != len(prompts):
            raise ValueError(f"Got {len(speech)} waveforms for {len(prompts)} prompts.")
        if not prompts:
            return []
        workers = min(self.concurrency, len(prompts))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.answer, speech, prompts))

    def __call__(self, speech: Any, prompt: Any) -> Any:
        """Answer one prompt, or a batch of them.

        Args:
            speech: One waveform, or a list of them.
            prompt: One prompt, or a list aligned with ``speech``.

        Returns:
            str | list[str]: One answer, or one per clip.
        """
        if isinstance(prompt, str):
            return self.answer(speech, prompt)
        return self.generate(list(speech), list(prompt))

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Send one chat request and return the decoded response."""
        request = urllib.request.Request(
            f"{self.url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:2000]
            raise RuntimeError(f"{self.url}: HTTP {e.code}: {detail}") from e


def _wav_data_url(waveform: Any) -> str:
    """Return a 16 kHz waveform as a base64 data URL of a float WAV file."""
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().numpy()
    array = np.asarray(waveform, dtype=np.float32).reshape(-1)
    buffer = io.BytesIO()
    sf.write(
        buffer, array, ChatServerInference.sample_rate, format="WAV", subtype="FLOAT"
    )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"
