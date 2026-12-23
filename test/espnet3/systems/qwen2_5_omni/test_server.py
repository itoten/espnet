"""Tests for ChatServerInference, against a local stand-in for the server."""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf

from espnet3.systems.qwen2_5_omni.server import ChatServerInference

# ===============================================================
# Test Case Summary
# ===============================================================
#
# | Test Name                                  | Description                   |
# |--------------------------------------------|-------------------------------|
# | test_generate_keeps_prompt_order           | Concurrent answers come back  |
# |                                            | aligned with the prompts.     |
# | test_request_is_greedy_audio_then_text     | temperature 0, max_tokens,    |
# |                                            | audio part before text part.  |
# | test_audio_is_sent_unchanged               | Float WAV holds the samples.  |
# | test_system_prompt_is_optional             | None leaves the template's.   |
# | test_call_accepts_one_or_a_batch           | str in, str out; lists too.   |
# | test_generate_rejects_mismatched_lengths   | One prompt per clip.          |
# | test_wrong_model_is_rejected               | Served name must match.       |
# | test_no_server_is_reported                 | Clear error when nobody       |
# |                                            | listens.                      |
# | test_http_error_is_reported                | Server error text surfaces.   |


class Handler(BaseHTTPRequestHandler):
    model = "Qwen/Qwen2.5-Omni-7B"
    requests = []
    fail = False

    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"data": [{"id": self.model}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests.append(payload)
        if Handler.fail:
            self._send(400, {"error": "bad audio"})
            return
        text = payload["messages"][-1]["content"][1]["text"]
        self._send(200, {"choices": [{"message": {"content": f"answer to {text}"}}]})


@pytest.fixture
def server():
    Handler.requests = []
    Handler.fail = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def test_generate_keeps_prompt_order(server):
    model = ChatServerInference(url=server, concurrency=4)
    prompts = [f"p{i}" for i in range(20)]

    answers = model.generate([np.zeros(160)] * 20, prompts)

    assert answers == [f"answer to p{i}" for i in range(20)]


def test_request_is_greedy_audio_then_text(server):
    model = ChatServerInference(url=server, max_new_tokens=7)

    model.generate([np.zeros(160)], ["hello"])

    payload = Handler.requests[0]
    assert payload["model"] == "Qwen/Qwen2.5-Omni-7B"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 7
    (turn,) = payload["messages"]
    assert turn["role"] == "user"
    assert [part["type"] for part in turn["content"]] == ["audio_url", "text"]


def test_audio_is_sent_unchanged(server):
    model = ChatServerInference(url=server)
    waveform = np.random.default_rng(0).uniform(-1, 1, 1600).astype(np.float32)

    model.generate([waveform], ["x"])

    url = Handler.requests[0]["messages"][0]["content"][0]["audio_url"]["url"]
    assert url.startswith("data:audio/wav;base64,")
    data, rate = sf.read(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert rate == 16000
    np.testing.assert_array_equal(data.astype(np.float32), waveform)


def test_system_prompt_is_optional(server):
    model = ChatServerInference(url=server, system_prompt="Be brief.")

    model.generate([np.zeros(160)], ["x"])

    assert Handler.requests[0]["messages"][0] == {
        "role": "system",
        "content": "Be brief.",
    }


def test_call_accepts_one_or_a_batch(server):
    model = ChatServerInference(url=server)

    assert model(speech=np.zeros(160), prompt="a") == "answer to a"
    assert model(speech=[np.zeros(160)] * 2, prompt=["a", "b"]) == [
        "answer to a",
        "answer to b",
    ]


def test_generate_rejects_mismatched_lengths(server):
    model = ChatServerInference(url=server)

    with pytest.raises(ValueError, match="2 waveforms for 1 prompts"):
        model.generate([np.zeros(160)] * 2, ["a"])


def test_wrong_model_is_rejected(server):
    with pytest.raises(RuntimeError, match="vllm serve Qwen/Other"):
        ChatServerInference(url=server, model_name="Qwen/Other")


def test_no_server_is_reported():
    with pytest.raises(RuntimeError, match="Nothing answers at"):
        ChatServerInference(url="http://127.0.0.1:9/v1")


def test_http_error_is_reported(server):
    model = ChatServerInference(url=server)
    Handler.fail = True

    with pytest.raises(RuntimeError, match="HTTP 400.*bad audio"):
        model.generate([np.zeros(160)], ["x"])
