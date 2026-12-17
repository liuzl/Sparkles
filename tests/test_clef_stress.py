"""Opt-in stress checks for an isolated loopback server. Do not run on a shared listener."""
import argparse
import base64
import collections
import hashlib
import io
import json
import math
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image


def run(port, model, mode):
    base = f"http://127.0.0.1:{port}"
    route = "/v1/systemone"
    short = dict(model="clef-2-q4gb10", state="Cancel the order.",
                 questions={"order": dict(type="noul", instructions="Is a purchase authorized?")})

    def call(path, body=None, budget=60000, expected=(200,)):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = urllib.request.Request(base + path, data, {"Content-Type": "application/json",
                                                         "X-Timeout-Ms": str(budget)})
        try:
            with urllib.request.urlopen(req, timeout=70) as r:
                result = json.load(r)
                assert r.status in expected
                return result
        except urllib.error.HTTPError as e:
            if e.code not in expected:
                raise
            return e.code

    def stream(ready):
        req = urllib.request.Request(base + "/v1/completions", json.dumps(dict(
            model=model, prompt="List all integers in order: 1, 2,", stream=True,
            max_tokens=512, ignore_eos=True, temperature=0)).encode(),
            {"Content-Type": "application/json"})
        text = []
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=60) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line[6:].strip() == b"[DONE]":
                    break
                obj = json.loads(line[6:])
                piece = obj["choices"][0]["text"]
                if piece:
                    text.append(piece)
                    ready.set()
                if "usage" in obj:
                    assert obj["usage"]["completion_tokens"] == 512
            else:
                raise AssertionError("incomplete stream")
        assert text
        print("generation", round(512 / (time.monotonic() - start), 2),
              hashlib.sha256("".join(text).encode()).hexdigest(), flush=True)

    def image(color):
        buf = io.BytesIO()
        Image.new("RGB", (1152, 768), color).save(buf, "WEBP", lossless=True)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()

    images = [image(c) for c in ["blue", "green", "red"]]
    def chat():
        body = dict(model=model, max_tokens=12, temperature=0, enable_thinking=False,
                    messages=[dict(role="user", content=[
                        dict(type="image_url", image_url=dict(url=images[-1])),
                        dict(type="text", text="Reply only with the dominant color in English.")])])
        result = call("/v1/chat/completions", body)
        assert "red" in result["choices"][0]["message"]["content"].lower()

    health = call("/health")
    assert health["vision_loaded"]
    if mode == "disabled":
        assert not health["clef_ready"]
        assert call(route, short, expected=(404,)) == 404
        chat()
        stream(threading.Event())
        return
    assert health["clef_ready"] and health["clef_vision"]
    reference = call(route, short)
    visual = dict(short, images=images, state="Inspect the three images.",
                  questions={"last": dict(type="choice", instructions="What color fills the last image?",
                                          criteria=dict(red="red", blue="blue", green="green"))})
    baseline = call(route, visual)
    assert baseline["usage"]["input_tokens"] > 2048
    assert baseline["answers"]["last"]["choice"] == "red"
    with ThreadPoolExecutor(24) as pool:
        ready = threading.Event()
        generation = pool.submit(stream, ready)
        assert ready.wait(8)
        if mode == "idle":
            for _ in range(3):
                replies = list(pool.map(lambda _: call(route, short, 80, (429, 504)), range(16)))
                print("backpressure", dict(collections.Counter(replies)), flush=True)
                assert 504 in replies and not generation.done()
        else:
            assert call(route, visual) == baseline
        generation.result()
        assert call(route, short) == reference
        jobs = [pool.submit(chat), pool.submit(call, route, visual), pool.submit(chat)]
        assert jobs[1].result() == baseline
        for job in jobs:
            job.result()
    if mode == "idle":
        questions = {f"q{i}": dict(type="noul") for i in range(63)}
        questions["options"] = dict(type="choice", criteria={str(i): "candidate" for i in range(255)})
        task = dict(short, questions=questions, state="山" * 32)
        overhead = call(route, task)["usage"]["input_tokens"] - 32
        task["state"] = "山" * (65536 - overhead)
        assert call(route, task, 650, (504,)) == 504
        assert call(route, short) == reference
        full = call(route, task)
        assert full["usage"]["input_tokens"] == 65536 and len(full["answers"]) == 64
        p = full["answers"]["options"]["probabilities"]
        assert len(p) == 255 and all(math.isfinite(v) for v in p.values())
        assert abs(sum(p.values()) - 1) < .014
        print("64K cancellation, 64 questions and 255 options passed")
    assert call(route, short) == reference
    h = call("/health")
    assert h["clef_ready"] and h["clef_pending"] == 0
    print("cross-chunk media, shared cache and recovery passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["disabled", "idle", "interleaved"], required=True)
    args = parser.parse_args()
    run(args.port, args.model, args.mode)
