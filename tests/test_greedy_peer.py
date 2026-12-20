"""Exercise an isolated server with SPARKLES_GREEDY_PEER=1, using synthetic traffic."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
from urllib.request import Request, urlopen


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(port, model):
    base = f"http://127.0.0.1:{port}"

    def health():
        with urlopen(base + "/health", timeout=5) as response:
            return json.load(response)

    def generate(i, delay=0):
        sleep(delay)
        prompt = (
            "0 0 1 2 3 4 5 6 7 8 9" if i == 0 else f"1 {i} Mon Tue Wed Thu Fri Sat Sun"
        )
        data = dict(
            model=model,
            prompt=prompt,
            temperature=0,
            seed=42,
            max_tokens=320,
            ignore_eos=True,
            stream=True,
        )
        req = Request(
            base + "/v1/completions",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        start = monotonic()
        text = []
        times = []
        done = False
        with urlopen(req, timeout=60) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                obj = json.loads(raw)
                for choice in obj["choices"]:
                    if choice.get("text"):
                        text.append(choice["text"])
                        times.append(monotonic())
        check(done and text, "incomplete stream")
        return hashlib.sha256("".join(text).encode()).digest(), round(
            1000 * (times[0] - start), 2
        )

    initial = health()
    check(
        initial.get("greedy_peer_active") == 0
        and not initial["active_slots"]
        and not initial["waiting_requests"],
        "expected idle peer-enabled server",
    )
    refs = {i: generate(i)[0] for i in (0, 2, 3, 4)}
    with ThreadPoolExecutor(2) as pool:
        for delay, turn in [(0, 2), (0.005, 3), (-0.005, 3), (0.25, 4), (-0.25, 4)]:
            before = health()["greedy_peer_requests"]
            jobs = [
                pool.submit(generate, i, max(0, delay if i else -delay))
                for i in (0, turn)
            ]
            overlap = False
            while not all(j.done() for j in jobs):
                state = health()
                overlap |= (
                    state["active_slots"] == 2 and state["greedy_peer_active"] == 1
                )
                sleep(0.03)
            results = [j.result() for j in jobs]
            check(
                overlap and health()["greedy_peer_requests"] == before + 1,
                "missing concurrent execution",
            )
            check(
                [r[0] for r in results] == [refs[0], refs[turn]],
                "stream differs from solo",
            )
            print(
                json.dumps(
                    dict(
                        delay=delay,
                        turn=turn,
                        first_ms=[r[1] for r in results],
                        match=True,
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    args = parser.parse_args()
    run(args.port, args.model)
