#!/usr/bin/env python3
"""Closing a client connection must free its request. Run on an idle listener."""
import argparse
import json
import socket
import time
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--model", default="qwen4-35b-a3b")
args = parser.parse_args()


def load():
    with urlopen(f"http://{args.host}:{args.port}/health", timeout=5) as reply:
        health = json.load(reply)
    return health["active_slots"], health["waiting_requests"]


def wait_for(want, limit):
    start = time.monotonic()
    while time.monotonic() - start < limit:
        if want(*load()):
            return time.monotonic() - start
        time.sleep(0.05)
    raise SystemExit(f"FAIL: active, waiting = {load()} after {limit}s")


def send(path="/v1/chat/completions", **extra):
    body = dict(model=args.model, max_tokens=4000, ignore_eos=True)
    if path == "/v1/completions":
        body["prompt"] = "Count upwards from one:"
    else:
        body["messages"] = [dict(role="user", content="Count upwards from one, in words.")]
    data = json.dumps(body | extra).encode()
    client = socket.create_connection((args.host, args.port), 5)
    client.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    return client


assert load() == (0, 0), "the listener is busy"
cases = [("chat", {}), ("json", dict(response_format=dict(type="json_object"))), ("stream", dict(stream=True)),
         ("completions", dict(path="/v1/completions")), ("messages", dict(path="/v1/messages")),
         ("responses", dict(path="/v1/responses", input="Count upwards from one, in words.", max_output_tokens=4000))]
for name, extra in cases:
    client = send(**extra)
    wait_for(lambda active, waiting: active == 1, 5)
    time.sleep(0.5)  # well into decoding
    assert load()[0] == 1, f"{name}: finished before the client left"
    client.close()
    print(f"{name}: freed in {wait_for(lambda active, waiting: active == 0, 3):.2f}s", flush=True)

# Requests still in the queue must go too.
clients = [send() for _ in range(24)]
wait_for(lambda active, waiting: active + waiting == 24, 10)
print("queued:", load(), flush=True)
for client in clients:
    client.close()
print(f"queue: freed in {wait_for(lambda active, waiting: active + waiting == 0, 5):.2f}s")
