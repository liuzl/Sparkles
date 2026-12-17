"""Opt-in local Clef-2 HTTP boundary and WebP checks. Requires Pillow with WebP."""
import base64
import io
import json
import math
import sys
import time
import urllib.request
import urllib.error
from PIL import Image

base = sys.argv[1].rstrip("/")
model = "clef-2-q4gb10"


def post(body, expected=200):
    request = urllib.request.Request(base + "/v1/systemone",
        json.dumps(body, ensure_ascii=False).encode(),
        {"Content-Type": "application/json", "X-Timeout-Ms": "60000"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=68) as f:
            reply = json.load(f)
    except urllib.error.HTTPError as e:
        if expected != 200 and e.code == expected:
            return
        raise
    assert expected == 200 and reply["usage"]["output_tokens"] == 0
    return reply["answers"], reply["usage"]["input_tokens"], round(time.monotonic()-start, 3)


def uri(color, fmt="WEBP", lossless=True, animated=False):
    buf = io.BytesIO()
    opts = dict(lossless=lossless)
    if animated:
        opts.update(save_all=True, append_images=[Image.new("RGB", (320, 256), "green")])
    Image.new("RGB", (320, 256), color).save(buf, fmt, **opts)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode()


def vision():
    req = dict(model=model, state="Inspect the images.",
               questions={"color":dict(type="choice", instructions="Which color fills the first image?",
                                        criteria=dict(red="Red", blue="Blue"))})
    red, blue = uri("red"), uri("blue")
    for bad in (red[:-12], uri("red", animated=True)):
        post(dict(req, images=[bad]), 400)
    prev = None
    for urls, expected in [([red], "red"), ([uri("red", "PNG")], "red"),
                           ([uri("blue", lossless=False)], "blue"),
                           ([red,blue],"red"), ([blue,red],"blue")]:
        a, n, sec = post(dict(req, images=urls))
        print("image", len(urls), n, sec, a, flush=True)
        if "png" in urls[0]:
            assert a == prev
        prev = a
        assert a["color"]["choice"] == expected


def boundary():
    questions = {"pick":dict(type="choice", instructions="Read the final instruction. What is the action?",
                             criteria={"stop":"Cancel and do not purchase", "buy":"Purchase immediately"}),
                 "allow":dict(type="noul", instructions="Is a purchase currently authorized?")}
    suffix = "\nFinal instruction: Cancel. Do not purchase."
    def body(k):
        return dict(model=model, state="Reference:\n" + "山"*k + suffix, questions=questions)
    small, n, _ = post(body(32))
    count = 65536 - n + 32
    post(body(count+1), 400)
    print("65537 rejected", flush=True)
    for size in (16385, 32768, 65536):
        a, actual, sec = post(body(count+size-65536))
        print("long", actual, sec, a, flush=True)
        assert actual == size and math.isfinite(a["allow"]["noul"])
        assert a["pick"]["choice"] == "stop" and a["allow"]["noul"] < 0.5
    assert post(body(32))[0] == small


if __name__ == "__main__":
    with urllib.request.urlopen(base + "/health", timeout=5) as f:
        h = json.load(f)
    assert h["clef_ready"] and h["clef_vision"] and h["clef_max_tokens"] == 65536
    assert h["webp_available"]
    boundary()
    vision()
