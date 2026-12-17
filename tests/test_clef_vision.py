"""Synthetic single-image checks. Requires Pillow and DejaVu Sans for fixtures."""
import base64
import io
import json
import statistics
import sys
import time
import urllib.request
from PIL import Image, ImageDraw, ImageFont


def cases():
    for kind, labels, question in [
        ("screen", ["PENDING", "APPROVED", "DECLINED"], "Which payment status is displayed?"),
        ("receipt", ["$12.00", "$45.00", "$98.00"], "What is the receipt total?"),
        ("chart", ["A", "B", "C"], "Which bar is tallest?"),
    ]:
        for variant, size in enumerate([(512, 352), (643, 419)]):
            for i, label in enumerate(labels):
                w, h = size
                im = Image.new("RGB", size, "white")
                d = ImageDraw.Draw(im)

                def text(x, y, s, pt, color="#172e49"):
                    font = ImageFont.truetype("DejaVuSans-Bold.ttf", pt)
                    d.text((x, y), s, anchor="mm", font=font, fill=color)

                if kind == "screen":
                    d.rectangle((0, 0, w, 70), fill="#254773")
                    text(w // 2, 35, "Payment dashboard", 28, "white")
                    text(w // 2, 130, "Status", 27)
                    text(w // 2, 208, label, 50)
                    text(w // 2, h - 42, "View history", 22)
                elif kind == "receipt":
                    text(w // 2, 53, "CAFE RECEIPT", 34)
                    text(w // 2, 128, "Order #205     Table 4", 23)
                    d.line((25, 173, w - 25, 173), fill="black", width=3)
                    text(w // 2, 235, "TOTAL   " + label, 43)
                    text(w // 2, h - 37, "Thank you!", 22)
                else:
                    text(w // 2, 34, "Daily sales", 28)
                    for j in range(3):
                        x = (j + 1) * w // 4
                        height = [218, 65, 124][(j - i) % 3]
                        d.rectangle((x - 40, h - 55 - height, x + 40, h - 55), fill="#147f83")
                        text(x, h - 28, labels[j], 26)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
                questions = {
                    "pick": dict(type="choice", instructions=question,
                                 criteria=dict(zip("abc", labels))),
                    "middle": dict(type="noul", instructions=question + " Is the answer " + labels[1] + "?"),
                    "index": dict(type="score", instructions=question, criteria=labels),
                }
                yield kind, variant, i, dict(model="clef-2-q4gb10", images=[uri],
                                            state="Use the image.", questions=questions)


def reference(path):
    from transformers import AutoProcessor
    from joint_schema_model import encode_record
    p = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    for line in sys.stdin:
        req = json.loads(line)
        req["images"] = [Image.open(io.BytesIO(base64.b64decode(s.split(",")[1]))).convert("RGB")
                         for s in req.get("images", [])]
        r = encode_record(p.tokenizer, req, processor=p)
        meta = [len(r.input_ids), len(r.questions)]
        for q in r.questions:
            meta.extend([q.question_type, *q.question_span, len(q.option_ids)])
            for span in q.option_spans:
                meta.extend(span)
        print(*r.input_ids, "|", *meta, "|", *(r.media["image_grid_thw"].flatten().tolist() if r.media else []))


def live(url):
    def post(body):
        req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Timeout-Ms": "15000"})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=20) as res:
            obj = json.load(res)
        ms = (time.monotonic() - start) * 1000
        assert obj["usage"]["output_tokens"] == 0
        return obj["answers"], obj["usage"]["input_tokens"], ms

    rows = []
    for kind, variant, i, body in cases():
        ans, n, ms = post(body)
        pick = ans["pick"]["choice"]
        p = ans["middle"]["noul"]
        score = ans["index"]["score"]
        assert pick in "abc" and 0 <= p <= 1 and 0 <= score <= 2
        rows.append([pick == "abc"[i], (p >= .5) == (i == 1), round(score) == i, ms])
        print(kind, variant, i, pick, p, score, n, round(ms, 1), flush=True)
    print("hits", [sum(r[k] for r in rows) for k in range(3)], "of", len(rows),
          "median_ms", round(statistics.median(r[3] for r in rows), 2))
    ans2, _, _ = post(body)
    assert ans == ans2, "cached repeat changed the answers"
    long = dict(body, state="Read the chart. " + "山" * 2200)
    a, n, ms = post(long)
    assert n > 2048 and post(long)[0] == a
    print("long repeat", n, a["pick"]["choice"], round(ms, 1))
    assert all(all(row[:3]) for row in rows), "one or more visual decisions failed"


if __name__ == "__main__":
    if sys.argv[1] == "reference":
        sys.path.insert(0, sys.argv[2])
        reference(sys.argv[2])
    elif sys.argv[1] == "fixtures":
        for _, _, _, req in cases():
            print(json.dumps(req))
    elif sys.argv[1] == "live":
        live(sys.argv[2])
    else:
        raise SystemExit("use fixtures, reference HF_DIR, or live BASE_URL")
