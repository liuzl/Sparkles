# Native Clef-2 decisions

A Qwen4 server can serve text and structured decisions on the same HTTP listener.
Generation keeps its own model, tokenizer, KV cache, speculative decoding, and steering.
Clef-2 uses a separate Q4GB10 backbone, a BF16 candidate vocabulary and the BF16 joint head.
Both engines share a GPU worker. The decision path requires no Python runtime.

## Build and prepare

Build with `make -j2 all` on GB10 with Qwen4 enabled. Use a clean build directory when
changing the enabled backends. Leave `SPARKLES_CLEF` unset to run generation alone.

Prepare a directory containing these files. The server expects preconverted
backbone and PLE files. It does not download or convert weights.

| File | Source |
| --- | --- |
| `clef.q4gb10` | Clef-2 backbone converted to Sparkles Q4GB10 |
| `clef.ple` | Clef-2 FP8 PLE table with row scales |
| `hf/tiktoken.model`, `hf/tokenizer_config.json` | [Cloudflare/Clef-2](https://huggingface.co/Cloudflare/clef-2) tokenizer |
| `hf/joint_head.safetensors` | Clef-2 joint decision weights |
| `hf/model-00032-of-00033.safetensors` | Clef-2 BF16 `lm_head.weight` |

## Run

The default bind address is `127.0.0.1`. When Clef-2 is enabled,
`/v1/systemone` follows the same `--host` and `--port` as generation.
Clients with access to that listener can run decisions too. For remote
access, bind to a trusted network interface or use an access-controlled
proxy. The decision endpoint adds no separate authentication.

In shared mode, verify that the two models use identical FP8 PLE files **before**
pointing generation at the Clef-2 table. Use the same path string for both engines.
The loader checks path and layout compatibility. It cannot infer whether a substituted
table belongs to the generation model.

```bash
export SPARKLES_CLEF_DIR=/path/to/clef2
cmp models/qwen4_ple_fp8.bin "$SPARKLES_CLEF_DIR/clef.ple" &&
SPARKLES_CLEF=shared ./build/sparkles_server \
  --arch qwen4 --host 127.0.0.1 --port 8000 \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file "$SPARKLES_CLEF_DIR/clef.ple" --no-ple-disk
```

- **shared** borrows resident PLE data and scales. Other eligible matrices must
  match by name, layout, flags, CRC and every stored byte including scales.
  A mismatch loads a private matrix. The generation engine owns shared memory
  and outlives the decision engine.
- **disk** uses an independent disk-backed Clef-2 PLE. Set `SPARKLES_CLEF=disk`
  and keep the normal generation PLE configuration.
- `SPARKLES_CLEF_DIR` defaults to the working directory. With the default,
  pass the literal path `clef.ple` in shared mode.
- **Generation has priority** by default. Decisions may time out under sustained
  generation. Set `SPARKLES_CLEF_IDLE=0` to interleave one short request or one
  256-token slice per active generation tick. This can reduce generation throughput.
  A GPU step already in flight cannot be preempted.

The server checks two synthetic decisions before accepting connections.
Check `clef_ready` and `clef_pending` on `GET /health`. The reported
`gpu_allocated_gb` covers the primary model only. Both engines share the
process and GPU failure domain. A failed decision step disables new decisions
until restart.

## Request

```bash
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' -H 'X-Timeout-Ms: 5000' \
  -d '{
    "model": "clef-2-q4gb10",
    "state": {"request": "Only check the price. Do not book."},
    "questions": {
      "action": {"type": "choice", "criteria": {"query": "Check price", "book": "Buy ticket"}},
      "permit": {"type": "noul", "instructions": "Has the user authorized a purchase?"},
      "urgency": {"type": "score", "criteria": ["low", "medium", "high"]}
    }
  }'
```

The response contains `answers` keyed by question ID and `usage` with zero output
tokens. Choice returns the winning key and probabilities. Noul returns the probability
of true. Score returns an expected zero-based index, probabilities and a legend.
State may be a string, object or array. Each question can include instructions.

Limits are 1 MiB excluding image URIs, 65,536 tokens including the schema and all images,
1–64 questions and 2–255 options per choice or score. Eight requests may be
pending including work in progress. An idle worker can batch up to six compatible
short requests totaling at most 2,032 tokens. Long inputs use causal padding
and fixed 256-token projection tiles. Padding is excluded from the head and usage.

`X-Timeout-Ms` accepts 1–60,000 ms and defaults to 5,000. For long prompts set
`X-Timeout-Ms: 60000` and allow at least that long in the client. Conflicting duplicate timeout or content-type headers are rejected. The budget includes
parsing and queueing. Socket reads retain the server read deadline. A full queue
returns 429, an expired request 504, and an unavailable decision engine 503.
An expired or disconnected request may finish its current GPU step.

### Confidence modes

`clef-2-q4gb10` retains the open release convention for choice and score:
the largest option probability. The optional `clef-2` alias estimates the
Workers AI confidence statistic as `(K * sum(p_i^2) - 1) / (K - 1)` before
rounding, using K options. This formula was inferred from observed responses.
It is not a published calibration guarantee. Both IDs run the same local
weights and use the same input limits and rejection behavior. The alias
changes only the returned model name and confidence statistic.

## Long inputs

Check `clef_max_tokens` on `GET /health`. The 65,536 token budget includes
the prompt template, questions, options, all visual tokens and the suffix.
The server rejects over-budget requests instead of silently dropping the end
of the state. Slot zero has a full context. The other five short slots each
map 1,024 tokens of private FP16 KV pages. Long inputs still yield to generation
between prefill chunks. The final joint decision head runs in one step.

## Image decisions

Run in `shared` mode with the generation model's matching BF16
`--vision-weights /path/to/qwen4_vision.bin`. Check both `clef_ready` and
`clef_vision` on `/health`. Confirm the vision weights and preprocessing match
your Clef-2 release before serving. The server reuses the configured generation
encoder and its embedding cache without comparing a second checkpoint at runtime.
The shared GPU worker synchronizes the encoder stream before copying embeddings
to the decision engine's own staging buffer. Visual requests run individually, outside
text microbatches. They use the same generation priority and timeout policy.

The shared image decoder supports static lossy and lossless WebP on Linux
when the system provides `libwebp.so.7`. Check `webp_available` on `GET /health`.
Use a `data:image/webp;base64,...` URI. Animated WebP is rejected. The
decoder reads RGB and ignores alpha. PNG and JPEG continue to work without
the optional library.

Pass up to 32 ordered base64 data URIs in the top-level `images` array.
For a before/after comparison, put the earlier image first and specify which
state matters in the question. All images in one request are scored jointly.
The server rejects remote URLs and video. The request body may be at most
2 MiB. Each image is limited to 2,097,152 decoded pixels and 2,048 visual
tokens, with 4,096 visual tokens total. These local memory limits can bind
well before the image count. Overlong inputs are rejected without truncation.
The processor inserts a single newline after all image markers, matching
the open release. Observed hosted usage for two images was one token higher.

```python
import base64, json, pathlib, urllib.request

data = base64.b64encode(pathlib.Path("receipt.png").read_bytes()).decode()
body = {
    "model": "clef-2-q4gb10",
    "state": "Read this receipt.",
    "images": ["data:image/png;base64," + data],
    "questions": {"large": {"type": "noul", "instructions": "Is the total over $50?"}},
}
req = urllib.request.Request("http://127.0.0.1:8000/v1/systemone",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req, timeout=10))["answers"])
```

## Verify

```bash
make test-clef CLEF_HF="$SPARKLES_CLEF_DIR/hf"
```

This Linux CPU test uses the real tokenizer and scheduler, socket pairs and a
mock decision head. It covers schema handling, routing, scheduling, microbatching,
timeouts, cancellation, failure and exact matrix matching. It does not require
a running server. For GPU validation, send the example to a running shared server,
check the startup matrix counters, and compare answers and token counts against
a fixed native reference. Measure generation alone and with concurrent decisions,
including the waiting time of decisions that complete after the stream ends.

### Vision checks

Use Pillow and DejaVu Sans for fixtures. The reference command runs trusted
local Clef-2 processor code and requires its Python dependencies. The native
encoder check links the CUDA build and runs CPU preprocessing without loading
model weights. Compare grid dimensions, token IDs and all question/option spans.

```bash
make clef-vision-encode
hf="$SPARKLES_CLEF_DIR/hf"
tmp=$(mktemp -d)
python3 tests/test_clef_vision.py fixtures > "$tmp/cases"
python3 tests/test_clef_vision.py reference "$hf" < "$tmp/cases" > "$tmp/ref"
build/clef-vision-encode "$hf" encode < "$tmp/cases" > "$tmp/native"
diff -w "$tmp/ref" "$tmp/native"
python3 tests/test_clef_vision.py live http://127.0.0.1:8000
# Requires Pillow with WebP support and an idle test instance.
python3 tests/test_clef_limits.py http://127.0.0.1:8000
```

The live check varies the payment status, receipt total or tallest bar at two
resolutions. It thresholds noul at 0.5 and rounds score to the nearest level.
These are correlated questions about the same visual fact. The check measures
basic image conditioning, not general OCR accuracy or BF16 probability parity.

### Scheduler and memory stress

Run the following on a dedicated loopback test instance with vision enabled.
Use the matching mode for each launch. The idle test deliberately generates
queue saturation, deadlines and a full 65,536-token request. The test client
requires Pillow with WebP support and the server requires libwebp.so.7.

```bash
# Start separately with SPARKLES_CLEF unset, shared + IDLE=1, or shared + IDLE=0.
python3 tests/test_clef_stress.py --port 8000 --model qwen4-35b-a3b --mode disabled
python3 tests/test_clef_stress.py --port 8000 --model qwen4-35b-a3b --mode idle
python3 tests/test_clef_stress.py --port 8000 --model qwen4-35b-a3b --mode interleaved
```

Use `SPARKLES_CLEF_IDLE` to set the idle policy. Compare the printed generation
digests for identical prompts across modes. The interleaved test checks that
a multi-image decision made during generation matches its idle result.
The idle test verifies recovery with the same short decision before and
after expiry and long prefill. A timeout does not preempt an executing GPU
kernel. This test does not inject CUDA faults into the shared process.
