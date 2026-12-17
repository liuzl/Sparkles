# Native Clef-2 decisions

A Qwen4 server can serve text and structured decisions on one loopback listener.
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

Limits are 64 KiB per JSON body, 16,384 encoded tokens including the schema,
1–64 questions and 2–255 options per choice or score. Eight requests may be
pending including work in progress. An idle worker can batch up to six compatible
short requests totaling at most 2,032 tokens. Long inputs use causal padding
and fixed 256-token projection tiles. Padding is excluded from the head and usage.

`X-Timeout-Ms` accepts 1–15,000 ms and defaults to 5,000. The budget includes
parsing and queueing. Socket reads retain the server read deadline. A full queue
returns 429, an expired request 504, and an unavailable decision engine 503.
An expired or disconnected request may finish its current GPU step.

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
