# Qwen4-35B-A3B: mathematical parity and GB10 kernel audit

Audit date: 2026-12-04. Read-only inspection of the engine, container format, quantizer selectors, local Transformers reference, harness, hardware profile and quantization research. This report is the only file written. No engine execution, compilation, model load, quantization or GPU job was performed.

## Verdict

The engine implements the major architecture conventions correctly: grouped GDN V-head pairing, plain-weight GDN output norm, grouped HC/PLE norms, flat MTP hidden norm, post-hash PLE EOS semantics, contiguous expert gate/up splitting, interleaved QSA query/gate layout, split-half partial RoPE, and the correct sparse boundary/tail budget. PLE token history is explicitly included in rollback.

**Do not claim exact HF BF16 parity yet.** The current BF16 recipe controls weight storage, but activations and many operation outputs remain FP32. That is a different numerical computation from the supplied BF16 oracle. There is also a definite CLI blocker: the harness always supplies flags the executable rejects. MTP sampling and MTP logit dumping have independent correctness defects.

There is no GPU-derived latency, accuracy, acceptance-rate or register-spill evidence in this audit. Optimization estimates below are hypotheses bounded by the supplied hardware measurements, not benchmark results.

## 1. Ranked correctness findings and exact remedies

### F1 — CRITICAL integration blocker: the executable cannot run under the harness

**Evidence:** `bench/harness.py:315–326` (`autoresearch/qwen4-gb10`) unconditionally sends `--bench-json <path>` and `--dump-tokens <path>`, and sends `--eval-positions <csv>` for quality evaluation. src/main.cu:93–105 supports none of them and rejects unknown options. Every standard benchmark/needle invocation fails first on `--bench-json`; quality cannot reach inference either.

There are two further contract gaps after argument parsing is repaired:

- The harness does **not** automatically add `--bench`. Engine metrics currently print only under `--bench` (src/main.cu:169–181).
- The harness consumes `generated_token_ids`, or the requested token dump (`bench/harness.py:281–285`, `bench/harness.py:382–387`); the engine emits `output_tokens` (src/main.cu:179), which the parser ignores.
- Quality expects exactly `len(eval_positions) × vocab_size` little-endian FP32 values in requested position order (`bench/harness.py:560–561`, `bench/harness.py:598`). Existing `--dump-logits` writes only the final prompt position, with optional generated-token rows (src/qwen4_engine.cu:2053–2054, src/qwen4_engine.cu:2088–2089). Those are not arbitrary teacher-forced evaluation positions.

**Exact remedy:** implement all three flags in `main.cu`; write JSON with the harness's existing field names, write generated IDs to the requested token file, and expose `generated_token_ids` in machine-readable output. For evaluation, process the supplied token stream causally once and collect each requested prompt row at its zero-based position; preserve the caller's requested order, handle duplicates deliberately and reject out-of-range positions. Write only those rows to the evaluation file. The existing `qwen4_engine_forward_tokens(..., all_rows=true)` can supply chunks of up to four rows (src/qwen4_engine.cu:1811–1827), although a selective-head API will be much faster. Do not repair this by changing the oracle or pretending final-position logits satisfy the quality contract.

### F2 — HIGH exact-parity blocker: BF16 weights are used with a different activation/rounding graph

**Evidence:** activation arenas are `float*` (src/qwen4_engine.cu:124–178). Decode GEMV accumulates and writes FP32 with no BF16 output rounding (src/qwen4_kernels.cuh:152–185, src/qwen4_kernels.cuh:326–334). Standard RMSNorm outputs remain FP32 (src/qwen4_kernels.cuh:633–635); HC gates/mixes/residual additions remain FP32 (src/qwen4_kernels.cuh:652–663, src/qwen4_kernels.cuh:684–688, src/qwen4_kernels.cuh:1428–1430). The same is true of PLE operations, SiLU/SwiGLU and final logits.

The local HF `Qwen4MoeTextRMSNorm.forward` explicitly returns the input dtype at modeling_qwen4_moe.py:91–96. HF router weights are cast back to the router-logit dtype after renormalization at modeling_qwen4_moe.py:723; the engine leaves them FP32 at src/qwen4_kernels.cuh:1338–1339. HF BF16 linear operations, elementwise operations and residual outputs also introduce rounding absent here. Thus even a completely BF16 weight file is not a BF16 execution oracle. This is a confirmed numerical-contract difference; its model-level quality impact has not been measured.

**Exact remedy:** add a reference-precision execution mode that reproduces HF BF16 operation boundaries, using round-to-nearest BF16 followed by FP32 promotion where float scratch is convenient. Preserve FP32 reductions/softmax/GDN recurrent state where HF uses them. Include linear outputs, norm outputs, HC gate/mix/injection stages, PLE stages, expert intermediates and accumulation boundaries, and the LM-head output. Compare layer probes before choosing which roundings an optimized production mode may omit. Simply changing storage pointers to BF16 or rounding only final logits is insufficient. Bitwise equality can still depend on reduction/GEMM/backend association; state that separately from dtype parity.

### F3 — HIGH: explicitly specified GDN BF16 transitions are absent

**Evidence:** src/qwen4_kernels.cuh:770–771 computes beta directly in FP32, whereas HF computes BF16 `b.sigmoid()` before promotion to FP32 recurrence. src/qwen4_kernels.cuh:829 passes FP32 recurrent output directly to src/qwen4_kernels.cuh:857–861, which performs the entire gated RMSNorm product in FP32.

The supplied audit explicitly specifies the gated norm's intermediate BF16 conversion. Local HF additionally casts recurrent output back to the original BF16 dtype before this norm (modeling_qwen4_moe.py:448), rounds normalized values before multiplying the BF16 weight (modeling_qwen4_moe.py:117), then applies the FP32 sigmoid gate and rounds again (modeling_qwen4_moe.py:118–120). These are consequential repeated differences across 30 recurrent layers, even though the decay/state algebra is correct.

**Exact remedy:** in reference mode, round projected `b` to BF16, compute sigmoid and round beta to BF16 before FP32 state use. Round recurrent output to BF16 before RMS statistics; round normalized values to BF16, perform the BF16 weight multiplication with its BF16 output rounding, apply sigmoid to the BF16 projected gate promoted to FP32, and round the final gated output to BF16. Keep `A_log`, softplus/exp and state FP32. This is a focused instance of F2, not an additional independent quality penalty.

### F4 — HIGH: QSA pooled-key and cache precision differ at a discrete selection boundary

**Evidence:** raw indexer keys are FP32 (src/qwen4_kernels.cuh:894–898). Both block-key builders compute the four-token mean as FP32, immediately normalize that unrounded mean, then store FP16 (src/qwen4_kernels.cuh:945–962, src/qwen4_kernels.cuh:980–997). HF uses `keys.float().mean(...).to(k.dtype)` **before** `k_layernorm` (modeling_qwen4_moe.py:1345), and retains BF16 compressed keys. The main K/V caches are also FP16 rather than HF BF16 (src/qwen4_kernels.cuh:927–928). Norm/RoPE outputs and indexer queries remain FP32 in the engine.

**Exact remedy:** reference mode must round projected raw K to BF16, sum in FP32, round the mean to BF16 before normalization, and reproduce BF16 norm/RoPE outputs and BF16 KV/block-key cache values. A `__half` cache containing direct FP16 conversions of FP32 values is not equivalent. Keep an explicitly qualified FP16/FP8 production cache mode if desired. Compare block-selection overlap and score margins around the 512th block; small score differences can change the selected token set.

### F5 — HIGH: prefill and decode change operand precision at T=8/9

**Evidence:** src/qwen4_engine.cu:291–304 uses FP32 activations for custom GEMV when `T<=8`, but rounds activations to BF16 for `T>8`. Quantized weights are reconstructed to FP32 implicitly in decode, but explicitly rounded to BF16 in prefill (src/qwen4_kernels.cuh:355–356, src/qwen4_kernels.cuh:375–380). `cublasGemmEx` still writes FP32 (src/qwen4_engine.cu:315–317, src/qwen4_engine.cu:345–349). The comment calling the quantized fallback “exact W4A16/W8A16” at src/qwen4_engine.cu:321 is therefore too strong relative to its decode computation.

**Exact remedy:** define one numerical operand contract. For the HF reference path, use BF16-rounded inputs and BF16 operation outputs at every chunk size. For quantized parity, compare both kernels against the same explicitly reconstructed-weight/activation reference: either both use BF16-rounded reconstructed weights or both use the same unrounded reconstructed values. If production intentionally uses different prefill/decode precision, bound and report that drift separately. Test identical teacher-forced streams with chunk lengths 1/4/8/9/32/256, including the final short chunk.

### F6 — HIGH for non-greedy CLI use: MTP silently switches sampling to greedy verification

**Evidence:** `--temp` enables sampling (src/main.cu:74–76), but `use_mtp` checks only MTP availability/depth (src/qwen4_engine.cu:1966). After the first sampled prompt token, drafts and verified outputs use argmax (src/qwen4_engine.cu:2120–2121, src/qwen4_engine.cu:2144–2147, src/qwen4_engine.cu:2184–2187). The `kd==0` fallback can sample, so the resulting behavior also depends on remaining length.

**Exact remedy:** until correct stochastic speculative acceptance/residual sampling exists, require greedy mode for MTP or set `use_mtp = present && depth>0 && (greedy || temperature<=0)`, falling back to ordinary sampling for other requests. Do not imply that greedy acceptance preserves a temperature/top-p target distribution.

### F7 — HIGH diagnostic integrity: MTP omits verified rows from --dump-all-logits

**Evidence:** the normal path writes each committed decode row (src/qwen4_engine.cu:2088–2089); MTP verification copies only argmax IDs (src/qwen4_engine.cu:2140–2142) and emits tokens without copying/writing their logits (src/qwen4_engine.cu:2182–2193). Only prompt logits and the `kd==0` fallback are dumped. The file silently has fewer rows than the emitted sequence implies.

**Exact remedy:** before MTP cache refresh can reuse scratch, copy verifier logit rows `0..n_acc`, and write exactly the rows corresponding to tokens actually emitted, stopping at EOS/output limit. Exclude rejected speculative rows. Keep teacher-forced `--eval-positions` output (F1) a separate, explicit contract.

### Additional medium/conditional findings

- **Container validation is too permissive.** The loader validates magic/version/header dimensions (src/qwen4_engine.cu:1514–1526) but not payload bounds, per-record CRC/digests, required tensor presence, or supported flags. It silently ignores unknown tensor names (src/qwen4_engine.cu:1724). `Q4GB10_RFLAG_HAS_WHT_ROT` is declared (src/q4gb10_format.h:45) but has no implementation/rejection; accepting a rotated file without online rotation changes the model. Add a preflight manifest validation pass before allocating/loading weights; reject unsupported transforms/flags, shape mismatches and missing required tensors.
- **Expert/ shared fused paths bypass optional diagonal transforms.** `linear_forward` applies `diag_scale` (src/qwen4_engine.cu:284–289), but direct expert/shared gate-up/down launches consume unscaled inputs (src/qwen4_engine.cu:674–678, src/qwen4_engine.cu:694–699, src/qwen4_engine.cu:640–645, src/qwen4_engine.cu:740–760). Current base quantizer records have no transforms, so this is conditional, not a bug in the converting base file. Reject transforms on these tensors until all fused consumers apply the same branch-local scaling. Validate matched gate/up dtype, stride and transform assumptions too.
- **External PLE accepts incomplete shard sets.** Numeric concatenation is correct, but iteration stops on the first missing shard and accepts any nonempty prefix (src/qwen4_engine.cu:1292–1296, src/qwen4_engine.cu:1338–1345). A missing later shard can become an out-of-bounds gather. Validate all 128 expected BF16 `[1250028,128]` tensors and exactly 160003584 rows before loading; check row offsets/vocab metadata against the actual table.
- **MTP debug lacks context-capacity checks.** `qwen4_engine_mtp_step_debug` checks nonzero trunk position but no upper bound (src/qwen4_engine.cu:1949–1951). Normal generation bounds verify room; keep the debug API within allocated cache positions as well.
- **Benchmark interpretation:** decode timing includes the first CUDA Graph capture/instantiation (src/qwen4_engine.cu:2079, src/qwen4_engine.cu:1902–1913); each harness repetition launches a fresh process (`bench/harness.py:332`). The separate warmup process does not remove capture cost from later processes. Capture a graph before the measured decode interval without advancing model state, and report setup time separately. `peak_gpu_gb` is allocation bookkeeping, not a sampled system peak, and excludes host-mapped PLE; use the harness's unified-memory watchdog for admission.

## 2. Full HF-math checklist

“PASS algebra/layout” below means the indexed operations match the authoritative specification. It does not erase the precision failures above or claim runtime validation.

### 2.1 Configuration, normalization and Hyper-Connections

Defaults match the supplied architecture: 40 layers; QSA every fourth; 16/2 QSA heads of 256; partial RoPE 64 with theta 1e7; 4 indexer Q heads and one K of 128, ratio 4/budget 2048; GDN 16/32 heads of 128 with K=4; 256 experts/top-8/FF=512; PLE layer index 1, EOS 248044, 128 shards and padded total rows; eps 1e-6 (src/qwen4_config.h:83–120). Layer types and PLE presence are inferred from checkpoint records (src/qwen4_engine.cu:1555–1585, src/qwen4_engine.cu:1633–1640).

`load_f32_vec_from_rec` folds `1+w` only when requested and the record is not already flagged folded (src/qwen4_engine.cu:1474–1475). All requested norm families are covered:

| Norm tensor | Load/folding evidence | Runtime grouping evidence | Result |
|---|---|---|---|
| Trunk/MTP attention HC, MLP HC and final mixer `hc_norm` | Common binding src/qwen4_engine.cu:1647–1651; trunk/MTP final bindings src/qwen4_engine.cu:1734–1753 | src/qwen4_kernels.cuh:622–635, fused case src/qwen4_kernels.cuh:648–663: one RMS per stream, E=2048 | PASS: +1, four independent groups |
| `ple.norm_key`, `ple.norm_query`, `ple.norm_conv` | src/qwen4_engine.cu:1702–1704 | src/qwen4_kernels.cuh:542–575: independent key/query/conv RMS per E=2048 stream | PASS: +1, grouped |
| QSA `q_norm`, `k_norm` | src/qwen4_engine.cu:1680–1681 | src/qwen4_kernels.cuh:902–918: D=256 per head | PASS: +1, per head |
| Indexer `q_layernorm`, `k_layernorm` | src/qwen4_engine.cu:1683–1684 | Query Di=128 at src/qwen4_kernels.cuh:904–918; block keys src/qwen4_kernels.cuh:945–957 and src/qwen4_kernels.cuh:980–992 | PASS grouping/+1; FAIL precise dtype transitions, F4 |
| `mtp.pre_fc_norm_embedding` | src/qwen4_engine.cu:1742–1743 | src/qwen4_kernels.cuh:1729–1740, E=2048 | PASS: +1 |
| `mtp.pre_fc_norm_hidden` | src/qwen4_engine.cu:1744–1745 | src/qwen4_kernels.cuh:1743–1752, denominator hc*E=8192 | PASS: +1 and **flat 8192**, not grouped |
| `linear_attn.norm` | src/qwen4_engine.cu:1673, both transformation booleans false | src/qwen4_kernels.cuh:851–861, D=128 per V head | PASS: **plain w**, no +1; FAIL intermediate BF16 rounding, F3 |

The quantizer independently selects the same fold suffixes and explicitly excludes `linear_attn.norm` ([tools/quantize_q4gb10.py:82–95](../tools/quantize_q4gb10.py#L82), [tools/quantize_q4gb10.py:397–402](../tools/quantize_q4gb10.py#L397)). Fold flags prevent normal double folding. The loader should nevertheless reject a contradictory folded flag on the gated norm rather than trusting malformed metadata.

HC algebra is correct: embeddings are repeated across four streams (src/qwen4_kernels.cuh:397–400, src/qwen4_kernels.cuh:414–417); down logits are divided by hc **before** SiLU (src/qwen4_kernels.cuh:667–670); sigmoid up gates multiply normalized streams and are averaged (src/qwen4_kernels.cuh:683–688). Injection is `2*sigmoid(logit/hc)` and adds to unnormalized R (src/qwen4_kernels.cuh:652–658, src/qwen4_kernels.cuh:1428–1430). Final HC mixing feeds the head directly, with no extra final norm (src/qwen4_engine.cu:861–870).

### 2.2 GDN pairing, convolution and recurrence

- **PASS pairing in both paths:** the flag is declared at src/q4gb10_format.h:43, read from `in_proj_qkv` at src/qwen4_engine.cu:1662–1664, and passed to the common scan dispatch at src/qwen4_engine.cu:472–481. src/qwen4_kernels.cuh:793–794 selects `h/(Hv/Hk)` = `j//2` normally and `h%Hk` when flagged. Prefill changes ROWS=4 versus decode ROWS=1, not pairing semantics. Current converter flags start at zero ([tools/quantize_q4gb10.py:398](../tools/quantize_q4gb10.py#L398)), so unpermuted HF uses grouped pairing. A tiled file must also permute all V-associated qkv/conv/z/a/b/A/dt/output-column coordinates consistently; the flag does not perform those permutations or validate them.
- **PASS causal conv:** four taps in oldest-to-current order, three raw-input history frames, SiLU after the sum (src/qwen4_kernels.cuh:720–737). History is zeroed on reset (src/qwen4_engine.cu:1133–1137). Projection order/dimensions are qkv, z, a, b (src/qwen4_engine.cu:451–454).
- **PASS split/scaling:** q and k are contiguous first/second 2048 slices, V starts after both; Q L2 norm includes sum-of-squares eps 1e-6 and 1/sqrt(128), K only L2 (src/qwen4_kernels.cuh:751–765, src/qwen4_kernels.cuh:808–814).
- **PASS decay formula:** loader converts raw BF16 A to `-exp(A)` once unless precomputed (src/qwen4_engine.cu:1477–1478, src/qwen4_engine.cu:1671–1672); prep computes `exp(neg_exp_A*softplus(a+dt))` and sigmoid beta (src/qwen4_kernels.cuh:767–771). Precision exception is F3.
- **PASS update order:** `S*=decay`, dot with K, delta `(v-dot)*beta`, rank-one update, then Q readout (src/qwen4_kernels.cuh:810–829). Storage is transposed `[h,dv,dk]` rather than HF `[h,dk,dv]`, but contractions are consistent. State is FP32, initialized to zero (src/qwen4_engine.cu:1088–1089, src/qwen4_engine.cu:1134–1135).
- **PASS gate function:** RMS over D, plain norm weight, **sigmoid(z)** (src/qwen4_kernels.cuh:857–861), then output projection (src/qwen4_engine.cu:489–493). Exact gated-norm casting fails F3.
- **Prefill:** serial recurrent scan over T is mathematically equivalent to the audited WY/chunk-64 form modulo FP32 association; it is not the HF parallel implementation and does not reproduce its association bitwise.

### 2.3 PLE hash, reset, projections, gating, dilation and shards

- **PASS placement:** inferred layer 1 executes PLE before attention HC (src/qwen4_engine.cu:820–825).
- **PASS XOR and integer arithmetic for valid tokens:** decode src/qwen4_kernels.cuh:445–451 and batch src/qwen4_kernels.cuh:494–502 use the correct XOR of per-token products, modulus then head offset, with heads 0..7 bigram and 8..15 trigram. Metadata is loaded from the checkpoint (src/qwen4_engine.cu:1706–1708), not regenerated with a different seed. With the audited multipliers, the largest valid product is 5,886,047,582,964,040,311, below 2^63; all operands/products/XORs have clear sign bits. Thus unsigned C++ remainder equals HF signed-int64 remainder for valid nonnegative vocabulary IDs. Reject invalid token IDs rather than relying on this proof outside its domain.
- **PASS post-hash EOS semantics via lazy reset:** the engine does not physically overwrite old history with EOS when the current token equals EOS. Instead it hashes the current token with the old context, then shifts it into history (src/qwen4_kernels.cuh:437–457, src/qwen4_kernels.cuh:487–506). On the next token, encountering EOS cuts all older context (src/qwen4_kernels.cuh:439–442, src/qwen4_kernels.cuh:489–492). This is equivalent to the audit's canonical reset and HF `_shift_right_ignore_eos`, including the EOS token itself retaining prior context. Initialization uses 248044 (src/qwen4_engine.cu:1144–1147, src/qwen4_config.h:114); 248046 does not trigger a reset.
- **CPU evidence:** exhaustively compared lazy and canonical post-hash reset hashes over 3,279 sequences of lengths 1..7 from `{1,248046,248044}` (21,324 token steps), all 16 heads: identical. This validates the hash/reset state machine, not CUDA numerical kernels or actual checkpoint contents.
- **PASS projections/gate:** key `[8192,2048]` and value `[2048,2048]` at src/qwen4_engine.cu:421–427; grouped RMS key/query, dot divided by sqrt(2048), signed sqrt(max(abs(dot),1e-6)), sigmoid, repeated value per stream, then grouped norm_conv (src/qwen4_kernels.cuh:548–575). Precision caveat F2 applies to the BF16 HF elementwise/reduction boundaries.
- **PASS conv:** K=4/dilation=3, nine 8192-channel history frames; oldest/current tap alignment and shift are correct (src/qwen4_kernels.cuh:589–609, parameters src/qwen4_engine.cu:433–435). Adds `gated + silu(conv)` to R, not normalized R (src/qwen4_kernels.cuh:604).
- **PASS shard indexing for complete valid inputs:** shards are discovered in numeric ID order, destination offsets are cumulative byte counts, independent of file-read grouping (src/qwen4_engine.cu:1292–1335, src/qwen4_engine.cu:1373–1384). Global gather uses `row*128+column` (src/qwen4_kernels.cuh:464, src/qwen4_kernels.cuh:526–527). With 128 × 1250028 rows this matches the flattened HF table. Missing-shard validation is the conditional defect above; no 41 GB table was read for this review.

### 2.4 QSA and indexer

- **PASS q/gate layout:** source address is `((t*H+h)*2*D)` and gate is `src[D+i]` (src/qwen4_kernels.cuh:906–925), giving each head its own Q[256], gate[256]. Norm is before RoPE.
- **PASS text RoPE algebra:** frequency theta exponent `-2*i/nrot` (src/qwen4_kernels.cuh:43–48), split-half pair `(i,i+32)` (src/qwen4_kernels.cuh:111–121), only dims 0..63 changed; larger dimensions stay as copied in prep (src/qwen4_kernels.cuh:917–930). Defaults and inferred nrot=64 are correct (src/qwen4_config.h:94–95, src/qwen4_engine.cu:1619). One-dimensional position is equivalent for text where T=H=W; no general multimodal position interface is implemented. BF16 trigonometric/output rounding remains F2/F4.
- **PASS indexer split:** four contiguous Q heads use the beginning of `[640]`; raw K begins at `Hi*Di=512` (src/qwen4_kernels.cuh:894–908).
- **PASS pooling order algebra:** mean over the four raw K frames, then k norm, then RoPE at `b*ratio=4*b` (src/qwen4_kernels.cuh:945–962, src/qwen4_kernels.cuh:980–997). Cross-chunk block construction uses cached raw keys and constructs every newly complete block (src/qwen4_engine.cu:533–538). The missing pre-norm BF16 mean cast is F4.
- **PASS score ranking:** sum across four heads of ReLU(dot) (src/qwen4_kernels.cuh:1015–1024, src/qwen4_kernels.cuh:1040–1048). The engine omits the common positive `1/sqrt(128)` factor. It leaves rankings unchanged in real arithmetic; score values are not HF values, and finite-precision near-ties can still differ. Add the factor for score-level reference parity.
- **PASS dense/sparse boundary:** `n_blocks=(pos+1)/4`, dense if `<=512` (src/qwen4_kernels.cuh:1064–1072). First sparse position is **2051**, while positions 2048/2049/2050 retain 512 complete blocks plus 1/2/3 tail tokens.
- **PASS tie policy requested by this audit:** radix threshold selects all greater values, then lower-index threshold ties through contiguous prefix counts (src/qwen4_kernels.cuh:1085–1141). Complete blocks expand to 2048 tokens; the 0..3 tail is appended outside budget (src/qwen4_kernels.cuh:1145–1156). The implementation does not globally sort the selected blocks by score; attention to the same set is algebraically equivalent, with association differences. Local HF defaults to `torch.topk`, not stable sort (modeling_qwen4_moe.py:1104–1111, modeling_qwen4_moe.py:1225); lower-index tie behavior is an explicit deterministic engine policy, not a guarantee of HF's default topk. Compare with a deterministic reference when testing exact ties.
- **PASS attention:** GQA maps each eight Q heads to one KV head; scaling is 1/sqrt(256); online softmax and split merge correctly combine normalized attention; final elementwise sigmoid(gate) is applied once (src/qwen4_kernels.cuh:1180–1216, src/qwen4_kernels.cuh:1219–1263, src/qwen4_engine.cu:569–596). Dtype caveats remain.

### 2.5 MoE

- **PASS router algebra:** stable FP32 softmax across 256 experts, deterministic top-8, renormalization by selected sum (src/qwen4_kernels.cuh:1281–1340), dispatched with NS=8 (src/qwen4_engine.cu:652–662). Missing BF16 router-logit and final selected-weight roundings are F2.
- **PASS contiguous gate/up split:** converter divides the source expert row dimension in half, records gate and up separately ([tools/quantize_q4gb10.py:356–395](../tools/quantize_q4gb10.py#L356)), then invokes split conversion with that half-width ([tools/quantize_q4gb10.py:741–760](../tools/quantize_q4gb10.py#L741)). Runtime independently reads the gate/up descriptors (src/qwen4_engine.cu:1688–1693), never interleaved row pairs. Exact helper payload conversion was not executed in this audit.
- **PASS SwiGLU/down/reduce:** decode `silu(g)*u` (src/qwen4_kernels.cuh:1361–1365), grouped prefill same (src/qwen4_kernels.cuh:1666–1670); down then router-weighted sum (src/qwen4_kernels.cuh:1413–1420, prefill src/qwen4_kernels.cuh:1694–1696).
- **PASS shared scalar:** shared gate/up/SwiGLU, down, multiplied by one sigmoid scalar and added to routed sum (src/qwen4_kernels.cuh:1380–1386, src/qwen4_kernels.cuh:1422–1425; prefill src/qwen4_kernels.cuh:1698). HC injection uses the final sum.
- Base dimensions satisfy hardcoded vector widths and shared_ff==moe_ff assumptions. Custom formats with different shared FF widths or mismatched gate/up dtype/strides need validation or independent descriptors.

### 2.6 MTP and rollback

- **PASS audited input semantics:** full 8192 hidden norm and separate 2048 embedding norm (src/qwen4_kernels.cuh:1729–1752); embedding FC applied once per token, hidden FC applied to T*4 independent 2048 streams (src/qwen4_engine.cu:906–907), then broadcast embedding projection plus per-stream hidden projection (src/qwen4_kernels.cuh:1763–1768).
- **PASS block flow:** separate MTP QSA/cache, attention HC, MoE/HC, final HC and shared full LM head (src/qwen4_engine.cu:914–938). HF forward does not implement these weights, so this is parity with the supplied shape/ds4-derived MTP specification, not independently established HF forward parity. Multi-depth self-fed proposals can be approximate; greedy target verification must remain exact.
- **PASS prefill cache warming:** committed trunk R[t] and known next prompt token populate MTP keys at position t, including chunk boundaries (src/qwen4_engine.cu:1986–2023). `cache_only` skips attention output/MoE/head after building keys (src/qwen4_engine.cu:915–923); MTP keys depend only on its input HC, so this is valid.
- **PASS snapshot indexing:** verify inputs are `[cur,draft0,...]`; target row i predicts input i+1. Rejection after `n_acc` accepted drafts retains processed inputs 0..n_acc, restoring snapshot slot `n_acc` (src/qwen4_engine.cu:2127–2166). Only rejectable prefixes need snapshots; maximum rejection slot is K-1, matching three slots.
- **PASS GDN state/conv and PLE conv restoration:** snapshots occur after each of the first three token updates (src/qwen4_kernels.cuh:733–735, src/qwen4_kernels.cuh:830–832, src/qwen4_kernels.cuh:605–607); restore copies both GDN buffers and all nine PLE frames (src/qwen4_engine.cu:963–974).
- **PASS PLE prev[0..2]:** allocated as `ple_ngram_size=3` (src/qwen4_engine.cu:1039, src/qwen4_engine.cu:1119), batch hashing snapshots all three entries after each token (src/qwen4_kernels.cuh:505–511); restore copies all three (src/qwen4_engine.cu:976–979). Although only the newest two enter hashes, the third slot is consistently preserved. No rejected PLE token-history leak found statically.
- **PASS tail R and logical KV rollback design:** saved per-row trunk residual is selected at n_acc (src/qwen4_engine.cu:855–857, src/qwen4_engine.cu:2161–2166). Trunk KV/raw indexer entries beyond restored position are ignored by causal counts and overwritten before visibility; blocks are rebuilt on completion. MTP committed cache rows are refreshed from true trunk R (src/qwen4_engine.cu:2168–2179). Full KV copies are unnecessary for this append/overwrite design. EOS inside a fully accepted verify batch can leave internal position/state beyond the last emitted EOS, but generation terminates immediately; document that if exposing continuation state later.
- **FAIL sampling/logit dump:** F6/F7. Runtime forced-rejection parity at every depth remains untested and required.

### 2.7 CUDA Graph and CLI checklist

Decode graph capture and eager decode use the same enqueue function and device-resident token/position control (src/qwen4_engine.cu:1896–1917). Capture records operations without executing the recurrence twice; first launch executes the step. Dynamic QSA boundary/count and PLE hashing use the control pointer, so graph reuse across 2051 is structurally correct. All decode allocations are outside capture. Multi-token verification and MTP drafting are currently eager, not graph-captured (src/qwen4_engine.cu:2115–2142). No runtime capture test was run.

| Harness-facing feature | Status |
|---|---|
| `--model`, `--ple-dir`, newline `--token-ids-file`, `--max-tokens`, `--greedy` | Accepted; token parser accepts whitespace/commas (src/main.cu:59–73, src/qwen4_tokenizer.h:18–40) |
| `--bench-json`, `--dump-tokens`, `--eval-positions` | Missing; F1 |
| `--bench` | Implemented but harness does not add it |
| `--dump-logits` | Final prefill row only; incompatible with arbitrary eval positions |
| `--dump-all-logits` | Normal decode appends generated rows; MTP missing rows, F7; neither implements teacher-forced eval selection |
| stdout generated IDs | Wrong key `output_tokens`; expected `generated_token_ids` |
| `--mtp N`, `--no-graph`, `--max-ctx`, `--prefill-chunk` via extra engine args | Accepted; harness's own `--mtp` is a boolean ceiling-reporting option, not automatic engine draft-depth configuration (`bench/harness.py:914`) |

## 3. GB10 hot-kernel inventory and cost model

Use the supplied measured 48 SMs, 24 MiB L2, ~255 GB/s streaming reads, ~223 GB/s mixed read/write, 368.6 TFLOP/s NVFP4 and 212.3 TFLOP/s FP8 GEMMs ([docs/hardware_profile.md:12–34](hardware_profile.md#L12), [docs/hardware_profile.md:150–180](hardware_profile.md#L150), [docs/hardware_profile.md:204–214](hardware_profile.md#L204)). These large-GEMM FLOPS are not GEMV throughput. SM121 uses warp MMA, not tcgen05/wgmma; preserve the explicit compute_121a code-generation contract. Weights already use cudaMalloc; recovering an ATS allocation penalty is not an available optimization of this implementation.

Recipe B's supplied compulsory baseline is 2.335 GB active weights plus 132.3 MB state/history traffic per target step ([docs/quantization_research.md:228–241](quantization_research.md#L228)), approximately 9.16 ms read time plus 0.59 ms mixed state traffic before launches, cache/indexer and inefficient instructions. A measured cold GEMV rate below ~230 GB/s leaves room, but changing TFLOPS alone cannot beat weight bytes at batch one.

### 3.1 NVFP4 scale-sector analysis

The format swizzle is correct (src/q4gb10_format.h:99–102) and matches the supplied specification ([docs/quantization_research.md:318–329](quantization_research.md#L318)). Its current consumer is poorly aligned with that swizzle: one warp owns one row, lane l loads 32 codes at k=32*l and two scale bytes j=2*l,2*l+1 (src/qwen4_kernels.cuh:237–242). For a 1024-column iteration:

| Rows consuming j=0..63 | Useful scale bytes | Distinct 32-byte sectors | Sector bytes | Useful fraction |
|---|---:|---:|---:|---:|
| One row | 64 | 16 | 512 | 12.5% |
| Four consecutive rows, current CTA arrangement | 256 | 32 | 1024 | 25% |
| Rows {0,32,64,96,1,33,65,97} | 512 | 16 | 512 | 100% |

This address analysis was checked with CPU enumeration of the exact offset formula. **It does not mean each byte access fetches a whole 512-byte tile from DRAM.** The relevant transaction granularity here is 32-byte sectors, and other warps/CTAs can reuse sectors through L1/L2. Across a whole 128-row tile, every scale byte is eventually needed. The issue is redundant sector requests, scheduling distance, residency and instruction count. Measure both L2 requests and DRAM bytes before claiming the 8× isolated-row amplification reaches LPDDR.

### 3.2 Current launch geometry and fusion already present

src/qwen4_engine.cu:267–275 fixes ordinary GEMV to 128 threads/four output rows per CTA, with one warp computing each full K reduction. CTA counts for N={4,32,256,512,2048,4096,8192,248320} are {1,8,64,128,512,1024,2048,62080}. HC injection and GDN a/b underfill 48 SMs; HC down N=256 only has ~1.3 CTAs/SM; head has abundant work, so head split-K is not a general occupancy remedy. HC up has short K=256 and many tiny row reductions; it needs a different mapping from HC down K=8192.

The engine already fuses attention residual combine+next norm (src/qwen4_kernels.cuh:640), routed gate/up/SwiGLU (src/qwen4_kernels.cuh:1345), shared gate/up/SwiGLU (src/qwen4_kernels.cuh:1371), and down+weighted reduce+shared+HC injection (src/qwen4_kernels.cuh:1396). Do not propose these exact existing fusions as new gains. Down currently loops eight experts serially per row; T<=4 routed kernels still launch independently per token and do not deduplicate expert weights across tokens.

A source count for default T=1 decode is about **1,114 compute launches plus the tail-R memcpy**: 30×27 GDN-layer launches, 10×29 QSA-layer launches, 8 final-HC/head/argmax, 1 embedding and 5 PLE. Even no-op dense indexer score launches remain captured. At the hardware probe's 0.53 us/node this is an illustrative ~0.59 ms replay cost, versus ~2.25 ms eager launch cost. The exact graph schedule needs profiling; the supplied 400-node/0.212 ms model understates this engine's current node count.

### 3.3 Remaining hot paths

| Kernel family | Inspection and actionable bottleneck |
|---|---|
| BF16/FP8/NVFP4 dot and `gemv_kernel` | Native packed conversions and aligned streaming code loads already exist (src/qwen4_kernels.cuh:88–108, src/qwen4_kernels.cuh:152–308). Large live float2 fragments and replicated activation loads may limit instruction throughput/register occupancy; spills are **unproven** without compiler/SASS evidence. Tune pipelining and cache policy, not a software LUT. |
| Dense prefill/dequant | src/qwen4_engine.cu:302–349 rounds X and writes/reads BF16 expanded W tiles before each GEMM. Tensor-core native compressed GEMM can remove expansion traffic. |
| HC | Each mixer still has norm, down, activation, up, mix and often a separate tiny injection projection (src/qwen4_engine.cu:358–384). The initial grouped norm grid has only four CTAs in decode. |
| GDN | Separate conv/prep/scan/norm kernels (src/qwen4_engine.cu:459–490); scan retains state in registers over T, but loops T serially (src/qwen4_kernels.cuh:798–840). All 30 states exceed L2 in aggregate. |
| PLE | Hash+gather is already fused for decode; only 4096 table bytes/token. Main cost is projections and low-occupancy per-stream gate reductions. Do not stream or compress the whole table to optimize its tiny active-byte term. |
| QSA prep/pooling | One-warp CTAs, sincos repeated per head, separate completion updater; short-context launch overhead matters. Preserve causal pooling at 4*b and norm-before-RoPE. |
| Indexer scoring/select | Score kernel scans block keys independently for four heads (src/qwen4_kernels.cuh:1015–1022). Selection is **one CTA per token**, four full radix passes with atomics and serial 256-bin threshold/prefix work (src/qwen4_kernels.cuh:1085–1141), a long-context bottleneck despite parallel score generation. |
| Sparse attention/merge | One warp per Q head serially visits selected tokens and computes online softmax (src/qwen4_kernels.cuh:1199–1216). Eight Q heads share each KV head but do not explicitly share loaded K/V. Fixed 16 splits suit neither very short nor every long shape. |
| MoE prefill | Lists are built in one CTA (src/qwen4_kernels.cuh:1436–1454); grouped kernels launch across **all** 256 experts including empty experts (src/qwen4_engine.cu:740–760) and reuse only four token pairs at a time (src/qwen4_kernels.cuh:1479). These are SIMT dot kernels, not grouped tensor-core GEMMs. |
| MTP | Dense GEMV already reuses a weight row over T=2/4 (src/qwen4_engine.cu:270–273), and GDN state is loaded/stored once per verify block. Missing pieces are routed expert-union reuse, eager verify/draft launches, full-vocabulary draft head and costly prefix snapshots/restores. |
| LM head / argmax | Full FP8 head reads ~509.6 MB, about 2.0 ms at 255 GB/s; existing GPU argmax avoids full-logit D2H (src/qwen4_engine.cu:785–791). Logit buffer traffic is only ~2 MB read+write, so argmax fusion cannot save the head's weight scan. |

## 4. Ranked autoresearch optimization backlog

Ranking prioritizes expected single-user decode benefit, with prefill-only levers explicitly separated. Numbers are **screening targets**, conditional on a correct baseline and sufficient measured bottleneck time. They are not additive: geometry, coalescing and fusion often recover the same stalls. For scale, saving 1 ms from an 11 ms target step gives 1.10× throughput; divide by actual measured baseline before reporting speedup.

| Rank | Concrete experiment | Estimated impact to test | Evidence / qualification |
|---:|---|---|---|
| **1** | **Finish weight-reusing MTP verification T=2/3/4, graph-capture each fixed T, and add an indexed 32768-row draft head.** Keep full head for target verification; deduplicate routed expert unions across verify tokens and reuse weights across their token lists. Graph MTP draft/cache-refresh paths as well. | **~1–3 ms/emitted token** versus a strong no-MTP baseline if acceptance is good; another **~0.5–1 ms/emitted** can be the eager→graph component versus current MTP, overlapping that total. The supplied ideal B bound is ~1.37× for k=1, not a measured result. | Dense verify reuse already exists; expert reuse does not (src/qwen4_kernels.cuh:1354–1365, src/qwen4_kernels.cuh:1409–1420). Full draft head at src/qwen4_engine.cu:937; replacing ~509.6 MB by ~67.2 MB saves ~1.74 ms per draft at 255 GB/s before acceptance normalization. Start depth 1; measure accepted outputs/cycle, domain acceptance, union cardinality and snapshot traffic. A 32K row-ID gather view can avoid a second full head pack. Preserve target full-vocabulary decisions and prove rollback after every reject depth. |
| **2** | **Retile NVFP4 GEMV across rows that share swizzled scale sectors.** Try 8-row groups {r,r+32,r+64,r+96,r+1,...}, short K tiles, cooperative scale loads/shuffles/shared staging while retaining contiguous code loads. Apply to dense and expert helpers. | **~0.3–1.5 ms/target token** if current sector/instruction inefficiency reaches the memory system; near-zero DRAM gain if L2 already captures almost all reuse. | Scale address analysis above; src/qwen4_kernels.cuh:237–242, grouped expert equivalent src/qwen4_kernels.cuh:1594–1615. Base B has ~151 MB scale payload; even partial request amplification is material. Profile request sectors separately from DRAM sectors and keep one code/scale representation. |
| **3** | **Shape-specialize GEMV/control dispatch.** HC down N=256,K=8192: split K=2/4/8 with fused final reduction/activation. HC up K=256: subwarps/multiple rows per warp. Fuse GDN a+b into one control projection launch, or schedule them with qkv/z; fuse HC injection rows into HC-down work. Use persistent work queues only where they reduce dispatch/tails. | **~0.2–0.8 ms/target token** across 81 HC mixers, 30 a/b pairs and other skinny projections. | Fixed four-row mapping src/qwen4_engine.cu:267–275. Sweep CTA counts around 48/96/192/384, register footprint and vector width. Split-K extra traffic/reductions can lose on tiny matrices. For N>=2048 and especially 248320, prefer code/scale throughput and row tiling; do not blindly split K. |
| **4** | **Extend HC fusion through the small-rank bottleneck.** Produce partial down/injection products while grouped norm statistics are resident; merge and SiLU in one stage. Fuse up-projection sigmoid and per-stream mix. Fuse MoE HC injection with the next layer's grouped norm when stream ordering permits. | **~0.1–0.4 ms/target token**, mostly dispatch/low-occupancy reduction savings; potentially more only if current skinny GEMVs are inefficient. | Existing combine+norm is already present (src/qwen4_engine.cu:836–843). Full norm+W_down requires cross-stream statistics and synchronization: use staged partials or shared norm stats; a single CTA for the entire mixer would destroy parallelism. Preserve /4-before-SiLU, /4-before-inject-sigmoid, and raw-R residual semantics. |
| **5** | **Fuse and retile the GDN decode pipeline.** Combine convolution+Q/K preparation; use vectorized FP32 state loads/stores and multiple dv rows per warp; fuse scan→gated norm using a CTA that owns all dv for a head or staged head reductions. Fuse separate projection launches where practical. | **~0.1–0.4 ms/target token**; state read+write itself has a ~0.56 ms floor, so kernel fusion does not remove that compulsory traffic. | src/qwen4_engine.cu:451–490, src/qwen4_kernels.cuh:798–861. The existing per-dv scan does not have all head outputs for RMSNorm; global barriers cannot be replaced with unsafe warp synchronization. Guard register pressure and occupancy, and preserve F3's dtype contract in reference mode. |
| **6** | **Long-context QSA: hierarchical exact top-512, shared-KV attention tiles, then optional FP8 KV.** Score all four indexer heads with one shared loaded K tile; replace single-CTA full-context radix selection with distributed local candidates plus exact global selection/tie handling. Group the eight Q heads sharing KV and tune attention splits. Retain only the 0..3 raw indexer tail frames needed for pooling. | **~0.1–0.5 ms/token at 32K**, potentially **~0.5–3+ ms at 1M** if serial selection/attention dominates. FP8 KV **alone** has only ~0.08 ms/token compulsory read savings at saturated 2048 budget; larger gains require reuse/compute/selection improvements. | src/qwen4_kernels.cuh:1002–1263, src/qwen4_engine.cu:1083–1086. Indexer scan alone is ~671 MB/token at 1M before redundant head loads; FP8 main KV does not shrink protected indexer scans. Main FP8 KV saves ~11.8 GB at 1M across trunk+MTP; eliminating full FP32 raw indexer caches saves another ~5.9 GB with a correct ring-tail design. Quantize K/V with explicit scales and test retrieval; do not quantize indexer keys casually. |
| **7** | **Native compressed prefill GEMMs:** cuBLASLt NVFP4 `VEC16_UE4M3` for selected dense/shared matrices; native FP8 GEMM plus row-scale epilogue for FP8_ROW; grouped/active-expert tensor-core GEMMs instead of four-token SIMT expert loops. Cache heuristics per exact shape and pad tails. | **~2–4× faster eligible dense GEMM stages** at large T, more for badly bandwidth-limited expansion; **~0.2–1.5 ms/prompt token** is a screening range for prefill savings, not decode savings or a promised whole-model gain. | Current fallback src/qwen4_engine.cu:302–349; experts src/qwen4_kernels.cuh:1462–1674. Native FP4 requires **W4A4**, dynamic activation quantization and swizzled activation scales; it is not an exact W4A16 replacement. Validate matched quantized-activation reference first. FP8_ROW needs weight row scales applied to the correct output dimension. Keep the same-weight BF16-dequant fallback and never allocate a permanent expanded full model. |
| **8** | **Chunk-64 parallel GDN prefill using WY/triangular representation.** Parallelize chunk-local products and output computation, carry only chunk-boundary FP32 state; retain recurrent T<=4 verifier path. | **~3–10× faster GDN scan stage** for long prompts if serial scan dominates; **~0.1–0.8 ms/prompt token** candidate total prefill savings. No direct T=1 decode speedup. | Current src/qwen4_kernels.cuh:807–833 loops every token serially per state slice. Reuse the authoritative HF chunk math and compare state/output at every chunk boundary, with nonzero initial state and chunk tails. Keep conv causality and snapshot behavior. Whole-prefill speedup is limited by dense/expert GEMMs and attention. |
| **9** | **Fuse full LM-head GEMV with block top-1 reduction in greedy mode.** Emit one candidate per CTA plus a final global reduction; avoid materializing logits only when diagnostics/sampling do not need them. | **~0.005–0.03 ms/target token**, probably <0.3% of an 11 ms step by itself. | src/qwen4_engine.cu:864–870, src/qwen4_kernels.cuh:1780–1841. The ~2 ms full FP8 weight read remains; head geometry/FP8 instruction tuning can have additional independently measured benefits. Do not market argmax fusion as a millisecond-scale weight-bandwidth saving. Preserve lower-ID argmax ties and full logits when requested. |

## 5. Minimal qualification sequence after conversion finishes

1. Repair F1 and add a reference precision contract before interpreting KL/PPL. Run host-only CLI/help/format contract checks first; no full model load is needed to discover unknown flags.
2. Component comparisons against the pinned local HF implementation: every norm family/group, GDN head pairing and one-step state, PLE hashes/EOS/gate/conv, QSA split-half RoPE and pooling, router/experts. Explicitly compare intermediates before and after dtype boundaries.
3. Teacher-force identical token streams with chunk sizes 1/4/8/9/32/256 and graph on/off. Include positions 2047–2055, exact indexer ties, EOS 248044 versus 248046, and chunk crossings through every 4-token pooling residue.
4. For greedy MTP depths 1/2/3, force rejection after 0/1/2 accepted drafts, full acceptance, EOS in each slot and output/context-limit truncation. Compare next logits, all GDN states/conv histories, all nine PLE conv frames, all three PLE prev slots, tail R and visible KV/block keys against clean target replay. Include PLE EOS in rejected and accepted prefixes.
5. Once parity is bounded, run serialized stage timing and end-to-end harness control/candidate/control on the idle GPU. Capture graph setup separately; use real current node count, real achieved weight bandwidth, DRAM/L2 sectors and compiler register/spill data. For MTP report emitted tokens/cycle and accepted-token distributions, not draft acceptance alone. Qualify 32K/128K/target-max retrieval separately from short-context tokens/s.

## 6. Reproducibility boundary

Inspected source SHA256 values (repository files were untracked at audit time, so a commit alone cannot identify the inspected implementation):

| File | SHA256 |
|---|---|
| `bench/hf_math_audit.md` (`autoresearch/qwen4-gb10`) | `f8ccdf6ce7a0ebc9c775cca5c20cdc84b58ce01286158f34f783cf873405cc59` |
| src/qwen4_config.h | `a52f8d4809517106fb639d6d9659f3dd10c74e56119ce767c049f3099a51a186` |
| src/qwen4_kernels.cuh | `978606a5b84dd2f2049194191224e2edb02fe2e993a1bc44c42e871449d53f19` |
| src/qwen4_engine.cu | `4312ccc4bd246fda82b0406b07b671f68f1295c7de61505852b99c356c68c3c2` |
| src/main.cu | `b5d058755fb7bed77c3f4c27d3b66084d6785c8ecbb0fdb939ae7260b31e2b46` |
| src/q4gb10_format.h | `4b510ebc9466749c6f03b99fe3ea931c9b7a3a5d21305371399bf0e4b33e1bae` |
| `bench/harness.py` (`autoresearch/qwen4-gb10`) | `d32cdeff555195636dfa3e476eb9654a9e5c4de37665305cb254ae7603fa1f93` |

All component PASS results are static algebra/layout findings. Full checkpoint content, converted-file integrity, BF16 quality, graph replay, long-context performance and MTP acceptance remain to be demonstrated by the serialized qualification above.
