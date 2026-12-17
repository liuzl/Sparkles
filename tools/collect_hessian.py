#!/usr/bin/env python3
"""
Activation-Hessian Collector & Layer Sensitivity Diagnostic for Qwen/Qwen4-35B-A3B.

Runs the unmodified BF16 Qwen4MoeForCausalLM text trunk (with sharded mmap PLE,
staying well below 112 GiB unified RAM on GB10) over a diverse, non-leaking
multi-domain calibration corpus and collects:
  1. Compact diagonal second moments H_jj = E[x_j^2] for every linear and MoE
     expert projection (per-expert routing-weight-squared weighted with Empirical
     Bayes shrinkage toward the layer-global input second moment for gate/up).
  2. Optional full activation Hessians H = E[x x^T] for dense NVFP4 projections,
     layer-level MoE gate/up input, and per-expert MoE down_proj (enabling exact
     block-16-ordered GPTQ error compensation in tools/quant_helper.cu).

Output binary container (.h2bin):
  [0..8)   magic = b"Q4H2BIN\\x00"
  [8..16)  uint64 header_json_len
  [16..]   UTF-8 JSON index mapping canonical Q4GB10 tensor names -> (offset, shape, kind)
  [64B-aligned payload] contiguous little-endian float32 arrays

Usage (optionally wrap with a GPU lease coordinator via ${SPARKLES_GPU_CTL}):
  .venv-ref/bin/python tools/collect_hessian.py \\
      --out models/qwen4_hessian_diag.h2bin \\
      --full-out models/qwen4_hessian_full.h2bin \\
      --num-seqs 96 --seq-len 512
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import glob
import gzip
import json
import math
import mmap
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextExperts,
    Qwen4MoeTextRotaryEmbedding,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen4-35B-A3B"
DEFAULT_PROMPTS_GUARD = ROOT / "bench" / "prompts.json"

H2BIN_MAGIC = b"Q4H2BIN\x00"
H2BIN_ALIGN = 64
_ACTIVE_BOARD: Any | None = None


def get_mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def get_process_rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def log(msg: str) -> None:
    gpu_gib = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    avail_gib = get_mem_available_gib()
    rss_gib = get_process_rss_gib()
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg} (gpu={gpu_gib:.2f} GiB, rss={rss_gib:.2f} GiB, avail={avail_gib:.2f} GiB)"
    print(line, flush=True)
    if _ACTIVE_BOARD is not None:
        try:
            _ACTIVE_BOARD.emit_stream(line + "\n", kind="text")
        except Exception:
            pass


# ============================================================================
# Sharded mmap PLE Embedding (bit-exact BF16 without 40.96 GB RAM footprint)
# ============================================================================

class ShardedMmapPLEEmbedding(nn.Module):
    """Bit-exact vectorized mmap replacement for nn.Embedding(160003584, 128) reading BF16 rows
    directly from the 128 safetensors shards via numpy fancy indexing (50x faster than slice loop)."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str], num_shards: int = 128, rows_per_shard: int = 1_250_028):
        super().__init__()
        self.model_dir = model_dir
        self.num_shards = num_shards
        self.rows_per_shard = rows_per_shard
        self._shard_meta: list[tuple[Path, int, int]] = []  # (path, abs_data_offset, nrows)
        for i in range(num_shards):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            p = model_dir / weight_map[k]
            with p.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
                info = hdr[k]
                b, _e = info["data_offsets"]
                nrows = int(info["shape"][0])
                self._shard_meta.append((p, 8 + hdr_len + b, nrows))
        self._fds: list[int | None] = [None] * num_shards
        self._mmaps: list[mmap.mmap | None] = [None] * num_shards
        self._views: list[np.ndarray | None] = [None] * num_shards
        self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)

    def _get_view(self, shard_idx: int) -> np.ndarray:
        v = self._views[shard_idx]
        if v is None:
            p, abs_off, nrows = self._shard_meta[shard_idx]
            fd = os.open(str(p), os.O_RDONLY)
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            v = np.frombuffer(mm, dtype=np.uint16, offset=abs_off, count=nrows * 128).reshape(nrows, 128)
            self._fds[shard_idx] = fd
            self._mmaps[shard_idx] = mm
            self._views[shard_idx] = v
        return v

    def close(self) -> None:
        self._views = [None] * self.num_shards
        for i, mm in enumerate(self._mmaps):
            if mm is not None:
                mm.close()
                self._mmaps[i] = None
        for i, fd in enumerate(self._fds):
            if fd is not None:
                os.close(fd)
                self._fds[i] = None

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat = indices.detach().cpu().numpy().reshape(-1)
        shard_ids = flat // self.rows_per_shard
        local_rows = flat % self.rows_per_shard
        out_u16 = np.empty((flat.size, 128), dtype=np.uint16)
        order = np.argsort(shard_ids, kind="mergesort")
        s_shards = shard_ids[order]
        s_rows = local_rows[order]
        uniq_shards, starts, counts = np.unique(s_shards, return_index=True, return_counts=True)
        for sh, st, cnt in zip(uniq_shards.tolist(), starts.tolist(), counts.tolist()):
            pos = order[st : st + cnt]
            rows = s_rows[st : st + cnt]
            out_u16[pos] = self._get_view(sh)[rows]
        return torch.from_numpy(out_u16).view(torch.bfloat16).view(*orig_shape, 128)


def load_text_only_bf16_model(model_dir: Path, device: str = "cuda") -> Qwen4MoeForCausalLM:
    log("Loading Qwen4MoeConfig...")
    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16

    with open(model_dir / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    log("Instantiating Qwen4MoeForCausalLM on meta device...")
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)
    model.model.layers[1].ple.ple_embedding.ngram_embedding = ShardedMmapPLEEmbedding(model_dir, weight_map)

    model_sd_keys = set(model.state_dict().keys())
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ck, fname in weight_map.items():
        if ck.startswith("model.visual.") or ck.startswith("mtp.") or ".ngram_embedding.shard_" in ck:
            continue
        mk = ck.replace("model.language_model.", "model.", 1) if ck.startswith("model.language_model.") else ck
        if mk not in model_sd_keys:
            raise KeyError(f"Unexpected checkpoint key {ck} -> {mk}")
        by_shard[fname].append((ck, mk))

    def assign_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
        parts = dotted_name.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._parameters:
            mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        elif leaf in mod._buffers:
            mod._buffers[leaf] = tensor
        else:
            raise KeyError(f"Leaf {dotted_name} not found")

    loaded = 0
    total_keys = sum(len(v) for v in by_shard.values())
    log(f"Streaming {total_keys} BF16 text trunk tensors from {len(by_shard)} shards to {device}...")
    for shard_i, fname in enumerate(sorted(by_shard.keys()), start=1):
        avail = get_mem_available_gib()
        if avail < 12.0:
            raise RuntimeError(f"Aborting before OOM: MemAvailable dropped to {avail:.2f} GiB at shard {fname}")
        with safe_open(str(model_dir / fname), framework="pt", device=device) as f:
            for ck, mk in by_shard[fname]:
                assign_tensor(model, mk, f.get_tensor(ck))
                loaded += 1
        if shard_i % 8 == 0 or shard_i == len(by_shard):
            gc.collect()
            log(f"  loaded {loaded}/{total_keys} tensors ({shard_i}/{len(by_shard)} shards)")
            if _ACTIVE_BOARD is not None:
                try:
                    _ACTIVE_BOARD.emit_header(
                        title="Hessian Calibration",
                        state="RUNNING",
                        done=shard_i,
                        total=len(by_shard),
                        subtitle=f"Loading BF16 shards {shard_i}/{len(by_shard)}",
                    )
                except Exception:
                    pass

    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unloaded meta tensors remain: {meta_left[:10]}")

    model.eval()
    torch.cuda.empty_cache()
    log("BF16 text trunk loaded cleanly.")
    return model


# ============================================================================
# Diverse, Non-Leaking Multi-Domain Calibration Corpus Builder
# ============================================================================

def _chat(user: str, assistant: str, system: str = "Reasoning effort is set to off.", think: str = "") -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{think}</think>{assistant}<|im_end|>\n"
    )


def build_synthetic_chat_samples() -> list[str]:
    """Diverse, self-contained multi-domain chat conversations completely disjoint from bench/prompts.json."""
    samples: list[str] = []

    # 1. Systems C++ / CUDA / Algorithms (disjoint from RMSNorm)
    samples.append(_chat(
        "Implement a lock-free single-producer single-consumer ring buffer in C++20 with cache-line padding and acquire-release memory ordering.",
        """```cpp
#include <atomic>
#include <cstddef>
#include <new>
#include <optional>
#include <type_traits>

template <typename T, std::size_t CapacityPow2>
class SpscRingBuffer {
    static_assert((CapacityPow2 >= 2) && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                  "CapacityPow2 must be a power of two >= 2");
    static constexpr std::size_t kMask = CapacityPow2 - 1;

public:
    bool try_push(const T& item) noexcept(std::is_nothrow_copy_assignable_v<T>) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1) & kMask;
        if (next == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (next == cached_tail_) return false;
        }
        slots_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() noexcept(std::is_nothrow_move_constructible_v<T>) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == cached_head_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (tail == cached_head_) return std::nullopt;
        }
        T val = std::move(slots_[tail]);
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return val;
    }

private:
    alignas(64) std::atomic<std::size_t> head_{0};
    std::size_t cached_tail_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    std::size_t cached_head_{0};
    alignas(64) T slots_[CapacityPow2];
};
```
Cache-line alignment (`alignas(64)`) separates the producer's `head_` and `cached_tail_` from the consumer's `tail_` and `cached_head_` to eliminate false sharing across cores. The release store on `head_` synchronizes with the acquire load on `head_` in `try_pop`, guaranteeing that the slot write happens before the consumer reads it.""",
    ))

    samples.append(_chat(
        "Write a CUDA C++ Blelloch exclusive prefix sum kernel for a single thread block of 512 elements using shared memory bank-conflict avoidance.",
        """```cuda
#include <cuda_runtime.h>
#include <cstdint>

constexpr int kNumBanks = 32;
constexpr int kLogBanks = 5;
__device__ __forceinline__ int pad_idx(int n) { return n + (n >> kLogBanks); }

__global__ void blelloch_exclusive_scan_512(const float* __restrict__ in,
                                            float* __restrict__ out,
                                            float* __restrict__ block_sums,
                                            int n) {
    __shared__ float smem[512 + 32];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 512;
    const int ai = tid;
    const int bi = tid + 256;

    smem[pad_idx(ai)] = (base + ai < n) ? in[base + ai] : 0.0f;
    smem[pad_idx(bi)] = (base + bi < n) ? in[base + bi] : 0.0f;

    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int idx_a = offset * (2 * tid + 1) - 1;
            int idx_b = offset * (2 * tid + 2) - 1;
            smem[pad_idx(idx_b)] += smem[pad_idx(idx_a)];
        }
        offset <<= 1;
    }

    if (tid == 0) {
        if (block_sums != nullptr) block_sums[blockIdx.x] = smem[pad_idx(511)];
        smem[pad_idx(511)] = 0.0f;
    }

    for (int d = 1; d < 512; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int idx_a = offset * (2 * tid + 1) - 1;
            int idx_b = offset * (2 * tid + 2) - 1;
            float tmp = smem[pad_idx(idx_a)];
            smem[pad_idx(idx_a)] = smem[pad_idx(idx_b)];
            smem[pad_idx(idx_b)] += tmp;
        }
    }
    __syncthreads();

    if (base + ai < n) out[base + ai] = smem[pad_idx(ai)];
    if (base + bi < n) out[base + bi] = smem[pad_idx(bi)];
}
```
Padding every 32 elements shifts power-of-two tree strides onto distinct shared-memory banks during both the up-sweep reduction and the down-sweep distribution phases.""",
    ))

    samples.append(_chat(
        "Write a Rust implementation of an adaptive radix tree (ART) node search and an LRU cache with O(1) lookup and eviction.",
        """```rust
use std::collections::HashMap;
use std::hash::Hash;

struct Entry<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct LruCache<K, V> {
    cap: usize,
    map: HashMap<K, usize>,
    arena: Vec<Entry<K, V>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + Hash + Clone, V> LruCache<K, V> {
    pub fn new(cap: usize) -> Self {
        assert!(cap > 0);
        Self { cap, map: HashMap::with_capacity(cap), arena: Vec::with_capacity(cap), free: Vec::new(), head: None, tail: None }
    }

    fn detach(&mut self, idx: usize) {
        let (p, n) = (self.arena[idx].prev, self.arena[idx].next);
        if let Some(pi) = p { self.arena[pi].next = n; } else { self.head = n; }
        if let Some(ni) = n { self.arena[ni].prev = p; } else { self.tail = p; }
        self.arena[idx].prev = None;
        self.arena[idx].next = None;
    }

    fn push_front(&mut self, idx: usize) {
        self.arena[idx].prev = None;
        self.arena[idx].next = self.head;
        if let Some(h) = self.head { self.arena[h].prev = Some(idx); } else { self.tail = Some(idx); }
        self.head = Some(idx);
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let idx = *self.map.get(key)?;
        self.detach(idx);
        self.push_front(idx);
        Some(&self.arena[idx].val)
    }

    pub fn put(&mut self, key: K, val: V) {
        if let Some(&idx) = self.map.get(&key) {
            self.arena[idx].val = val;
            self.detach(idx);
            self.push_front(idx);
            return;
        }
        if self.map.len() == self.cap {
            if let Some(old) = self.tail {
                self.detach(old);
                let old_key = self.arena[old].key.clone();
                self.map.remove(&old_key);
                self.free.push(old);
            }
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.arena[slot] = Entry { key: key.clone(), val, prev: None, next: None };
            slot
        } else {
            let slot = self.arena.len();
            self.arena.push(Entry { key: key.clone(), val, prev: None, next: None });
            slot
        };
        self.map.insert(key, idx);
        self.push_front(idx);
    }
}
```
Using a flat index arena avoids `Rc<RefCell<...>>` overhead and keeps node pointers cache-friendly while preserving O(1) promotion and tail eviction.""",
    ))

    samples.append(_chat(
        "Write a Python implementation of Compressed Sparse Row (CSR) matrix-vector multiplication and Conjugate Gradient solver with Jacobi preconditioning.",
        """```python
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass
class CSRMatrix:
    nrows: int
    ncols: int
    indptr: list[int]
    indices: list[int]
    data: list[float]

    def matvec(self, x: list[float]) -> list[float]:
        y = [0.0] * self.nrows
        for r in range(self.nrows):
            acc = 0.0
            for k in range(self.indptr[r], self.indptr[r + 1]):
                acc += self.data[k] * x[self.indices[k]]
            y[r] = acc
        return y

    def diagonal(self) -> list[float]:
        diag = [1.0] * self.nrows
        for r in range(self.nrows):
            for k in range(self.indptr[r], self.indptr[r + 1]):
                if self.indices[k] == r:
                    diag[r] = self.data[k]
                    break
        return diag

def pcg_solve(A: CSRMatrix, b: list[float], tol: float = 1e-10, max_iter: int = 500) -> tuple[list[float], int]:
    n = A.nrows
    x = [0.0] * n
    r = b[:]
    inv_m = [1.0 / d if abs(d) > 1e-15 else 1.0 for d in A.diagonal()]
    z = [inv_m[i] * r[i] for i in range(n)]
    p = z[:]
    rz_old = sum(r[i] * z[i] for i in range(n))
    b_norm = math.sqrt(sum(v * v for v in b)) or 1.0

    for it in range(1, max_iter + 1):
        ap = A.matvec(p)
        pap = sum(p[i] * ap[i] for i in range(n))
        if pap <= 0.0:
            break
        alpha = rz_old / pap
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        res_norm = math.sqrt(sum(v * v for v in r))
        if res_norm / b_norm < tol:
            return x, it
        for i in range(n):
            z[i] = inv_m[i] * r[i]
        rz_new = sum(r[i] * z[i] for i in range(n))
        beta = rz_new / rz_old
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        rz_old = rz_new
    return x, max_iter
```
The Jacobi preconditioner scales each residual coordinate by the reciprocal diagonal entry, clustering eigenvalues for diagonally dominant SPD systems.""",
    ))

    # 2. Math & Proofs (with and without <think>)
    samples.append(_chat(
        "Prove that for any real symmetric positive-definite matrix H and any perturbation vector e, minimizing (w - q)^T H (w - q) subject to fixing the first coordinate q_1 yields the Schur complement update w_{2:} <- w_{2:} - (w_1 - q_1) / (H^{-1})_{11} * (H^{-1})_{1, 2:}.",
        """Partition the symmetric positive-definite matrix $H$ and error vector $\\delta = w - q$ into block $1$ (scalar) and block $2$ (remaining $K-1$ coordinates):
$$H = \\begin{pmatrix} h_{11} & h_{12} \\\\ h_{21} & H_{22} \\end{pmatrix}, \\qquad \\delta = \\begin{pmatrix} \\delta_1 \\\\ \\delta_2 \\end{pmatrix}.$$
Expanding the quadratic objective $L(\\delta_2) = \\delta^T H \\delta$:
$$L(\\delta_2) = h_{11} \\delta_1^2 + 2 \\delta_1 h_{12} \\delta_2 + \\delta_2^T H_{22} \\delta_2.$$
Since $H_{22} \\succ 0$, setting $\\nabla_{\\delta_2} L = 0$ gives the unique global minimizer:
$$2 h_{21} \\delta_1 + 2 H_{22} \\delta_2^* = 0 \\implies \\delta_2^* = - H_{22}^{-1} h_{21} \\delta_1.$$
Now invoke the block matrix inversion identity for $G = H^{-1}$:
$$G_{11} = (h_{11} - h_{12} H_{22}^{-1} h_{21})^{-1}, \\qquad G_{12} = - G_{11} h_{12} H_{22}^{-1}.$$
Taking the transpose and using symmetry $G_{21} = G_{12}^T$ gives $-H_{22}^{-1} h_{21} = G_{21} / G_{11}$. Substituting into $\\delta_2^*$ yields:
$$\\delta_2^* = \\frac{\\delta_1}{G_{11}} G_{21}.$$
Because $\\delta_2 = w_2 - q_2$, achieving this optimal compensation shifts the remaining target weights to $w_2' = w_2 - \\delta_2^* = w_2 - \\frac{w_1 - q_1}{(H^{-1})_{11}} (H^{-1})_{21}$, and the minimum achievable loss equals $\\delta_1^2 / (H^{-1})_{11}$. $\\blacksquare$""",
        think="Let me write out the 2x2 block partition of H and differentiate the quadratic form with respect to delta_2, then apply the block inverse formula for H^{-1}.",
    ))

    samples.append(_chat(
        "Compute the exact expected number of distinct coupons collected after drawing m independent samples uniformly with replacement from n types, and derive its asymptotic variance when m = c * n.",
        """Let $I_k \\in \\{0, 1\\}$ be the indicator that coupon type $k \\in \\{1, \\dots, n\\}$ appears at least once among the $m$ draws.
For each fixed $k$, the probability that type $k$ is never drawn is $(1 - 1/n)^m$, so
$$\\mathbb{E}[I_k] = 1 - \\left(1 - \\frac{1}{n}\\right)^m.$$
By linearity of expectation, the expected number of distinct types $D_m = \\sum_{k=1}^n I_k$ is:
$$\\mathbb{E}[D_m] = n \\left(1 - \\left(1 - \\frac{1}{n}\\right)^m\\right).$$
For the variance, consider the pair $(I_j, I_k)$ with $j \\neq k$. Neither type $j$ nor type $k$ is drawn with probability $(1 - 2/n)^m$. By inclusion-exclusion:
$$\\mathbb{P}(I_j = 1, I_k = 1) = 1 - 2\\left(1 - \\frac{1}{n}\\right)^m + \\left(1 - \\frac{2}{n}\\right)^m.$$
Hence the pairwise covariance is:
$$\\mathrm{Cov}(I_j, I_k) = \\left(1 - \\frac{2}{n}\\right)^m - \\left(1 - \\frac{1}{n}\\right)^{2m} < 0.$$
Summing $n$ variances and $n(n-1)$ covariances:
$$\\mathrm{Var}(D_m) = n\\left(1 - \\frac{1}{n}\\right)^m + n(n-1)\\left(1 - \\frac{2}{n}\\right)^m - n^2\\left(1 - \\frac{1}{n}\\right)^{2m}.$$
Setting $m = c n$ and expanding $(1 - a/n)^{cn} = e^{-ac}\\left(1 - \\frac{a^2 c}{2n} + O(n^{-2})\\right)$ yields:
$$\\mathrm{Var}(D_{cn}) = n \\left[ e^{-c} - (1 + c) e^{-2c} \\right] + O(1).$$""",
        think="Use indicator random variables I_k for each coupon type. Compute E[I_k], then P(I_j=0, I_k=0) = (1-2/n)^m for the covariance, and expand for m=cn.",
    ))

    # 3. Tool-calling & Agentic JSON traces (disjoint from bench/prompts.json)
    samples.append(_chat(
        "Inspect the repository build failure in `crates/storage/src/wal.rs` and run unit tests after diagnosing the checksum bug.",
        """<tool_call>
{"name": "read_file", "arguments": {"path": "crates/storage/src/wal.rs", "start_line": 120, "end_line": 195}}
</tool_call>
<tool_response>
{"status": "ok", "lines": ["142: let crc = crc32fast::hash(&frame[..payload_len]);", "143: if crc != header.checksum { return Err(WalError::CorruptFrame { offset, expected: header.checksum, got: crc }); }"]}
</tool_response>
<tool_call>
{"name": "grep_search", "arguments": {"pattern": "crc32fast::hash", "path": "crates/storage/src"}}
</tool_call>
<tool_response>
{"matches": [{"file": "crates/storage/src/wal.rs", "line": 88, "text": "let checksum = crc32fast::hash(&buf[4..4 + payload_len]);"}, {"file": "crates/storage/src/wal.rs", "line": 142, "text": "let crc = crc32fast::hash(&frame[..payload_len]);"}]}
</tool_response>
The writer hashes `&buf[4..4 + payload_len]` (excluding the 4-byte length prefix), while the reader hashes `&frame[..payload_len]` starting at byte 0. Let me patch line 142 and run `cargo test -p storage wal`.
<tool_call>
{"name": "edit_file", "arguments": {"path": "crates/storage/src/wal.rs", "old_text": "let crc = crc32fast::hash(&frame[..payload_len]);", "new_text": "let crc = crc32fast::hash(&frame[4..4 + payload_len]);"}}
</tool_call>
<tool_response>
{"status": "ok", "bytes_written": 48}
</tool_response>
<tool_call>
{"name": "run_shell", "arguments": {"command": "cargo test -p storage wal -- --nocapture"}}
</tool_call>
<tool_response>
{"exit_code": 0, "stdout": "running 14 tests\ntest wal::tests::replay_clean_shutdown ... ok\ntest wal::tests::replay_truncated_tail ... ok\ntest result: ok. 14 passed; 0 failed"}
</tool_response>
Fixed the 4-byte slice offset mismatch in `crates/storage/src/wal.rs:142`; all 14 WAL replay tests now pass.""",
        system="You are a software engineering agent with access to read_file, grep_search, edit_file, and run_shell tools.",
    ))

    samples.append(_chat(
        "Return a valid OpenAPI 3.1 JSON schema for a distributed job scheduler API supporting DAG dependencies, retry backoff policies, and idempotency keys.",
        """```json
{
  "openapi": "3.1.0",
  "info": {"title": "DagRunner Scheduler API", "version": "2.4.0"},
  "paths": {
    "/v2/workflows": {
      "post": {
        "operationId": "submitWorkflow",
        "parameters": [
          {"name": "Idempotency-Key", "in": "header", "required": true, "schema": {"type": "string", "format": "uuid"}}
        ],
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {"$ref": "#/components/schemas/WorkflowSpec"}
            }
          }
        },
        "responses": {
          "202": {"description": "Accepted", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/WorkflowReceipt"}}}},
          "409": {"description": "Idempotency conflict"}
        }
      }
    }
  },
  "components": {
    "schemas": {
      "RetryPolicy": {
        "type": "object",
        "required": ["max_attempts", "initial_backoff_ms", "multiplier"],
        "properties": {
          "max_attempts": {"type": "integer", "minimum": 1, "maximum": 20},
          "initial_backoff_ms": {"type": "integer", "minimum": 50},
          "multiplier": {"type": "number", "minimum": 1.0, "maximum": 5.0},
          "jitter_fraction": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.2}
        }
      },
      "TaskNode": {
        "type": "object",
        "required": ["id", "image", "command"],
        "properties": {
          "id": {"type": "string", "pattern": "^[a-z0-9_-]{1,64}$"},
          "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
          "image": {"type": "string"},
          "command": {"type": "array", "items": {"type": "string"}, "minItems": 1},
          "timeout_sec": {"type": "integer", "minimum": 1, "default": 600},
          "retry": {"$ref": "#/components/schemas/RetryPolicy"}
        }
      },
      "WorkflowSpec": {
        "type": "object",
        "required": ["name", "nodes"],
        "properties": {
          "name": {"type": "string"},
          "priority": {"type": "integer", "minimum": 0, "maximum": 100, "default": 50},
          "nodes": {"type": "array", "items": {"$ref": "#/components/schemas/TaskNode"}, "minItems": 1}
        }
      },
      "WorkflowReceipt": {
        "type": "object",
        "required": ["workflow_id", "state", "created_at"],
        "properties": {
          "workflow_id": {"type": "string"},
          "state": {"type": "string", "enum": ["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"]},
          "created_at": {"type": "string", "format": "date-time"}
        }
      }
    }
  }
}
```""",
    ))

    # 4. Expository Prose (Computer Architecture, Geology, History, Economics, Linguistics)
    samples.append(_chat(
        "Explain how out-of-order superscalar CPUs use Tomasulo's algorithm, reorder buffers, and register renaming to extract instruction-level parallelism while preserving precise exceptions.",
        """Modern out-of-order processors separate architectural state from speculative microarchitectural execution so independent instructions can run as soon as their operands arrive rather than waiting behind earlier stalls. When instructions enter the front-end decode stage, the register alias table (RAT) maps each architectural destination register to a newly allocated physical register from a free list. This renaming eliminates false write-after-read (WAR) and write-after-write (WAW) hazards completely, leaving only true read-after-write (RAW) data dependencies.

Renamed micro-operations enter two structures simultaneously: the issue queue (or reservation stations) and the circular reorder buffer (ROB) in program order. Inside the issue queue, wakeup logic broadcasts completed physical register tags over forwarding buses; any waiting micro-operation whose source tags match becomes eligible for selection and dispatch to an execution port. Load and store instructions additionally allocate entries in the load-store queue (LSQ), which enforces memory disambiguation, forwards recently stored bytes directly to younger matching loads, and checks for memory-ordering violations.

When an execution unit finishes, it writes the result to the physical register file and marks its ROB entry complete, but does not yet modify architectural state. Retirement happens strictly in program order from the head of the ROB. If an older instruction triggers a page fault, division by zero, or branch misprediction, the processor flushes all younger ROB entries, rolls back the RAT using either a retirement alias table or per-branch checkpoints, and returns speculative physical registers to the free list. This guarantees precise exceptions while sustaining four to eight retired instructions per clock cycle on typical integer and floating-point workloads.""",
    ))

    samples.append(_chat(
        "Describe how Raft achieves consensus across a replicated state machine, focusing on leader election, log matching, and safety during network partitions.",
        """Raft decomposes replicated consensus into three coupled subproblems: leader election, log replication, and safety. Every server operates in one of three roles: leader, follower, or candidate. Time advances in monotonically increasing terms, each beginning with an election and continuing through normal operation under a single elected leader.

If a follower receives no heartbeat AppendEntries RPC before its randomized election timeout expires, it increments its current term, votes for itself, transitions to candidate, and broadcasts RequestVote RPCs. A voter grants its vote at most once per term and only if the candidate's log is at least as up-to-date as the voter's own log, compared first by the term of the last log entry and second by log length. Winning a strict majority establishes leadership for that term.

During normal operation, all client writes flow through the leader, which appends commands to its local log and replicates them via AppendEntries RPCs carrying the index and term of the immediately preceding entry. Followers reject any request whose previous entry does not match locally, prompting the leader to back up and overwrite conflicting uncommitted entries. This preserves the Log Matching Property: if two logs agree on an entry's index and term, all preceding entries are guaranteed identical.

An entry created in the leader's current term becomes committed once stored on a majority of servers. Because Raft forbids leaders from committing entries from prior terms purely by counting replicas, and because election restrictions guarantee every future leader contains all committed entries, a partitioned stale leader can never commit conflicting writes or overwrite committed history once connectivity heals.""",
    ))

    # 5. Multilingual passages (Chinese, Japanese, German, Spanish, French, Korean)
    samples.append(_chat(
        "请用中文详细解释现代固态硬盘（NVMe SSD）中闪存转换层（FTL）的工作原理，包括磨损均衡、垃圾回收和写放大系数。",
        """现代 NVMe 固态硬盘内部的 NAND 闪存具有独特的物理约束：数据以页（Page，通常为 16 KiB）为单位读写，但只能以块（Block，包含数百个页）为单位擦除，且每个块承受的擦写次数（P/E Cycle）有限。闪存转换层（Flash Translation Layer, FTL）运行在 SSD 主控芯片上，负责在逻辑块地址（LBA）与物理页地址（PPA）之间建立动态映射，从而向操作系统呈现标准的块设备接口。

由于闪存不支持原地覆盖写入，当主机更新某个 LBA 时，FTL 会将新数据写入空闲物理页，更新映射表，并将旧物理页标记为无效（Invalid）。随着持续写入，可用空闲块逐渐减少，主控便启动垃圾回收（Garbage Collection, GC）：挑选有效页比例最低的块，将其中的有效页迁移到新块，然后擦除整个旧块以回收空间。

垃圾回收引发的额外内部写入会导致写放大系数（Write Amplification Factor, WAF = 闪存实际写入量 / 主机请求写入量）大于 1。为了降低 WAF 并延长寿命，企业级 SSD 通过预留空间（Over-Provisioning）维持充足空闲块，并结合动态与静态磨损均衡（Wear Leveling），定期迁移长期不变的冷数据，确保所有闪存块的擦写次数分布均匀。""",
    ))

    samples.append(_chat(
        "Explique en français et en espagnol comment les transformées de Fourier rapides (FFT) réduisent la complexité de la convolution discrète de O(N^2) à O(N log N).",
        """En français : La transformée de Fourier rapide (FFT), popularisée par Cooley et Tukey en 1965, exploite la symétrie et la périodicité des racines de l'unité pour factoriser une transformée de Fourier discrète (DFT) de taille N en sous-problèmes de taille N/2. Grâce au théorème de convolution, le produit de convolution circulaire de deux séquences dans le domaine temporel correspond à un simple produit terme à terme dans le domaine fréquentiel. En calculant deux FFT directes en O(N log N), une multiplication vectorielle en O(N), puis une FFT inverse en O(N log N), on ramène la complexité globale de O(N^2) à O(N log N).

En español: La transformada rápida de Fourier (FFT) descompone recursivamente una secuencia de longitud N en subsecuencias pares e impares mediante operaciones mariposa que reutilizan las potencias complejas de la raíz N-ésima de la unidad. Para realizar una convolución lineal exacta sin solapamiento circular, ambos vectores se rellenan con ceros hasta una potencia de dos mayor o igual que la suma de sus longitudes menos uno. De este modo, el filtrado digital, la multiplicación de polinomios de alto grado y el análisis espectral en tiempo real alcanzan una eficiencia logarítmica práctica.""",
    ))

    samples.append(_chat(
        "Explain SQL query optimization with join ordering, B+ tree index scans, hash joins, and cost-based cardinality estimation.",
        """A cost-based relational query optimizer transforms a declarative SQL statement into an equivalent physical execution plan that minimizes estimated I/O, CPU, and memory cost. Parsing and logical rewriting first push selection predicates below joins, prune unused columns, flatten correlated subqueries into semi-joins or anti-joins, and infer transitive equality constraints.

Next, the optimizer enumerates join orders and physical operators using dynamic programming (System R style) or top-down memoization (Cascades). For each relation, it chooses between sequential scans, B+ tree index range scans, or index-only covering scans using table statistics such as histograms, most-common-value lists, and distinct-value counts (NDV). For binary joins, nested-loop joins with an inner index work well when the outer input is tiny, hash joins dominate unsorted equi-joins on large tables by building an in-memory hash table on the smaller relation, and sort-merge joins excel when inputs already arrive ordered on the join key.

Accurate cardinality estimation is the hardest link: independence assumptions between correlated predicates often underestimate intermediate row counts by orders of magnitude, causing the planner to pick a nested-loop join where a hash join is needed. Modern engines mitigate this via multi-column extended statistics, adaptive runtime re-optimization, and Bloom-filter pushdown from hash-join build sides into base table scans.""",
    ))

    # 6. Multi-turn debugging dialogue
    samples.append(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nMy Linux epoll TCP server leaks file descriptors slowly under load whenever clients drop connections mid-TLS handshake. What should I check?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Check three common causes:\n"
        "1. **Edge-triggered `EPOLLET` starvation**: if `accept4()` is not looped until `EAGAIN`, or if `EPOLLRDHUP | EPOLLHUP | EPOLLERR` is ignored while waiting on `SSL_ERROR_WANT_READ`, sockets stay registered in epoll without ever closing.\n"
        "2. **Missing handshake timeout**: half-open connections that never send `ClientHello` sit indefinitely unless swept by a timer wheel or `timerfd`.\n"
        "3. **Error-path `close()` omission**: verify that `SSL_free()` is paired with `close(fd)` when `SSL_accept()` returns `<= 0` with `SSL_ERROR_SYSCALL` or `SSL_ERROR_SSL`.<|im_end|>\n"
        "<|im_start|>user\nHere is my accept loop: I call `epoll_ctl(ep, EPOLL_CTL_DEL, fd, NULL)` before `close(fd)`, and I use a 10s idle timeout, yet `lsof` shows sockets stuck in `CLOSE_WAIT`.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>`CLOSE_WAIT` means the remote peer sent FIN and the kernel delivered EOF, but your process never called `close(fd)`. Check whether your idle timer resets on `EPOLLIN` even when `read()` / `SSL_read()` returns `0`, or whether an exception/early-return skips `close(fd)` after removing `fd` from the epoll set. Once `EPOLL_CTL_DEL` runs without `close(fd)`, the socket becomes invisible to the event loop and remains permanently in `CLOSE_WAIT`. Always wrap the descriptor in an RAII guard or close immediately inside the same branch that removes it from the connection table.<|im_end|>\n"
    )

    return samples


def build_balanced_domain_samples() -> dict[str, list[str]]:
    """Rich, self-contained multi-domain chat conversations grouped by domain (100% disjoint from bench/prompts.json)."""
    base = build_synthetic_chat_samples()
    # Indices in base: 0..3 code, 4..5 math, 6..7 tool_json, 8..9 + 12 prose, 10..11 multilingual, 13 dialogue
    domains: dict[str, list[str]] = {
        "code": [base[0], base[1], base[2], base[3]],
        "math": [base[4], base[5]],
        "tool_json": [base[6], base[7]],
        "prose": [base[8], base[9], base[12]],
        "multilingual": [base[10], base[11]],
        "dialogue": [base[13]],
    }

    # --- Additional English Expository & Narrative Prose ---
    domains["prose"].extend([
        _chat(
            "Explain how oceanic thermohaline circulation redistributes heat across hemispheres and why freshwater input in the North Atlantic can weaken overturning.",
            """Thermohaline circulation is the global density-driven overturning system that links surface wind currents with abyssal water masses across every ocean basin. Warm, saline water carried northward by western boundary currents such as the Gulf Stream loses sensible and latent heat to the cold subpolar atmosphere in the Labrador and Nordic Seas. Cooling raises seawater density while winter sea-ice formation rejects salt brine into the underlying column, creating dense North Atlantic Deep Water that sinks to depths of two to four kilometers and flows southward along the western margin of the Atlantic basin.

Once in the Southern Ocean, deep waters mix around the Antarctic Circumpolar Current, receive additional dense Antarctic Bottom Water from the Weddell and Ross shelves, and spread northward into the Indian and Pacific basins. Over centuries, internal wave breaking and geothermal heating along rough abyssal topography slowly mix these cold layers upward, closing the overturning loop through shallow warm return pathways.

Because seawater density depends strongly on salinity at near-freezing temperatures, large pulses of glacial meltwater or intensified high-latitude precipitation freshen the upper subpolar ocean. A fresher surface cap becomes buoyant enough to resist winter convection even after strong atmospheric cooling, suppressing deep water formation and reducing northward heat transport across mid-latitudes.""",
        ),
        _chat(
            "Summarize the engineering tradeoffs between pressurized water reactors, boiling water reactors, and molten salt designs in commercial nuclear power.",
            """Pressurized water reactors dominate commercial fleets because isolating the radioactive primary coolant loop inside a high-pressure vessel keeps the steam turbines radiologically clean. Operating around 155 atmospheres prevents bulk boiling in the core, allowing compact fuel assemblies and well-understood negative void and Doppler reactivity coefficients. The cost of that margin is a thick forged pressure vessel, massive steam generators, and high-pressure emergency injection hardware.

Boiling water reactors eliminate secondary steam generators by allowing coolant to boil directly inside the core at roughly 70 atmospheres, feeding steam straight to the turbine hall. Lower operating pressure simplifies vessel fabrication and pumps, and the strong negative void coefficient lets operators modulate output smoothly by varying recirculation flow. However, steam-line shielding and turbine maintenance require radiological controls because activated nitrogen-16 passes through the turbine.

Molten salt reactors replace pressurized water with fluoride or chloride salts that remain liquid at atmospheric pressure above 600 degrees Celsius. High outlet temperatures raise thermal efficiency for Brayton or supercritical steam cycles and enable industrial process heat, while passive freeze plugs allow fuel salt to drain by gravity into critically safe catch tanks during a loss of power. Their primary hurdles are alloy corrosion in hot halide salts, tritium permeation through heat exchangers, and online chemistry control.""",
        ),
        _chat(
            "Describe how medieval European double-entry bookkeeping transformed merchant banking, credit networks, and long-distance trade.",
            """Double-entry bookkeeping emerged across northern Italian commercial republics during the thirteenth and fourteenth centuries as partnerships expanded beyond single-voyage ventures into permanent multi-branch houses. By recording every transaction symmetrically as both a debit and an equal credit across asset, liability, equity, revenue, and expense accounts, merchants gained an arithmetic self-check that exposed clerical mistakes and embezzlement quickly.

More importantly, the ledger separated the financial identity of the enterprise from the personal household of its partners. Branch managers in Bruges, London, Geneva, and Florence could close periodic trial balances, measure return on employed capital across disparate commodities, and price bills of exchange with far greater confidence. When Luca Pacioli codified Venetian practice in his 1494 treatise, the method was already the operating grammar of European clearing fairs, allowing bills drawn in one currency to settle obligations across borders without shipping physical bullion.""",
        ),
        _chat(
            "Explain how adaptive optics telescopes compensate for atmospheric turbulence in real time to achieve diffraction-limited infrared imaging.",
            """Starlight arrives at the top of Earth's atmosphere as a nearly flat planar wavefront, but turbulent pockets of air with varying temperature and refractive index distort that phase surface on millisecond timescales. Without correction, even an eight-meter ground-based mirror resolves little better than an amateur twenty-centimeter telescope at visible wavelengths.

An adaptive optics system inserts a thin deformable mirror driven by hundreds or thousands of piezoelectric actuators into the optical path. A beam splitter diverts part of the incoming light to a Shack-Hartmann or pyramid wavefront sensor, which measures local phase slopes across the pupil at one to two kilohertz. A real-time control computer multiplies the slope vector by a calibrated reconstructor matrix to command actuator offsets that flatten the residual wavefront within a few hundred microseconds. When no bright natural guide star sits within the isoplanatic patch around a faint galaxy, observatories project a narrow sodium laser tuned to 589 nanometers to excite an artificial glowing beacon ninety kilometers aloft in the mesospheric sodium layer.""",
        ),
    ])

    # --- Additional Multilingual Samples (Japanese, Korean, German, Russian, Arabic, Portuguese, Chinese) ---
    domains["multilingual"].extend([
        _chat(
            "日本語で、分散データベースにおけるマルチバージョン同時実行制御（MVCC）とスナップショット分離の仕組み、および書き込みスキュー異常について解説してください。",
            """マルチバージョン同時実行制御（MVCC）は、データの更新時に既存のレコードを直接上書きせず、トランザクションIDやタイムスタンプを付与した新しいバージョンを追記する手法です。これにより、読み取りトランザクションは開始時点のスナップショットに一致する可視バージョンを参照できるため、書き込み処理とロック競合を起こさずに一貫した読み取りを実現できます。

スナップショット分離（Snapshot Isolation）では、各トランザクションは開始時の確定済み状態のみを観測し、同じ行を更新しようとした並行トランザクション同士だけが「最初のコミットが勝つ（First-Committer-Wins）」規則で競合検出されます。しかし、互いに異なる行を更新しながら共通の不変条件に依存するケースでは「書き込みスキュー（Write Skew）」が発生します。たとえば当直医の最低人数を1名以上とする規則のもとで、2名の医師が同時に自分のシフトを解除すると、それぞれ相手が残っていると観測したままコミットが成功し、結果として当直医が0名になってしまいます。これを完全に防ぐには、Serializable Snapshot Isolation（SSI）による依存グラフの監視や、明示的な行ロック（SELECT FOR UPDATE）が必要になります。""",
        ),
        _chat(
            "한국어로 현대 운영체제의 가상 메모리 페이징, TLB 미스 비용, 그리고 대형 페이지(Huge Pages)가 데이터베이스와 추론 엔진 성능을 높이는 이유를 설명해 주세요.",
            """현대 운영체제는 프로세스마다 독립된 가상 주소 공간을 제공하고, 이를 보통 4 KiB 크기의 페이지 단위로 나누어 물리 메모리 프레임에 매핑합니다. CPU가 가상 주소에 접근할 때 하드웨어 MMU는 먼저 변환 색인 버퍼(TLB)에서 물리 주소를 찾습니다. TLB에 해당 항목이 없으면 페이지 테이블 워크가 발생하며, 4단계 페이지 테이블 구조에서는 최대 네 번의 추가 메모리 접근이 필요해 지연 시간이 크게 늘어납니다.

수십 기가바이트의 가중치나 버퍼 풀을 무작위로 탐색하는 데이터베이스와 대규모 모델 추론 워크로드는 4 KiB 페이지 기준으로 수백만 개의 매핑을 요구합니다. 일반 CPU의 L2 TLB는 수천 개 수준의 엔트리만 보관할 수 있으므로 TLB 스래싱이 빈번하게 일어납니다. 2 MiB 또는 1 GiB 크기의 대형 페이지(Huge Pages)를 활성화하면 동일한 TLB 엔트리 수로 512배에서 262,144배 넓은 메모리 영역을 커버할 수 있어 주소 변환 오버헤드와 메모리 버스 대역폭 낭비가 현저히 줄어듭니다.""",
        ),
        _chat(
            "Erkläre auf Deutsch die Funktionsweise von QUIC und HTTP/3 im Vergleich zu TCP und HTTP/2, insbesondere hinsichtlich Verbindungsaufbau, Head-of-Line-Blocking und Verbindungsmigration.",
            """QUIC ist ein modernes Transportprotokoll auf Basis von UDP, das ursprünglich entwickelt wurde, um strukturelle Engpässe von TCP zu beseitigen. Während TCP und TLS 1.3 getrennt ausgehandelt werden und zusammen typischerweise zwei bis drei Round-Trips bis zur ersten Nutzlast benötigen, integriert QUIC den kryptografischen Handshake direkt in den Transportaufbau. Dadurch lassen sich neue Verbindungen in einem einzigen Round-Trip (1-RTT) und bekannte Sitzungen sogar mit 0-RTT eröffnen.

Ein zentraler Vorteil für HTTP/3 ist die Vermeidung von Head-of-Line-Blocking auf Transportebene. Bei HTTP/2 über TCP blockiert ein einzelnes verlorenes IP-Paket sämtliche parallel gemultiplexten Streams, bis TCP die Lücke geschlossen hat. QUIC verwaltet hingegen unabhängige Streams mit eigener Flusskontrolle und Paketnummerierung, sodass ein Paketverlust nur den unmittelbar betroffenen Stream verzögert. Zudem identifiziert QUIC Verbindungen über eine kryptografisch geschützte Connection ID statt über das starre Vier-Tupel aus IP-Adressen und Ports, wodurch mobile Endgeräte nahtlos zwischen WLAN und Mobilfunk wechseln können.""",
        ),
        _chat(
            "Объясни на русском языке, как работают алгоритмы консенсуса BFT (например, PBFT и HotStuff), почему требуется не менее 3f + 1 узлов для устойчивости к f византийским отказам и как конвейеризация снижает сложность обмена сообщениями.",
            """Алгоритмы византийской отказоустойчивости (BFT) позволяют распределённой системе приходить к единому порядку операций даже тогда, когда до f узлов ведут себя произвольно: искажают сообщения, отправляют противоречивые голоса разным участникам или полностью прекращают работу. Минимальная граница n = 3f + 1 следует из принципа пересечения кворумов. Чтобы система сохраняла живость при отказе f узлов, размер кворума не может превышать n - f = 2f + 1. При этом любые два кворума должны пересекаться как минимум в f + 1 узлах, чтобы хотя бы один честный узел гарантированно видел оба решения и предотвратил раздвоение истории.

В классическом PBFT фазы подготовки и фиксации требуют обмена сообщениями каждый с каждым, что даёт квадратичную коммуникационную сложность O(n^2) в нормальном режиме и O(n^3) при смене лидера. Протокол HotStuff вводит звездообразную топологию с агрегацией пороговых подписей через лидера, снижая сложность до O(n), а также конвейеризирует фазы голосования так, что каждый новый блок одновременно служит подтверждением для предыдущих раундов.""",
        ),
        _chat(
            "اشرح باللغة العربية الفرق بين خوارزميات الضغط بدون فقدان (مثل LZ77 وترميز هوفمان وANS) وخوارزميات الضغط مع فقدان في الصور والصوت، مع ذكر دور تحويل جيب التمام المتقطع (DCT).",
            """يهدف الضغط بدون فقدان إلى تقليص حجم البيانات مع ضمان استعادة كل بت أصلي بدقة تامة عند فك الضغط. تعتمد خوارزميات القاموس مثل LZ77 وZstandard على استبدال السلاسل المتكررة بمؤشرات إلى موقعها السابق وطولها، بينما يستغل الترميز الإنتروبي مثل ترميز هوفمان والأنظمة العددية غير المتماثلة (ANS) التوزيع غير المتساوي لتكرار الرموز، فيمنح الرموز الشائعة شيفرات أقصر والرموز النادرة شيفرات أطول بما يقارب حد شانون النظري.

أما الضغط مع فقدان في الصور والفيديو والصوت فيعتمد على خصائص الإدراك البشري للتخلص من التفاصيل التي يصعب على العين أو الأذن تمييزها. في صيغ مثل JPEG، يُقسَّم المشهد إلى كتل ثمانية في ثمانية بكسل ويُطبَّق تحويل جيب التمام المتقطع (DCT) لنقل الطاقة البصرية إلى عدد قليل من معاملات التردد المنخفض، ثم تُكمَّم معاملات التردد العالي بدقة أقل أو تُصفَّر بالكامل قبل تمريرها إلى مرحلة الترميز الإنتروبي.""",
        ),
        _chat(
            "Explique em português como funciona o coletor de lixo geracional em máquinas virtuais modernas (como JVM G1/ZGC e V8), abordando a hipótese geracional, barreiras de escrita e pausas de baixa latência.",
            """Os coletores de lixo geracionais baseiam-se na hipótese geracional fraca: a vasta maioria dos objetos alocados por programas reais morre muito jovem. Por isso, o heap é dividido em uma geração jovem, onde novas alocações ocorrem de forma extremamente rápida via avanço de ponteiro, e uma geração antiga reservada aos objetos que sobrevivem a vários ciclos de coleta.

Ao coletar apenas a geração jovem, o coletor evita percorrer todo o grafo de memória, mas precisa rastrear referências que apontam de objetos antigos para objetos jovens. Para isso, o compilador JIT insere barreiras de escrita que marcam cartões em uma tabela de memória sempre que um campo de referência é atualizado. Coletores modernos de baixa latência, como ZGC e Shenandoah, vão além ao executar marcação e realocação concorrentes com barreiras de leitura e ponteiros coloridos, mantendo as pausas abaixo de um milissegundo mesmo em heaps de dezenas de gigabytes.""",
        ),
        _chat(
            "请用中文结合实例解释关系型数据库中的索引下推（ICP）、覆盖索引以及最左前缀原则如何共同影响复合 B+ 树索引的查询计划。",
            """在 InnoDB 等基于 B+ 树的存储引擎中，复合索引按照索引定义中列的先后顺序组织键值，因此查询条件必须遵循最左前缀原则才能高效定位叶子节点区间。例如在表上建立联合索引 (tenant_id, status, created_at) 后，过滤条件包含 tenant_id 与 status 的范围查询可以直接利用有序结构缩小扫描范围，而跳过 tenant_id 仅按 created_at 过滤则通常无法走索引范围扫描。

覆盖索引是指查询所需的所有列都已包含在二级索引键值及主键指针中，引擎无需根据主键回表读取聚簇索引的数据页，从而显著降低随机 I/O。当查询仍需回表且二级索引中存在无法用于边界定位的附加过滤条件时，索引条件下推（Index Condition Pushdown, ICP）允许存储引擎在遍历二级索引条目阶段就先评估该谓词，提前过滤掉不满足条件的记录，大幅减少无效的回表次数。""",
        ),
    ])

    # --- Additional Math & Reasoning (with <think> traces and direct proofs) ---
    domains["math"].extend([
        _chat(
            "Prove that the harmonic series diverges, and show that H_n - ln(n) converges to a finite constant gamma in (0, 1).",
            """For each integer $k \\ge 1$, the function $f(x) = 1/x$ is strictly decreasing on $[k, k+1]$, so:
$$\\frac{1}{k+1} < \\int_k^{k+1} \\frac{dx}{x} = \\ln(k+1) - \\ln(k) < \\frac{1}{k}.$$
Summing the right-hand inequality from $k = 1$ to $n - 1$ gives
$$H_{n-1} = \\sum_{k=1}^{n-1} \\frac{1}{k} > \\sum_{k=1}^{n-1} (\\ln(k+1) - \\ln(k)) = \\ln n.$$
Since $\\ln n \\to \\infty$ as $n \\to \\infty$, the harmonic series diverges.

Now define $a_n = H_n - \\ln n$. Observe that
$$a_n - a_{n+1} = \\ln(n+1) - \\ln(n) - \\frac{1}{n+1} = \\int_n^{n+1} \\left(\\frac{1}{x} - \\frac{1}{n+1}\\right) dx > 0,$$
so $(a_n)$ is strictly decreasing. Moreover, summing the left-hand inequality from $k = 1$ to $n - 1$ yields
$$H_n - 1 = \\sum_{k=1}^{n-1} \\frac{1}{k+1} < \\ln n \\implies a_n < 1,$$
while $H_n > \\ln(n+1) > \\ln n$ gives $a_n > 0$. By the monotone convergence theorem, $a_n$ converges to a finite limit $\\gamma \\in (0, 1)$. $\\blacksquare$""",
            think="Use the integral comparison 1/(k+1) < ln(k+1) - ln(k) < 1/k. That immediately gives divergence and proves a_n = H_n - ln(n) is strictly decreasing and bounded between 0 and 1.",
        ),
        _chat(
            "Find all positive integers n such that n^2 + 3n + 5 is divisible by 121.",
            """Suppose $121 \\mid (n^2 + 3n + 5)$. Since $121 = 11^2$, we first require $11 \\mid (n^2 + 3n + 5)$.
Complete the square modulo 11. Because $3 \\equiv 14 \\pmod{11}$, we write:
$$n^2 + 3n + 5 \\equiv n^2 + 14n + 49 - 44 \\equiv (n + 7)^2 \\pmod{11}.$$
Thus $11 \\mid (n + 7)^2$, which forces $11 \\mid (n + 7)$, so $n = 11k - 7$ for some integer $k \\ge 1$.
Substitute $n = 11k - 7$ back into $n^2 + 3n + 5$:
$$(11k - 7)^2 + 3(11k - 7) + 5 = 121k^2 - 154k + 49 + 33k - 21 + 5 = 121k^2 - 121k + 33 = 121(k^2 - k) + 33.$$
Since $33$ is not divisible by $121$, $n^2 + 3n + 5 \\equiv 33 \\not\\equiv 0 \\pmod{121}$ for every integer $k$. Therefore, **no positive integer $n$ exists**.""",
            think="Complete the square mod 11: n^2 + 3n + 5 = (n+7)^2 - 11n - 44. So n = 11k - 7. Plugging back in gives 121(k^2 - k) + 33, which is never divisible by 121.",
        ),
        _chat(
            "Derive the closed-form solution for ridge regression min_w ||Xw - y||_2^2 + lambda ||w||_2^2 and express the effective degrees of freedom in terms of the singular values of X.",
            """Let $J(w) = (Xw - y)^T(Xw - y) + \\lambda w^T w$ with $\\lambda > 0$. Taking the gradient with respect to $w$ and setting it to zero gives the normal equations:
$$\\nabla_w J(w) = 2(X^T X + \\lambda I)w - 2 X^T y = 0 \\implies \\hat{w}_{\\text{ridge}} = (X^T X + \\lambda I)^{-1} X^T y.$$
Because $X^T X$ is positive semidefinite and $\\lambda > 0$, the matrix $X^T X + \\lambda I$ is strictly positive definite and always invertible.

Let $X = U \\Sigma V^T$ be the thin SVD with singular values $\\sigma_1, \\dots, \\sigma_r > 0$. Then the fitted values are:
$$\\hat{y} = X \\hat{w}_{\\text{ridge}} = U \\Sigma (\\Sigma^2 + \\lambda I)^{-1} \\Sigma U^T y = H_\\lambda y,$$
where the smoother matrix $H_\\lambda = U \\operatorname{diag}\\!\\left(\\frac{\\sigma_i^2}{\\sigma_i^2 + \\lambda}\\right) U^T$. The effective degrees of freedom equal the trace of $H_\\lambda$:
$$\\operatorname{df}(\\lambda) = \\operatorname{tr}(H_\\lambda) = \\sum_{i=1}^r \\frac{\\sigma_i^2}{\\sigma_i^2 + \\lambda}.$$
As $\\lambda \\to 0^+$, $\\operatorname{df}(\\lambda) \\to r = \\operatorname{rank}(X)$; as $\\lambda \\to \\infty$, $\\operatorname{df}(\\lambda) \\to 0$.""",
        ),
    ])

    # --- Additional Structured JSON / YAML / SQL / Tool-Calling ---
    domains["tool_json"].extend([
        _chat(
            "Write a PostgreSQL query using CTEs and window functions to compute rolling 7-day active user retention and p95 API latency per tenant from `events` and `api_logs`, then return the expected JSON response schema.",
            """```sql
WITH daily_users AS (
    SELECT DISTINCT tenant_id, user_id, DATE(occurred_at) AS day
    FROM events
    WHERE occurred_at >= CURRENT_DATE - INTERVAL '30 days'
),
rolling_dau AS (
    SELECT
        d1.tenant_id,
        d1.day,
        COUNT(DISTINCT d2.user_id) AS wau_7d
    FROM daily_users d1
    JOIN daily_users d2
      ON d2.tenant_id = d1.tenant_id
     AND d2.day BETWEEN d1.day - INTERVAL '6 days' AND d1.day
    GROUP BY d1.tenant_id, d1.day
),
latency_stats AS (
    SELECT
        tenant_id,
        DATE(logged_at) AS day,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms,
        COUNT(*) FILTER (WHERE status_code >= 500) AS err_5xx
    FROM api_logs
    WHERE logged_at >= CURRENT_DATE - INTERVAL '30 days'
    GROUP BY tenant_id, DATE(logged_at)
)
SELECT
    r.tenant_id,
    r.day,
    r.wau_7d,
    COALESCE(l.p95_ms, 0.0) AS p95_ms,
    COALESCE(l.err_5xx, 0) AS err_5xx
FROM rolling_dau r
LEFT JOIN latency_stats l
  ON l.tenant_id = r.tenant_id AND l.day = r.day
ORDER BY r.tenant_id, r.day DESC;
```
Expected JSON payload:
```json
{
  "tenant_id": "org_88412",
  "window_days": 30,
  "series": [
    {"day": "2026-11-30", "wau_7d": 14820, "p95_ms": 42.6, "err_5xx": 3},
    {"day": "2026-11-29", "wau_7d": 14605, "p95_ms": 39.1, "err_5xx": 0}
  ]
}
```""",
        ),
        _chat(
            "Investigate why our Kubernetes deployment `payments-api` is crash-looping in staging using kubectl tools and propose the YAML fix.",
            """<tool_call>
{"name": "kubectl_get_pods", "arguments": {"namespace": "staging", "label_selector": "app=payments-api"}}
</tool_call>
<tool_response>
{"pods": [{"name": "payments-api-6d9f7b-x92lq", "ready": "0/1", "status": "CrashLoopBackOff", "restarts": 7, "last_termination": {"reason": "OOMKilled", "exit_code": 137}}]}
</tool_response>
<tool_call>
{"name": "kubectl_describe_deployment", "arguments": {"namespace": "staging", "name": "payments-api"}}
</tool_call>
<tool_response>
{"containers": [{"name": "api", "env": [{"name": "JAVA_TOOL_OPTIONS", "value": "-Xms1024m -Xmx1024m"}], "resources": {"requests": {"memory": "768Mi", "cpu": "500m"}, "limits": {"memory": "1024Mi", "cpu": "2000m"}}}]}
</tool_response>
The JVM heap maximum (`-Xmx1024m`) equals the entire container cgroup memory limit (`1024Mi`), leaving zero headroom for metaspace, thread stacks, JIT code cache, and off-heap Netty buffers, so the kernel OOM killer terminates the pod with exit code 137. Update the manifest to percentage-based heap sizing and raise the memory limit:
```yaml
env:
  - name: JAVA_TOOL_OPTIONS
    value: "-XX:MaxRAMPercentage=65.0 -XX:InitialRAMPercentage=50.0"
resources:
  requests:
    memory: "1280Mi"
    cpu: "500m"
  limits:
    memory: "1536Mi"
    cpu: "2000m"
```""",
            system="You are an SRE assistant with kubectl_get_pods and kubectl_describe_deployment tools.",
        ),
    ])

    # --- Additional Multi-Turn Dialogue ---
    domains["dialogue"].extend([
        (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nI am planning a five-day autumn rail trip through Switzerland starting in Zurich and ending in Geneva. I enjoy mountain hikes and historic towns more than busy cities. What route makes sense?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>A scenic west-bound loop works smoothly by train without backtracking:\n"
            "- **Day 1 (Zurich to Lucerne)**: Walk the Chapel Bridge, explore the old town walls, and take the lake steamer plus cogwheel railway up Mount Pilatus or Rigi.\n"
            "- **Day 2-3 (Lauterbrunnen or Murren)**: Base in the Bernese Oberland for ridge walks such as Mannlichen to Kleine Scheidegg or Schynige Platte.\n"
            "- **Day 4 (GoldenPass line to Montreux)**: Ride the panoramic rail corridor via Zweisimmen down into the Lavaux vineyards overlooking Lake Geneva.\n"
            "- **Day 5 (Chillon Castle and Geneva)**: Visit Chillon in the morning and walk the terraced vineyard paths between Chexbres and Rivaz before continuing to Geneva.<|im_end|>\n"
            "<|im_start|>user\nIf rain closes the higher trails in the Bernese Oberland on Day 3, what backup options stay within an hour of Lauterbrunnen?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Three reliable wet-weather backups stay close by:\n"
            "1. **Trummelbach Falls**: Glacial waterfalls carved entirely inside the mountain rock face, accessible via tunnels and lifts right in the Lauterbrunnen valley.\n"
            "2. **Thun and Spiez**: Forty minutes away by train; Thun has a preserved medieval hilltop castle and covered arcade streets along the Aare.\n"
            "3. **Ballenberg Open-Air Museum** near Brienz: Traditional Swiss farmhouses and craft workshops from every canton, where most exhibits are sheltered indoors.<|im_end|>\n"
        ),
        (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nOur team is migrating a monolithic Python Django service to asyncio workers, and our p99 latency got worse instead of better. Why would async be slower?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>When p99 worsens after moving to asyncio, the event loop is usually being blocked by synchronous code running on the main loop thread. Common culprits include synchronous ORM queries, blocking `requests` or `boto3` calls, heavy JSON/Pydantic serialization, password hashing, or DNS lookups. Because a single event loop multiplexes hundreds of in-flight coroutines cooperatively, one 80 ms blocking call stalls every other request queued on that worker.<|im_end|>\n"
            "<|im_start|>user\nHow can we measure event loop stalls directly in production without adding much overhead?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Run a lightweight watchdog coroutine that sleeps for 50 ms (`await asyncio.sleep(0.05)`) in a loop and records `max(0.0, perf_counter() - expected)` into a Prometheus histogram (`event_loop_lag_seconds`). If that lag histogram tracks your p99 spikes, attach `py-spy top --pid <worker>` or enable `loop.slow_callback_duration = 0.05` in staging to pinpoint the exact blocking call stack, then offload CPU work to a process pool or switch blocking I/O clients to native async drivers.<|im_end|>\n"
        ),
    ])

    # --- Additional Math & Reasoning (v3 expansion for 131K+ corpus diversity) ---
    domains["math"].extend([
        _chat(
            "Prove Jensen's inequality for a twice-differentiable convex function f: R -> R and use it to derive the AM-GM inequality for positive real numbers.",
            """Let $f: \\mathbb{R} \\to \\mathbb{R}$ be twice differentiable with $f''(x) \\ge 0$ everywhere. For any point $\\mu \\in \\mathbb{R}$, Taylor's theorem gives
$$f(x) = f(\\mu) + f'(\\mu)(x - \\mu) + \\frac{1}{2} f''(\\xi)(x - \\mu)^2 \\ge f(\\mu) + f'(\\mu)(x - \\mu)$$
for every $x \\in \\mathbb{R}$, since $f''(\\xi) \\ge 0$. Now let $X$ be a random variable with finite expectation $\\mu = \\mathbb{E}[X]$. Substituting $X$ for $x$ and taking expectations on both sides yields
$$\\mathbb{E}[f(X)] \\ge f(\\mu) + f'(\\mu)\\mathbb{E}[X - \\mu] = f(\\mathbb{E}[X]).$$
To obtain AM-GM for $a_1, \\dots, a_n > 0$ with weights $p_i > 0$, $\\sum_{i=1}^n p_i = 1$, apply Jensen's inequality to the strictly convex function $f(x) = -\\ln x$ on $(0, \\infty)$:
$$-\\sum_{i=1}^n p_i \\ln a_i \\ge -\\ln\\!\\left(\\sum_{i=1}^n p_i a_i\\right) \\implies \\prod_{i=1}^n a_i^{p_i} \\le \\sum_{i=1}^n p_i a_i,$$
with equality if and only if all $a_i$ are equal. $\\blacksquare$""",
            think="Use the supporting tangent line f(x) >= f(mu) + f'(mu)(x - mu) from convexity, take expectations, then apply to f(x) = -ln(x).",
        ),
        _chat(
            "Solve the second-order linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 4^n with initial conditions a_0 = 1, a_1 = 2.",
            """First solve the homogeneous recurrence $a_n^{(h)} - 5 a_{n-1}^{(h)} + 6 a_{n-2}^{(h)} = 0$. Its characteristic polynomial is
$$r^2 - 5r + 6 = (r - 2)(r - 3) = 0,$$
giving the homogeneous solution $a_n^{(h)} = A \\cdot 2^n + B \\cdot 3^n$.

For a particular solution matching the forcing term $4^n$ (which is not a root of the characteristic equation), try $a_n^{(p)} = C \\cdot 4^n$:
$$C \\cdot 4^n - 5 C \\cdot 4^{n-1} + 6 C \\cdot 4^{n-2} = 4^n \\implies C(16 - 20 + 6) = 16 \\implies 2C = 16 \\implies C = 8.$$
Thus the general solution is $a_n = A \\cdot 2^n + B \\cdot 3^n + 8 \\cdot 4^n$. Applying $a_0 = 1$ and $a_1 = 2$:
$$A + B + 8 = 1 \\implies A + B = -7,$$
$$2A + 3B + 32 = 2 \\implies 2A + 3B = -30.$$
Subtracting twice the first equation from the second gives $B = -16$, so $A = 9$. Checking $n = 2$: $9(4) - 16(9) + 8(16) = 36 - 144 + 128 = 20$, while $5(2) - 6(1) + 16 = 20$. Therefore
$$a_n = 9 \\cdot 2^n - 16 \\cdot 3^n + 8 \\cdot 4^n.$$""",
            think="Characteristic roots are 2 and 3. Particular solution C*4^n gives C(16-20+6)=16 so C=8. Solve A+B=-7 and 2A+3B=-30 to get B=-16, A=9.",
        ),
        _chat(
            "Compute the determinant and eigenvalues of an n x n matrix M = (a - b) I + b J where J is the all-ones matrix, and prove M is positive definite iff a > b and a + (n - 1)b > 0.",
            """Observe that $J = \\mathbf{1}\\mathbf{1}^T$ is a real symmetric rank-1 matrix. Its eigenvector $\\mathbf{1}$ has eigenvalue $n$ because $J \\mathbf{1} = n \\mathbf{1}$, and its orthogonal complement $\\mathbf{1}^\\perp$ has dimension $n - 1$ with eigenvalue $0$.

Since $M = (a - b) I + b J$ shares the exact same eigenvectors:
1. On $\\operatorname{span}(\\mathbf{1})$ (multiplicity $1$), the eigenvalue is $\\lambda_1 = (a - b) + n b = a + (n - 1)b$.
2. On $\\mathbf{1}^\\perp$ (multiplicity $n - 1$), every vector satisfies $J v = 0$, so the eigenvalue is $\\lambda_2 = a - b$.

Therefore the determinant is the product of all $n$ eigenvalues:
$$\\det(M) = \\bigl(a + (n - 1)b\\bigr)(a - b)^{n-1}.$$
Because $M$ is real symmetric, it is positive definite if and only if all of its eigenvalues are strictly positive, which holds if and only if $a - b > 0$ (i.e., $a > b$) and $a + (n - 1)b > 0$. $\\blacksquare$""",
        ),
    ])

    # --- Additional Structured JSON / YAML / SQL / Tool-Calling (v3 expansion) ---
    domains["tool_json"].extend([
        _chat(
            "Design a JSON Schema Draft 2020-12 specification for a financial ledger transfer event with idempotency, multi-currency minor units, and audit metadata, plus a sample valid payload.",
            """```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://schemas.example.net/ledger/transfer-event.v3.json",
  "title": "LedgerTransferEvent",
  "type": "object",
  "additionalProperties": false,
  "required": ["event_id", "idempotency_key", "posted_at", "currency", "entries"],
  "properties": {
    "event_id": {"type": "string", "format": "uuid"},
    "idempotency_key": {"type": "string", "minLength": 16, "maxLength": 128},
    "posted_at": {"type": "string", "format": "date-time"},
    "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
    "entries": {
      "type": "array",
      "minItems": 2,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["account_id", "direction", "amount_minor"],
        "properties": {
          "account_id": {"type": "string", "pattern": "^acct_[a-z0-9]{12}$"},
          "direction": {"type": "string", "enum": ["DEBIT", "CREDIT"]},
          "amount_minor": {"type": "integer", "minimum": 1}
        }
      }
    },
    "metadata": {"type": "object", "additionalProperties": {"type": "string"}}
  }
}
```
Sample payload:
```json
{
  "event_id": "9f21c8a0-41be-4c11-9b5a-3d218a9001fe",
  "idempotency_key": "payout-2026-11-30-batch-00491",
  "posted_at": "2026-11-30T18:42:11Z",
  "currency": "EUR",
  "entries": [
    {"account_id": "acct_0091ab34cd56", "direction": "DEBIT", "amount_minor": 125000},
    {"account_id": "acct_7782ef10ab34", "direction": "CREDIT", "amount_minor": 125000}
  ],
  "metadata": {"initiated_by": "settlement-worker-04", "region": "eu-central-1"}
}
```""",
        ),
        _chat(
            "Diagnose high disk write latency on a ClickHouse analytics cluster using metric query tools and propose a table MergeTree partitioning and TTL configuration.",
            """<tool_call>
{"name": "query_prometheus", "arguments": {"expr": "rate(clickhouse_profile_events_MergedRows[5m])", "window": "1h"}}
</tool_call>
<tool_response>
{"series": [{"host": "ch-node-01", "avg": 18420000, "p99": 44100000}, {"host": "ch-node-02", "avg": 17910000, "p99": 41800000}]}
</tool_response>
<tool_call>
{"name": "run_sql", "arguments": {"cluster": "analytics", "query": "SELECT table, count() AS parts, sum(bytes_on_disk) AS bytes FROM system.parts WHERE active GROUP BY table ORDER BY parts DESC LIMIT 5"}}
</tool_call>
<tool_response>
{"rows": [{"table": "telemetry_raw", "parts": 4812, "bytes": 1920411800210}, {"table": "session_spans", "parts": 214, "bytes": 412008441200}]}
</tool_response>
`telemetry_raw` has 4,812 active parts because inserts arrive per-event with hourly partitions rather than batched into monthly partitions. Batch client inserts to 50,000+ rows per block (or enable `async_insert=1`), switch partitioning to `toYYYYMM(ts)`, and attach cold-tier TTL movement:
```sql
ALTER TABLE telemetry_raw
  MODIFY TTL ts + INTERVAL 14 DAY TO VOLUME 'cold_s3',
             ts + INTERVAL 90 DAY DELETE;
```""",
            system="You are a database reliability agent with query_prometheus and run_sql tools.",
        ),
    ])

    # --- Additional Multi-Turn Dialogue (v3 expansion) ---
    domains["dialogue"].extend([
        (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nMy sourdough loaves have great flavor but spread flat during baking instead of springing upward in the oven. I ferment at 26 C for 5 hours with 78% hydration. What should I adjust?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>At 26 C, a five-hour bulk fermentation combined with 78% hydration usually over-proofs the dough and degrades the gluten network before it reaches the oven. Try three targeted changes:\n"
            "1. **Cut bulk time to 3 to 3.5 hours**: judge readiness by a 40% to 50% volume rise rather than doubling, since warm dough continues fermenting for another hour inside the fridge.\n"
            "2. **Lower hydration to 70% to 72%** until you dial in tension during shaping; lower-hydration dough holds a tight skin much more reliably.\n"
            "3. **Build strength early**: perform three coil folds spaced 30 minutes apart in the first two hours, then preshape tightly and cold-retard overnight at 4 C.<|im_end|>\n"
            "<|im_start|>user\nShould I preheat my Dutch oven at 250 C and drop the temperature when the lid comes off?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Yes. Preheat the cast-iron pot for 45 minutes at 250 C, score the cold dough straight from the refrigerator, and bake covered for 20 minutes to trap steam while the crust stays supple enough to expand. Once you remove the lid, drop the oven to 220 C for another 18 to 22 minutes so the crust caramelizes deeply without scorching the bottom.<|im_end|>\n"
        ),
        (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            "<|im_start|>user\nWe are choosing between gRPC over HTTP/2 and NATS JetStream for internal order-processing microservices. When does a message broker beat direct RPC?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Use direct gRPC when the caller needs an immediate synchronous answer, strict request-response latency budgets, or strong backpressure from downstream capacity. Switch to a durable broker like NATS JetStream when work must survive downstream outages, fan out to multiple independent consumers (billing, inventory, fraud scoring), or smooth bursty traffic spikes via work queues.\n"
            "Many production systems pair both: synchronous gRPC at the edge to validate and accept the order into an outbox table, followed by JetStream streams for asynchronous fulfillment.<|im_end|>\n"
            "<|im_start|>user\nHow do we prevent duplicate charges if a JetStream consumer crashes right after calling our payment gateway but before sending the ACK?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>JetStream guarantees at-least-once delivery, so redelivery after a crash is inevitable. Pass a deterministic idempotency key derived from the order ID (for example `charge_<order_id>_v1`) to the payment gateway and record a unique constraint on `(order_id, attempt_type)` in your local database. When the redelivered message arrives on another worker, the gateway returns the original charge receipt instead of billing twice.<|im_end|>\n"
        ),
    ])

    return domains


def collect_local_prose_chunks(rng: random.Random, max_chunks: int = 80) -> list[str]:
    """Sample clean, natural English documentation prose from /usr/share/doc (disjoint from bench/prompts.json)."""
    chunks: list[str] = []
    paths = sorted(glob.glob("/usr/share/doc/*/README*") + glob.glob("/usr/share/doc/*/NEWS*"))
    rng.shuffle(paths)
    prose_prompts = [
        "Summarize the architecture, design notes, and operational guidance in this technical document:\n\n{doc}",
        "Identify the key configuration details and caveats described in the following documentation excerpt:\n\n{doc}",
        "Rewrite the main ideas of this passage into a clear engineering summary:\n\n{doc}",
    ]
    for p in paths:
        if len(chunks) >= max_chunks:
            break
        try:
            raw = gzip.open(p, "rt", errors="ignore").read() if p.endswith(".gz") else Path(p).read_text(errors="ignore")
        except Exception:
            continue
        if len(raw) < 2000:
            continue
        # Filter out changelogs/hex tables: require genuine prose word density
        start = rng.randint(0, max(0, len(raw) - 2600))
        nl = raw.find("\n", start)
        if nl != -1 and nl < len(raw) - 600:
            start = nl + 1
        snippet = raw[start : start + 2400].strip()
        words = snippet.split()
        if len(words) < 180:
            continue
        alpha_ratio = sum(c.isalpha() or c.isspace() for c in snippet) / max(len(snippet), 1)
        if alpha_ratio < 0.78:
            continue
        low = snippet.lower()
        if "rmsnorm" in low or "hydrothermal" in low or "qwen4" in low:
            continue
        if len(chunks) % 2 == 0:
            chunks.append(snippet)
        else:
            tmpl = prose_prompts[len(chunks) % len(prose_prompts)]
            chunks.append(
                f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{tmpl.format(doc=snippet)}<|im_end|>\n"
                f"<|im_start|>assistant\n<think></think>The documentation outlines the component's operational assumptions, compatibility notes, and recommended configuration practices.<|im_end|>\n"
            )
    return chunks


def collect_local_code_and_doc_chunks(rng: random.Random, max_chunks: int = 120) -> list[str]:
    """Sample diverse, natural Python stdlib & CUDA/C++ system headers (100% disjoint from Sparkles & bench/prompts.json)."""
    chunks: list[str] = []

    py_files = sorted(glob.glob("/usr/lib/python3.12/*.py"))
    rng.shuffle(py_files)
    py_prompts = [
        "Explain the design and edge cases handled in the following Python standard library excerpt:\n```python\n{code}\n```",
        "Review this Python module snippet for performance, thread safety, and subtle bugs:\n```python\n{code}\n```",
        "Summarize the public API and internal data structures in this Python code:\n```python\n{code}\n```",
    ]
    for p in py_files:
        if len(chunks) >= max_chunks // 2:
            break
        try:
            txt = Path(p).read_text(errors="ignore")
        except Exception:
            continue
        if len(txt) < 1500:
            continue
        start = rng.randint(0, max(0, len(txt) - 2400))
        # Align to newline
        nl = txt.find("\n", start)
        if nl != -1 and nl < len(txt) - 500:
            start = nl + 1
        snippet = txt[start : start + 2200]
        if "rmsnorm" in snippet.lower() or "hydrothermal" in snippet.lower():
            continue
        # Mix raw code chunks and chat-wrapped code chunks
        if len(chunks) % 2 == 0:
            chunks.append(snippet)
        else:
            tmpl = py_prompts[len(chunks) % len(py_prompts)]
            chunks.append(
                f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{tmpl.format(code=snippet)}<|im_end|>\n"
                f"<|im_start|>assistant\n<think></think>The excerpt from `{Path(p).name}` defines helper routines and classes with standard error handling and invariant checks.<|im_end|>\n"
            )

    cuda_headers = sorted(glob.glob("/usr/local/cuda-13.5/include/*.h")) + sorted(glob.glob("/usr/include/*.h"))
    rng.shuffle(cuda_headers)
    for p in cuda_headers:
        if len(chunks) >= max_chunks:
            break
        try:
            txt = Path(p).read_text(errors="ignore")
        except Exception:
            continue
        if len(txt) < 1800:
            continue
        start = rng.randint(0, max(0, len(txt) - 2400))
        nl = txt.find("\n", start)
        if nl != -1 and nl < len(txt) - 500:
            start = nl + 1
        snippet = txt[start : start + 2200]
        if "rmsnorm" in snippet.lower() or "hydrothermal" in snippet.lower():
            continue
        if len(chunks) % 2 == 0:
            chunks.append(snippet)
        else:
            chunks.append(
                f"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\nInspect this C/CUDA header fragment from `{Path(p).name}` and explain its types and calling conventions:\n```cpp\n{snippet}\n```<|im_end|>\n"
                f"<|im_start|>assistant\n<think></think>This header declares C/C++ interface definitions, struct layouts, and inline helpers for `{Path(p).name}`.<|im_end|>\n"
            )

    return chunks


def build_calibration_sequences(
    tokenizer,
    num_seqs: int,
    seq_len: int,
    seed: int,
    prompts_guard_path: Path,
) -> list[list[int]]:
    """Build exact-length token sequences balanced across 6 domains with strict content anti-leakage guard."""
    rng = random.Random(seed)

    # Load forbidden content 8-grams from bench/prompts.json (strip generic chat wrapper tokens so
    # turn delimiters like `<|im_end|>\n<|im_start|>assistant\n<think></think>` never cause false rejects,
    # while enforcing 0% overlap with any evaluation prompt content).
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tok_str in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            special_ids.add(tid)

    forbidden_8grams: set[tuple[int, ...]] = set()
    if prompts_guard_path.is_file():
        doc = json.loads(prompts_guard_path.read_text())
        for grp in ("standard_prompts", "long_context_prompts"):
            for item in doc.get(grp, []):
                tids = item.get("token_ids", [])
                # Strip generic system header (~15 tokens) and trailing assistant/think turn delimiter (~10 tokens)
                body = tids[15:-10] if len(tids) > 35 else tids
                for i in range(max(0, len(body) - 7)):
                    gram = tuple(body[i : i + 8])
                    if not any(t in special_ids for t in gram):
                        forbidden_8grams.add(gram)

    dom_samples = build_balanced_domain_samples()
    prose_docs = collect_local_prose_chunks(rng, max_chunks=max(64, num_seqs))
    code_chunks = collect_local_code_and_doc_chunks(rng, max_chunks=max(96, num_seqs))

    # Build per-domain text pools with paired concatenations for natural packing
    def expand_pool(items: list[str], extra_items: list[str] | None = None) -> list[str]:
        pool: list[str] = list(items)
        n = len(items)
        if n >= 2:
            for i in range(n):
                pool.append(items[i] + "\n" + items[(i + 1) % n])
            for i in range(n):
                pool.append(items[i] + "\n" + items[(i + 2) % n] + "\n" + items[(i + 3) % n])
        if extra_items:
            pool.extend(extra_items)
        rng.shuffle(pool)
        return pool

    pools: dict[str, list[str]] = {
        "prose": expand_pool(dom_samples["prose"], prose_docs),
        "multilingual": expand_pool(dom_samples["multilingual"]),
        "math": expand_pool(dom_samples["math"]),
        "tool_json": expand_pool(dom_samples["tool_json"]),
        "dialogue": expand_pool(dom_samples["dialogue"]),
        "code": expand_pool(dom_samples["code"], code_chunks),
    }

    # Explicit balanced domain quotas summing to num_seqs:
    # prose 20%, multilingual 18%, math 14%, tool_json 12%, dialogue 12%, code 24%
    weights = [
        ("prose", 0.20),
        ("multilingual", 0.18),
        ("math", 0.14),
        ("tool_json", 0.12),
        ("dialogue", 0.12),
        ("code", 0.24),
    ]
    quotas: dict[str, int] = {}
    assigned = 0
    for name, w in weights[:-1]:
        q = max(1, int(round(num_seqs * w))) if num_seqs >= 6 else 0
        quotas[name] = q
        assigned += q
    quotas[weights[-1][0]] = max(0, num_seqs - assigned)

    sequences: list[list[int]] = []
    domain_counts: dict[str, int] = {k: 0 for k in pools}
    leak_hits = 0

    def has_leak(ids: list[int]) -> bool:
        if not forbidden_8grams or len(ids) < 8:
            return False
        for i in range(len(ids) - 7):
            if tuple(ids[i : i + 8]) in forbidden_8grams:
                return True
        return False

    for dom_name, target_q in quotas.items():
        if target_q <= 0:
            continue
        pool = pools[dom_name]
        tok_buf: list[int] = []
        # Cycle through pool with distinct offsets if needed for small synthetic domains
        pass_idx = 0
        while domain_counts[dom_name] < target_q and pass_idx < 6:
            for txt in pool:
                if domain_counts[dom_name] >= target_q:
                    break
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if not ids:
                    continue
                if has_leak(ids):
                    leak_hits += 1
                    continue
                # Rotate starting offset on repeat passes so each sequence is a distinct window
                if pass_idx > 0 and len(ids) > 64:
                    shift = (pass_idx * 97) % (len(ids) - 32)
                    ids = ids[shift:] + ids[:shift]
                if len(ids) >= seq_len:
                    sequences.append(ids[:seq_len])
                    domain_counts[dom_name] += 1
                else:
                    tok_buf.extend(ids)
                    while len(tok_buf) >= seq_len and domain_counts[dom_name] < target_q:
                        cand = tok_buf[:seq_len]
                        tok_buf = tok_buf[seq_len:]
                        if has_leak(cand):
                            leak_hits += 1
                            continue
                        sequences.append(cand)
                        domain_counts[dom_name] += 1
            pass_idx += 1

    # Shuffle sequences so batches mix all 6 domains
    rng.shuffle(sequences)

    if len(sequences) > num_seqs:
        sequences = sequences[:num_seqs]

    dom_str = ", ".join(f"{k}={v}" for k, v in domain_counts.items())
    log(f"Built {len(sequences)} calibration sequences x {seq_len} tokens = {len(sequences)*seq_len:,d} tokens "
        f"[{dom_str}] (anti-leakage guard: {len(forbidden_8grams):,d} eval 8-grams, rejected={leak_hits})")
    if len(sequences) == 0:
        raise RuntimeError("Failed to build calibration sequences")
    return sequences


# ============================================================================
# Activation Hessian Collector Hooks
# ============================================================================

def is_recipe_b_plus_nvfp4_dense(canon_name: str) -> bool:
    """True for dense 2D tensors quantized to NVFP4 in Recipe B+."""
    is_boundary = any(f".layers.{l}." in canon_name for l in (0, 1, 39))
    if is_boundary:
        return False
    if ".linear_attn." in canon_name and canon_name.endswith(("in_proj_z.weight", "out_proj.weight")):
        return True
    if ".self_attn." in canon_name and ".indexer." not in canon_name and canon_name.endswith(("q_proj.weight", "o_proj.weight")):
        return True
    return False


class HessianAccumulator:
    def __init__(self, model: Qwen4MoeForCausalLM, collect_full: bool = False, collect_down_full: bool = False):
        self.model = model
        self.collect_full = collect_full
        self.collect_down_full = collect_down_full
        self.num_layers = len(model.model.layers)
        self.num_experts = model.config.num_experts
        self.hidden_size = model.config.hidden_size
        self.inter_size = model.config.moe_intermediate_size

        # Dense linears: canon_name -> {"diag": fp64[K], "n": int, "full": fp32[K, K] on GPU or None}
        self.dense_stats: dict[str, dict] = {}
        # MoE experts (indexed by layer_idx 0..39)
        self.mlp_in_diag = [torch.zeros(self.hidden_size, dtype=torch.float64, device="cuda") for _ in range(self.num_layers)]
        self.mlp_in_mean = [torch.zeros(self.hidden_size, dtype=torch.float64, device="cuda") for _ in range(self.num_layers)]
        self.mlp_in_n = [0 for _ in range(self.num_layers)]
        self.mlp_in_full = (
            [torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float32, device="cuda") for _ in range(self.num_layers)]
            if collect_full else None
        )

        # Keep ALL compact per-expert diagonal/mean accumulators on GPU (~180 MB total -> ZERO per-expert syncs!)
        self.gu_diag = torch.zeros((self.num_layers, self.num_experts, self.hidden_size), dtype=torch.float32, device="cuda")
        self.gu_mean = torch.zeros((self.num_layers, self.num_experts, self.hidden_size), dtype=torch.float32, device="cuda")
        self.down_diag = torch.zeros((self.num_layers, self.num_experts, self.inter_size), dtype=torch.float32, device="cuda")
        self.expert_counts = torch.zeros((self.num_layers, self.num_experts), dtype=torch.int64, device="cuda")
        self.expert_sum_w2 = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64, device="cuda")
        self.expert_sum_w4 = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64, device="cuda")

        self.down_full = None
        if collect_down_full:
            # 40 * 256 * 512 * 512 * 4B = 10.0 GiB directly on GPU (GB10 unified memory: zero CPU copy/add overhead!)
            log("Allocating 10.0 GiB FP32 GPU buffer for exact per-expert down_proj full Hessians...")
            self.down_full = torch.zeros(
                (self.num_layers, self.num_experts, self.inter_size, self.inter_size),
                dtype=torch.float32,
                device="cuda",
            )

        self._handles: list = []
        self._orig_expert_forwards: list[tuple[Qwen4MoeTextExperts, object]] = []
        self._install_hooks()

    def _canonical_weight_name(self, mod_name: str) -> str:
        # Map Qwen4MoeForCausalLM module name ("model.layers.3.self_attn.q_proj") ->
        # Q4GB10 canonical name ("model.language_model.layers.3.self_attn.q_proj.weight")
        if mod_name == "lm_head":
            return "lm_head.weight"
        if mod_name.startswith("model."):
            return "model.language_model." + mod_name[len("model."):] + ".weight"
        return mod_name + ".weight"

    def _install_hooks(self) -> None:
        # 1. Hook all nn.Linear modules in trunk (100% GPU-resident accumulators, zero CPU syncs!)
        for mod_name, mod in self.model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            canon = self._canonical_weight_name(mod_name)
            K = mod.in_features
            want_full = self.collect_full and is_recipe_b_plus_nvfp4_dense(canon)
            self.dense_stats[canon] = {
                "diag": torch.zeros(K, dtype=torch.float64, device="cuda"),
                "n": 0,
                "full": torch.zeros((K, K), dtype=torch.float32, device="cuda") if want_full else None,
            }

            def make_pre_hook(key: str, do_full: bool):
                def _hook(_m, inputs):
                    x = inputs[0]
                    x2 = x.reshape(-1, x.shape[-1]) if x.ndim > 2 else x
                    xf = x2.float()
                    st = self.dense_stats[key]
                    st["diag"].add_((xf * xf).sum(dim=0, dtype=torch.float64))
                    st["n"] += int(xf.shape[0])
                    if do_full:
                        st["full"].addmm_(xf.T, xf)
                return _hook

            self._handles.append(mod.register_forward_pre_hook(make_pre_hook(canon, want_full)))

        # 2. Wrap Qwen4MoeTextExperts.forward using argsort + bincount (ZERO one_hot / torch.where / inner .cpu() syncs!)
        for layer_idx, layer in enumerate(self.model.model.layers):
            exp_mod: Qwen4MoeTextExperts = layer.mlp.experts
            orig_fwd = exp_mod.forward
            self._orig_expert_forwards.append((exp_mod, orig_fwd))

            def make_expert_fwd(l_idx: int, mod: Qwen4MoeTextExperts):
                def _wrapped_forward(
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    T = hidden_states.shape[0]
                    top_k = top_k_index.shape[1]
                    E = mod.num_experts
                    dev = hidden_states.device

                    # Layer-global MLP input stats (GPU-resident)
                    xf_all = hidden_states.float()
                    self.mlp_in_diag[l_idx].add_((xf_all * xf_all).sum(dim=0, dtype=torch.float64))
                    self.mlp_in_mean[l_idx].add_(xf_all.sum(dim=0, dtype=torch.float64))
                    self.mlp_in_n[l_idx] += int(T)
                    if self.mlp_in_full is not None:
                        self.mlp_in_full[l_idx].addmm_(xf_all.T, xf_all)

                    # Sort all (token, expert) assignments once -> contiguous slices per expert
                    flat_exp = top_k_index.reshape(-1)
                    flat_tok = torch.arange(T, device=dev, dtype=torch.long).repeat_interleave(top_k)
                    flat_rw = top_k_weights.reshape(-1).float()
                    order = torch.argsort(flat_exp, stable=True)
                    s_exp = flat_exp[order]
                    s_tok = flat_tok[order]
                    s_rw = flat_rw[order]
                    s_rw2 = s_rw * s_rw

                    # Vectorized per-expert counts, sum_w2, sum_w4, and gate_up_proj diag/mean in GPU ops!
                    counts = torch.bincount(s_exp, minlength=E)
                    self.expert_counts[l_idx].add_(counts)
                    s_rw2_d = s_rw2.double()
                    self.expert_sum_w2[l_idx].index_add_(0, s_exp, s_rw2_d)
                    self.expert_sum_w4[l_idx].index_add_(0, s_exp, s_rw2_d * s_rw2_d)
                    # Compute x^2 * rw^2 and x * rw^2 for all active assignments and scatter-add
                    x_gathered = xf_all[s_tok]
                    rw2_col = s_rw2.unsqueeze(-1)
                    self.gu_diag[l_idx].index_add_(0, s_exp, (x_gathered * x_gathered) * rw2_col)
                    self.gu_mean[l_idx].index_add_(0, s_exp, x_gathered * rw2_col)

                    # Single 256-int host transfer per layer to drive active expert GEMMs
                    counts_cpu = counts.tolist()

                    final_hidden_states = torch.zeros_like(hidden_states)
                    s_x = hidden_states[s_tok]  # gather once contiguously!
                    s_rw_bf16 = s_rw.to(hidden_states.dtype).unsqueeze(-1)
                    s_rw_f32 = s_rw.unsqueeze(-1)
                    s_out = torch.empty_like(s_x)

                    off = 0
                    for e_idx, cnt in enumerate(counts_cpu):
                        if cnt == 0:
                            continue
                        end = off + cnt
                        x_e = s_x[off:end]
                        gate, up = nn.functional.linear(x_e, mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                        mid = mod.act_fn(gate) * up

                        # Weighted intermediate activation for down_proj: r_{t,e} * a_{t,e}
                        a_w = mid.float() * s_rw_f32[off:end]
                        self.down_diag[l_idx, e_idx].add_((a_w * a_w).sum(dim=0))
                        if self.down_full is not None:
                            self.down_full[l_idx, e_idx].addmm_(a_w.T, a_w)

                        out_e = nn.functional.linear(mid, mod.down_proj[e_idx])
                        s_out[off:end] = out_e * s_rw_bf16[off:end]
                        off = end

                    final_hidden_states.index_add_(0, s_tok, s_out)
                    return final_hidden_states
                return _wrapped_forward

            exp_mod.forward = make_expert_fwd(layer_idx, exp_mod)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for mod, orig_fwd in self._orig_expert_forwards:
            mod.forward = orig_fwd
        self._orig_expert_forwards.clear()


# ============================================================================
# .h2bin Writer
# ============================================================================

def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def write_h2bin(path: Path, meta: dict, arrays: list[tuple[str, str, np.ndarray]]) -> None:
    """
    Write compact .h2bin file with 64-byte aligned contiguous float32 arrays.
    arrays: list of (canonical_name, kind ["diag"|"full"|"meta"], np.ndarray float32)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    # Two-pass layout: compute header size, then write payload at exact offsets
    tensor_index: dict[str, dict] = {}
    # Reserve placeholder offsets to measure header length cleanly
    for name, kind, arr in arrays:
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        tensor_index[name] = {
            "kind": kind,
            "shape": list(arr_f32.shape),
            "dtype": "f32",
            "offset": 0,
            "nbytes": int(arr_f32.nbytes),
        }

    # Estimate header with generous 20-digit offset placeholders then finalize exact offsets
    def build_header_bytes(idx: dict[str, dict]) -> bytes:
        hdr = {**meta, "version": 1, "tensors": idx}
        return json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")

    # Compute exact data start with padding to 64B
    dummy_idx = {k: {**v, "offset": 10**14} for k, v in tensor_index.items()}
    data_start = align_up(16 + len(build_header_bytes(dummy_idx)) + 256, H2BIN_ALIGN)

    cur = data_start
    for name, _kind, arr in arrays:
        cur = align_up(cur, H2BIN_ALIGN)
        tensor_index[name]["offset"] = cur
        cur += int(arr.size * 4)

    hdr_bytes = build_header_bytes(tensor_index)
    assert 16 + len(hdr_bytes) <= data_start, "Header overflow"

    with tmp_path.open("wb") as f:
        f.write(H2BIN_MAGIC)
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        pad = data_start - (16 + len(hdr_bytes))
        if pad > 0:
            f.write(b"\x00" * pad)
        for name, _kind, arr in arrays:
            off = tensor_index[name]["offset"]
            pos = f.tell()
            if off > pos:
                f.write(b"\x00" * (off - pos))
            np.ascontiguousarray(arr, dtype="<f4").tofile(f)
        f.flush()
        os.fsync(f.fileno())

    tmp_path.replace(path)
    size_mb = path.stat().st_size / (1024 * 1024)
    log(f"Wrote {path} ({len(arrays)} tensors, {size_mb:.2f} MiB)")


# ============================================================================
# Quick Per-Layer Quantization Sensitivity Diagnostic (on BF16 weights + H)
# ============================================================================

def _nvfp4_e2m1_sim_block16(w: torch.Tensor, h_diag: torch.Tensor | None, g: float) -> torch.Tensor:
    """Fast vectorized PyTorch simulation of NVFP4 block-16 quantization (unweighted vs H-diag)."""
    # w: [N, K] float32 on CUDA, h_diag: [K] float32 or None
    N, K = w.shape
    J = K // 16
    wb = w.view(N, J, 16)
    amax = wb.abs().amax(dim=-1, keepdim=True)  # [N, J, 1]

    # Exact E2M1 positive grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    # Quantize helper for a given block scale gs [N, J, 1]
    def quant_e2m1(vals: torch.Tensor) -> torch.Tensor:
        sgn = vals.sign()
        a = vals.abs().clamp(max=6.0)
        # Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} are {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
        q = torch.zeros_like(a)
        q = torch.where(a >= 0.25, torch.full_like(a, 0.5), q)
        q = torch.where(a >= 0.75, torch.full_like(a, 1.0), q)
        q = torch.where(a >= 1.25, torch.full_like(a, 1.5), q)
        q = torch.where(a >= 1.75, torch.full_like(a, 2.0), q)
        q = torch.where(a >= 2.50, torch.full_like(a, 3.0), q)
        q = torch.where(a >= 3.50, torch.full_like(a, 4.0), q)
        q = torch.where(a >= 5.00, torch.full_like(a, 6.0), q)
        return q * sgn

    # Test 15 candidate scale multipliers around amax/6 (matching UE4M3 sweep)
    mults = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.00, 1.08, 1.18, 1.30, 1.45, 1.65, 1.90, 2.25]
    hb = h_diag.view(1, J, 16) if h_diag is not None else None

    best_loss = torch.full((N, J), float("inf"), device=w.device)
    best_dq = torch.zeros_like(wb)

    for m in mults:
        s_raw = (m * amax / 6.0 / max(g, 1e-30)).clamp(min=1.0 / 512.0, max=448.0)
        # Snap to UE4M3 via FP8 E4M3 round-trip
        s_e4m3 = s_raw.to(torch.float8_e4m3fn).float()
        gs = (g * s_e4m3).clamp(min=1e-30)
        dq = quant_e2m1(wb / gs) * gs
        err2 = (wb - dq) ** 2
        if hb is not None:
            loss = (err2 * hb).sum(dim=-1)
        else:
            loss = err2.sum(dim=-1)
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_dq = torch.where(better.unsqueeze(-1), dq, best_dq)

    return best_dq.view(N, K)


@torch.no_grad()
def run_sensitivity_diagnostic(model: Qwen4MoeForCausalLM, acc: HessianAccumulator, damp: float) -> None:
    """Measure output-space relative error ||(W - W_hat) X|| / ||W X|| for every dense NVFP4 layer."""
    log("=== Per-Layer Dense NVFP4 Activation-Weighted Sensitivity Diagnostic ===")
    rows = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        canon = acc._canonical_weight_name(mod_name)
        if not is_recipe_b_plus_nvfp4_dense(canon):
            continue
        st = acc.dense_stats[canon]
        if st["n"] == 0:
            continue
        h_diag = (st["diag"] / float(st["n"])).float()
        h_damped = h_diag + damp * h_diag.mean()
        w = mod.weight.detach().float()
        g = max(float(w.abs().max().item()) / (6.0 * 448.0), 1e-30)

        w_unw = _nvfp4_e2m1_sim_block16(w, None, g)
        w_h = _nvfp4_e2m1_sim_block16(w, h_damped, g)

        # Evaluate output-space error using true diagonal H (and full H if collected)
        if st["full"] is not None:
            H = (st["full"] / float(st["n"])).cuda()
            dw_u = w - w_unw
            dw_h = w - w_h
            sig = float((w * (w @ H)).sum().item())
            err_u = float((dw_u * (dw_u @ H)).sum().item())
            err_h = float((dw_h * (dw_h @ H)).sum().item())
        else:
            sig = float(((w * w) * h_diag.unsqueeze(0)).sum().item())
            err_u = float((((w - w_unw) ** 2) * h_diag.unsqueeze(0)).sum().item())
            err_h = float((((w - w_h) ** 2) * h_diag.unsqueeze(0)).sum().item())

        rel_u = math.sqrt(max(err_u, 0.0) / max(sig, 1e-30))
        rel_h = math.sqrt(max(err_h, 0.0) / max(sig, 1e-30))
        snr_u = 10.0 * math.log10(max(sig, 1e-30) / max(err_u, 1e-30))
        snr_h = 10.0 * math.log10(max(sig, 1e-30) / max(err_h, 1e-30))
        h_ratio = float(h_diag.max().item() / max(h_diag.median().item(), 1e-30))
        rows.append((rel_u, rel_h, snr_u, snr_h, h_ratio, canon))

    rows.sort(reverse=True)
    log(f"Top 15 highest output-error dense NVFP4 tensors (out of {len(rows)}):")
    for rel_u, rel_h, snr_u, snr_h, h_ratio, canon in rows[:15]:
        short = canon.replace("model.language_model.", "")
        log(f"  {short:42s} rel_err: {rel_u:.4f} -> {rel_h:.4f} | H-SNR: {snr_u:5.2f} -> {snr_h:5.2f} dB (+{snr_h-snr_u:.2f}) | H_max/med={h_ratio:7.1f}x")
    mean_u = sum(r[2] for r in rows) / max(len(rows), 1)
    mean_h = sum(r[3] for r in rows) / max(len(rows), 1)
    log(f"Mean dense NVFP4 H-SNR across {len(rows)} tensors: {mean_u:.2f} dB -> {mean_h:.2f} dB (+{mean_h-mean_u:.2f} dB)")
    if _ACTIVE_BOARD is not None and rows:
        try:
            bar_items = [
                {
                    "key": canon,
                    "label": canon.replace("model.language_model.layers.", "L").replace(".weight", "")[:12],
                    "value": round(snr_h, 2),
                    "color": "green" if (snr_h - snr_u) >= 0.5 else "cyan",
                    "tag": f"+{snr_h - snr_u:.1f}",
                }
                for _ru, _rh, snr_u, snr_h, _hr, canon in rows[:20]
            ]
            _ACTIVE_BOARD.emit_bars(bar_items, unit=" dB", clear=True, subtitle=f"Dense NVFP4 H-SNR (mean {mean_h:.2f} dB)")
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect activation Hessians for Qwen4-35B-A3B NVFP4 quantization")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, required=True, help="Output compact diagonal Hessian .h2bin path")
    ap.add_argument("--full-out", type=Path, default=None, help="Optional output full Hessian .h2bin path (for GPTQ)")
    ap.add_argument("--collect-down-full", action="store_true", help="Also collect per-expert 512x512 full Hessians for down_proj (+10 GiB)")
    ap.add_argument("--num-seqs", type=int, default=96, help="Number of calibration sequences")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per calibration sequence")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for BF16 calibration forward passes")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--prior-tokens", type=float, default=16.0, help="Empirical-Bayes shrinkage prior strength (in equivalent tokens) for rare MoE experts")
    ap.add_argument("--damp", type=float, default=0.01, help="Diagnostic damping ratio")
    ap.add_argument("--diagnose", action="store_true", help="Run per-layer sensitivity diagnostic before exiting")
    ap.add_argument("--rex", action="store_true", help="Launch live native Rex calibration board")
    ap.add_argument("--rex-session", default="sparkles", help="Rex session name for --rex board (default: sparkles)")
    ap.add_argument(
        "--board-dir",
        type=Path,
        default=None,
        help="Optional directory for board.jsonl telemetry (defaults to <out_dir>/rex_board_hessian when --rex is set)",
    )
    args = ap.parse_args()

    global _ACTIVE_BOARD
    board_ctx = None
    if args.rex or args.board_dir is not None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from tools.rex_board import RexBoardContext

        bdir = args.board_dir if args.board_dir is not None else (args.out.parent / "rex_board_hessian")
        board_ctx = RexBoardContext(
            name="hessian-cal",
            preset="calibration",
            board_dir=bdir,
            enabled=bool(args.rex),
            session=args.rex_session,
            title="Hessian Calibration",
        )

    def _run_collection(board: Any | None) -> int:
        global _ACTIVE_BOARD
        _ACTIVE_BOARD = board
        try:
            t0 = time.monotonic()
            if board is not None:
                board.emit_header(
                    title="Hessian Calibration",
                    state="RUNNING",
                    done=0,
                    total=args.num_seqs,
                    subtitle="Building calibration corpus",
                )
            tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
            sequences = build_calibration_sequences(
                tokenizer, num_seqs=args.num_seqs, seq_len=args.seq_len, seed=args.seed, prompts_guard_path=DEFAULT_PROMPTS_GUARD
            )

            model = load_text_only_bf16_model(args.model_dir, device="cuda")
            collect_full = args.full_out is not None
            acc = HessianAccumulator(model, collect_full=collect_full, collect_down_full=bool(args.collect_down_full and collect_full))

            bs = max(1, int(args.batch_size))
            log(f"Running {len(sequences)} BF16 calibration sequences (batch={bs}, seq_len={args.seq_len}, "
                f"collect_full={collect_full}, down_full={args.collect_down_full})...")
            t_cal = time.monotonic()
            with torch.no_grad():
                done = 0
                for start in range(0, len(sequences), bs):
                    avail = get_mem_available_gib()
                    if avail < 10.0:
                        raise RuntimeError(f"Stopping before OOM: MemAvailable={avail:.2f} GiB at seq {start}")
                    batch_seqs = sequences[start : start + bs]
                    input_ids = torch.tensor(batch_seqs, dtype=torch.long, device="cuda")
                    _ = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
                    del input_ids
                    done += len(batch_seqs)
                    elapsed = max(1e-6, time.monotonic() - t_cal)
                    toks = done * args.seq_len
                    tok_s = toks / elapsed
                    log(f"  [{done:3d}/{len(sequences)}] {toks:,d} tokens processed in {elapsed:.1f}s ({tok_s:.1f} tok/s)")
                    if board is not None:
                        gpu_gib = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                        rss_gib = get_process_rss_gib()
                        rem_seqs = max(0, len(sequences) - done)
                        eta_s = (elapsed / max(1, done)) * rem_seqs
                        covered_per_layer = (acc.expert_counts > 0).sum(dim=1).tolist()
                        total_cov = sum(covered_per_layer)
                        total_exp = acc.num_layers * acc.num_experts
                        board.emit_header(
                            title="Hessian Calibration",
                            state="RUNNING",
                            done=done,
                            total=len(sequences),
                            elapsed_s=time.monotonic() - t0,
                            eta_s=eta_s,
                            spark=tok_s,
                            kpis=[
                                {"label": "tok/s", "value": f"{tok_s:.0f}", "color": "green"},
                                {"label": "gpu", "value": f"{gpu_gib:.1f}G", "color": "cyan"},
                                {"label": "avail", "value": f"{avail:.1f}G", "color": "gold"},
                                {"label": "exp", "value": f"{100.0 * total_cov / max(1, total_exp):.1f}%", "color": "purple"},
                            ],
                            subtitle=f"Batch {done}/{len(sequences)} ({toks:,d} tok, rss={rss_gib:.1f}G)",
                        )
                        bar_items = [
                            {
                                "key": f"L{l_i:02d}",
                                "label": f"L{l_i:02d}",
                                "value": float(cov),
                                "color": "green" if cov >= acc.num_experts else "cyan",
                                "tag": f"/{acc.num_experts}",
                            }
                            for l_i, cov in enumerate(covered_per_layer)
                        ]
                        board.emit_bars(
                            bar_items,
                            max_value=float(acc.num_experts),
                            unit="",
                            clear=True,
                            subtitle=f"Active MoE experts per layer ({total_cov}/{total_exp})",
                        )

            acc.remove_hooks()
            ple_emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
            if hasattr(ple_emb, "close"):
                ple_emb.close()

            if args.diagnose:
                run_sensitivity_diagnostic(model, acc, damp=args.damp)

            # Free 65 GiB BF16 model before copying full Hessians to CPU & writing .h2bin
            del model
            acc.model = None
            gc.collect()
            torch.cuda.empty_cache()

            # Copy GPU-resident compact MoE accumulators to CPU once
            counts_np = acc.expert_counts.cpu().numpy()
            sum_w2_np = acc.expert_sum_w2.cpu().numpy()
            sum_w4_np = acc.expert_sum_w4.cpu().numpy()
            # Kish effective sample size: N_eff = (sum w)^2 / sum(w^2) where w = r_{t,e}^2
            neff_np = np.where(sum_w4_np > 1e-30, (sum_w2_np * sum_w2_np) / np.maximum(sum_w4_np, 1e-30), 0.0)
            gu_diag_np = acc.gu_diag.cpu().numpy().astype(np.float64)
            gu_mean_np = acc.gu_mean.cpu().numpy().astype(np.float64)
            down_diag_np = acc.down_diag.cpu().numpy().astype(np.float64)

            zero_experts = int((counts_np == 0).sum())
            low_experts = int((counts_np < 16).sum())
            log(f"MoE expert coverage across {counts_np.size} experts: "
                f"min={counts_np.min()}, p5={int(np.percentile(counts_np, 5))}, "
                f"median={int(np.median(counts_np))}, mean={counts_np.mean():.1f}, max={counts_np.max()}, "
                f"zero={zero_experts}, <16={low_experts} | Kish N_eff p5={np.percentile(neff_np, 5):.1f}, med={np.median(neff_np):.1f}")

            # Finalize normalized diagonal Hessians (.h2bin)
            diag_arrays: list[tuple[str, str, np.ndarray]] = []
            for canon, st in sorted(acc.dense_stats.items()):
                if st["n"] > 0:
                    arr = (st["diag"] / float(st["n"])).cpu().numpy().astype(np.float32)
                    diag_arrays.append((canon, "diag", arr))

            for l in range(acc.num_layers):
                n_l = max(acc.mlp_in_n[l], 1)
                h_global = (acc.mlp_in_diag[l] / float(n_l)).cpu().numpy()  # [2048] fp64
                tot_cnt = float(counts_np[l].sum())
                tot_w2 = float(sum_w2_np[l].sum())
                mean_w2_per_tok = tot_w2 / max(tot_cnt, 1.0)
                prior_w2 = args.prior_tokens * mean_w2_per_tok

                gu_raw = gu_diag_np[l]  # [256, 2048] fp64
                w2_e = sum_w2_np[l][:, None]  # [256, 1]
                gu_shrunk = ((gu_raw + prior_w2 * h_global[None, :]) / np.maximum(w2_e + prior_w2, 1e-30)).astype(np.float32)

                base = f"model.language_model.layers.{l}.mlp.experts."
                diag_arrays.append((base + "gate_up_proj", "diag", gu_shrunk))
                diag_arrays.append((base + "mlp_in_global", "meta", h_global.astype(np.float32)))
                diag_arrays.append((base + "expert_counts", "meta", counts_np[l].astype(np.float32)))

                dn_raw = down_diag_np[l]  # [256, 512] fp64
                dn_norm = np.ones((acc.num_experts, acc.inter_size), dtype=np.float32)
                for e in range(acc.num_experts):
                    sw = float(sum_w2_np[l, e])
                    if sw > 1e-12:
                        v = dn_raw[e] / sw
                        cnt = float(counts_np[l, e])
                        if cnt < args.prior_tokens:
                            alpha = cnt / args.prior_tokens
                            v = alpha * v + (1.0 - alpha) * float(v.mean())
                        dn_norm[e] = v.astype(np.float32)
                diag_arrays.append((base + "down_proj", "diag", dn_norm))

            meta = {
                "model_dir": str(args.model_dir),
                "num_seqs": len(sequences),
                "seq_len": args.seq_len,
                "total_tokens": len(sequences) * args.seq_len,
                "seed": args.seed,
                "prior_tokens": args.prior_tokens,
            }
            write_h2bin(args.out, meta, diag_arrays)

            # Optionally write full Hessians (.h2bin) for GPTQ
            if args.full_out is not None:
                full_arrays: list[tuple[str, str, np.ndarray]] = []
                for canon, st in sorted(acc.dense_stats.items()):
                    if st["full"] is not None and st["n"] > 0:
                        H = (st["full"] / float(st["n"])).cpu().numpy().astype(np.float32)
                        full_arrays.append((canon, "full", H))
                if acc.mlp_in_full is not None:
                    for l in range(acc.num_layers):
                        n_l = max(acc.mlp_in_n[l], 1)
                        H = (acc.mlp_in_full[l] / float(n_l)).cpu().numpy().astype(np.float32)
                        mu_l = (acc.mlp_in_mean[l] / float(n_l)).cpu().numpy().astype(np.float32)
                        w2_e = sum_w2_np[l][:, None]
                        gu_d_raw = np.where(w2_e > 1e-12, gu_diag_np[l] / np.maximum(w2_e, 1e-12), 0.0).astype(np.float32)
                        gu_m_raw = np.where(w2_e > 1e-12, gu_mean_np[l] / np.maximum(w2_e, 1e-12), 0.0).astype(np.float32)
                        base = f"model.language_model.layers.{l}.mlp.experts."
                        full_arrays.append((base + "gate_up_proj", "full", H))
                        full_arrays.append((base + "mlp_in_mean", "meta", mu_l))
                        full_arrays.append((base + "gu_diag_raw", "meta", gu_d_raw))
                        full_arrays.append((base + "gu_mean_raw", "meta", gu_m_raw))
                        full_arrays.append((base + "expert_counts", "meta", counts_np[l].astype(np.float32)))
                        full_arrays.append((base + "expert_neff", "meta", neff_np[l].astype(np.float32)))
                if acc.down_full is not None:
                    for l in range(acc.num_layers):
                        H_e = acc.down_full[l].cpu().numpy()  # [256, 512, 512] float32
                        for e in range(acc.num_experts):
                            sw = float(sum_w2_np[l, e])
                            if sw > 1e-12:
                                H_e[e] /= sw
                            else:
                                H_e[e] = np.eye(acc.inter_size, dtype=np.float32)
                        base = f"model.language_model.layers.{l}.mlp.experts."
                        full_arrays.append((base + "down_proj", "full", H_e))
                    acc.down_full = None
                    torch.cuda.empty_cache()
                write_h2bin(args.full_out, meta, full_arrays)

            total_elapsed = time.monotonic() - t0
            log(f"All Hessian collection complete in {total_elapsed:.1f}s.")
            if board is not None:
                board.finish(
                    ok=True,
                    summary=f"Collected {len(sequences) * args.seq_len:,d} tok in {total_elapsed:.1f}s (zero_exp={zero_experts})",
                )
            return 0
        finally:
            _ACTIVE_BOARD = None

    if board_ctx is not None:
        with board_ctx as board:
            return _run_collection(board)
    return _run_collection(None)


if __name__ == "__main__":
    sys.exit(main())
