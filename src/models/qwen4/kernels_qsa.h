#pragma once
/*
 * Host-side CUDA kernel launcher declarations for Stage 3C QSA extensions
 * (Tiny-Ring d_ik_cache Staging Helpers) in Qwen4-35B-A3B on GB10 (sm_121a).
 *
 * Pure host header (ZERO __device__ / __global__ code). Includes qwen4_kernels.h
 * for DecodeControl and existing launch_qsa_* declarations.
 *
 * Tiny-Ring d_ik_cache Staging Protocol (saves -2.74 GiB across 32 slots x 11 layers):
 *   - Persistent per-session ring: ring = 64 (ik_ring_mask = 63u) -> 11 MiB total.
 *   - Single shared prefill scratch: ring = 16384 (scratch_ring_mask = 16383u) -> 8 MiB.
 *   - Before chunked prefill [pos0, pos0 + T) using d_ik_prefill_scratch:
 *       launch_qsa_ik_copy_tail_to_scratch(
 *           d_ik_scratch, scratch_ring_mask, d_ik_ring, ring_mask, pos0, ratio, Di, stream);
 *     Copies uncommitted tail vectors p in [pos0 - (pos0 % ratio), pos0 - 1]
 *     from d_ik_ring[p & ring_mask] -> d_ik_scratch[p & scratch_ring_mask].
 *   - Run launch_qsa_attn_prep* + launch_qsa_block_key against (d_ik_scratch, scratch_ring_mask).
 *   - After chunked prefill [pos0, pos0 + T):
 *       launch_qsa_ik_copy_tail_from_scratch(
 *           d_ik_ring, ring_mask, d_ik_scratch, scratch_ring_mask, pos0 + T, ratio, Di, stream);
 *     Copies uncommitted tail vectors p in [(pos0+T) - ((pos0+T) % ratio), pos0 + T - 1]
 *     from d_ik_scratch[p & scratch_ring_mask] -> d_ik_ring[p & ring_mask].
 *   - Guaranteed 100% bit-exact block_key & block_key_scale parity across arbitrary
 *     unaligned chunked prefill + decode + verify sequences!
 */

#include "qwen4_kernels.h"

namespace qwen4 {

/* Copy uncommitted pre-chunk tail [pos0 - (pos0 % ratio) .. pos0 - 1] from tiny ring -> prefill scratch.
 * Zero-launch no-op on host when (pos0 % ratio) == 0. */
void launch_qsa_ik_copy_tail_to_scratch(
    float* d_ik_scratch,
    uint32_t scratch_ring_mask,
    const float* d_ik_ring,
    uint32_t ring_mask,
    uint32_t pos0,
    uint32_t ratio,
    uint32_t Di,
    cudaStream_t stream);

/* Copy uncommitted post-chunk tail [pos_end - (pos_end % ratio) .. pos_end - 1] from prefill scratch -> tiny ring.
 * Zero-launch no-op on host when (pos_end % ratio) == 0. */
void launch_qsa_ik_copy_tail_from_scratch(
    float* d_ik_ring,
    uint32_t ring_mask,
    const float* d_ik_scratch,
    uint32_t scratch_ring_mask,
    uint32_t pos_end,
    uint32_t ratio,
    uint32_t Di,
    cudaStream_t stream);

/* CUDA-Graph-safe device-control variant: reads pos0 = ctrl->pos on device. */
void launch_qsa_ik_copy_tail_to_scratch_ctrl(
    float* d_ik_scratch,
    uint32_t scratch_ring_mask,
    const float* d_ik_ring,
    uint32_t ring_mask,
    const DecodeControl* ctrl,
    uint32_t ratio,
    uint32_t Di,
    cudaStream_t stream);

/* CUDA-Graph-safe device-control variant: reads pos_end = ctrl->pos + (d_valid_T ? d_valid_T[0] : T) on device. */
void launch_qsa_ik_copy_tail_from_scratch_ctrl(
    float* d_ik_ring,
    uint32_t ring_mask,
    const float* d_ik_scratch,
    uint32_t scratch_ring_mask,
    const DecodeControl* ctrl,
    uint32_t T,
    const uint32_t* d_valid_T,
    uint32_t ratio,
    uint32_t Di,
    cudaStream_t stream);

} /* namespace qwen4 */
