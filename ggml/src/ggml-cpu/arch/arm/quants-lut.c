// ggml-cpu/arch/arm/quants-lut.c
//
// Matmul-level LUT kernel for Q1_0 x Q8_0 (1-bit Bonsai experiment).
//
// Hook fires in `ggml_compute_forward_mul_mat` after activations have been
// quantized to Q8_0 and before the per-row vec_dot loop. Activation-derived
// lookup tables are built once per matmul and reused across all M output
// rows. Weight tensors are repacked into a 16-row-interleaved layout once
// per unique tensor (cached across calls) so the NEON query can load
// 16 rows' nibbles per instruction.
//
// -------------------------------------------------------------------------
// Two paths
// -------------------------------------------------------------------------
//
//   NEON path (M %% 16 == 0, M <= GGML_Q1_0_LUT_MAX_M):
//     - Weight repack: scans the source Q1_0 tensor once and produces a
//       16-row-interleaved bit/scale buffer cached on first sight by data
//       pointer. Every subsequent call with the same pointer is a free
//       cache hit.
//     - Query loop: vqtbl1q_s8 on split int8 lo/hi byte tables gives
//       16 parallel int16 lookups per chunk, across 16 output rows.
//
//   Scalar path (fallback):
//     - No repack. Reads Q1_0 directly in row-major order.
//     - Same split-byte table layout; int16 entries reconstituted scalar.
//
// Both paths share Phase B (LUT build).
//
// -------------------------------------------------------------------------
// NEON query math (hot loop)
// -------------------------------------------------------------------------
//
// For one Q1_0 block (128 K-positions) x 16 output rows:
//
//   4 Q8_0 blocks, each with 4 chunk-pairs. Each chunk-pair = 2 chunks of
//   4 K-positions. One pair comes from one byte of each row's qs[] (the
//   low nibble is chunk 2p, the high nibble is chunk 2p+1).
//
//   One vld1q_u8 loads 16 rows' pair-bytes -> 16 rows x 2 chunks = 32
//   chunk queries per load. Each chunk uses 2 vqtbl1q_s8 (low byte + high
//   byte table), then vzipq_s8 reconstitutes 16 int16 values which are
//   added into two int16x8 accumulators (rows 0..7, rows 8..15).
//
//   After each Q8_0 block we apply the fp16 per-row weight scale and
//   fp16 per-Q8_0-block activation scale to fold int16 -> fp32 row sums.

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "../../quants.h"
#include "../../ggml-cpu-impl.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <stdatomic.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define GGML_Q1_0_LUT_MAX_K 16384
#define GGML_Q1_0_LUT_MAX_M 16384

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// =========================================================================
// Shared LUT scratch (rebuilt every matmul)
// =========================================================================
// Tables are split into low/high bytes so NEON vqtbl1q_s8 can do 16-lane
// int16 lookups via two queries + vzipq.
static int8_t g_lut_lo    [GGML_Q1_0_LUT_MAX_K / 4 * 16];  // 64 KiB max
static int8_t g_lut_hi    [GGML_Q1_0_LUT_MAX_K / 4 * 16];  // 64 KiB max
static float  g_act_scales[GGML_Q1_0_LUT_MAX_K / 32];       // 2 KiB max

// =========================================================================
// Per-tensor repack cache (malloc'd once on first sight of a tensor)
// =========================================================================
// Keyed by (src_ptr, M, K). Entries are never evicted; aggregate memory
// grows to ~230 MiB for Bonsai 1.7B, which is acceptable on-device.
#define REPACK_CACHE_MAX 512
struct repack_entry {
    const void * src_ptr;
    int64_t      M;
    int64_t      K;
    uint8_t    * bits;
    ggml_half  * scales;
};
static struct repack_entry g_cache[REPACK_CACHE_MAX];
static int g_cache_count = 0;
static atomic_flag g_cache_lock = ATOMIC_FLAG_INIT;

// Slot selected for the current matmul. Written by thread 0 before the
// phase-A barrier; read by all threads after.
static int g_current_slot = -1;

static inline void cache_lock  (void) { while (atomic_flag_test_and_set_explicit(&g_cache_lock, memory_order_acquire)) {} }
static inline void cache_unlock(void) { atomic_flag_clear_explicit(&g_cache_lock, memory_order_release); }

// Returns slot index >= 0, or -1 if cache full. Sets *did_insert iff we
// allocated a new entry (caller must populate it).
static int cache_find_or_insert(const void * src_ptr, int64_t M, int64_t K, bool * did_insert) {
    *did_insert = false;
    cache_lock();
    for (int i = 0; i < g_cache_count; i++) {
        if (g_cache[i].src_ptr == src_ptr && g_cache[i].M == M && g_cache[i].K == K) {
            cache_unlock();
            return i;
        }
    }
    if (g_cache_count >= REPACK_CACHE_MAX) {
        cache_unlock();
        return -1;
    }
    const int i = g_cache_count;
    const size_t bits_bytes   = (size_t)M * (size_t)K / 8;
    const size_t scales_bytes = (size_t)M * (size_t)(K / 128) * sizeof(ggml_half);
    // 64-byte alignment for NEON loads and cache-line friendliness.
    uint8_t   * bits   = NULL;
    ggml_half * scales = NULL;
    if (posix_memalign((void **)&bits,   64, bits_bytes)   != 0) { cache_unlock(); return -1; }
    if (posix_memalign((void **)&scales, 64, scales_bytes) != 0) { free(bits); cache_unlock(); return -1; }
    g_cache[i].src_ptr = src_ptr;
    g_cache[i].M       = M;
    g_cache[i].K       = K;
    g_cache[i].bits    = bits;
    g_cache[i].scales  = scales;
    g_cache_count = i + 1;
    *did_insert = true;
    cache_unlock();
    return i;
}

// =========================================================================
// Phase A: repack Q1_0 weights into 16-row-interleaved layout.
//
// Layout per 16-row group g:
//   bits   [g * (K/128) * 256 + b * 256 + p * 16 + r]
//          = source row (g*16 + r) block b qs[p]    (p in 0..15)
//   scales [g * (K/128) * 16  + b * 16  + r]
//          = source row (g*16 + r) block b d        (fp16)
//
// Single-threaded inside the kernel; cheap relative to matmul throughput
// once amortized across tokens. Called only when cache misses.
// =========================================================================
static void repack_tensor(
    const block_q1_0 * weights,
    int64_t M, int64_t K,
    uint8_t * out_bits,
    ggml_half * out_scales
) {
    const int64_t blocks_per_row = K / 128;
    const int64_t num_groups     = M / 16;

    for (int64_t g = 0; g < num_groups; g++) {
        const int64_t base_bits   = g * blocks_per_row * 256;
        const int64_t base_scales = g * blocks_per_row * 16;

        for (int64_t b = 0; b < blocks_per_row; b++) {
            const int64_t pair_off  = base_bits   + b * 256;
            const int64_t scale_off = base_scales + b * 16;

            // Gather from 16 source rows. Loop order: per pair p write 16
            // contiguous output bytes. Reads are strided across rows but
            // sequential within each row's qs[].
            for (int p = 0; p < 16; p++) {
                uint8_t * dst = &out_bits[pair_off + p * 16];
                for (int r = 0; r < 16; r++) {
                    const block_q1_0 * w = &weights[(g * 16 + r) * blocks_per_row + b];
                    dst[r] = w->qs[p];
                }
            }
            for (int r = 0; r < 16; r++) {
                const block_q1_0 * w = &weights[(g * 16 + r) * blocks_per_row + b];
                out_scales[scale_off + r] = w->d;
            }
        }
    }
}

// =========================================================================
// Phase B: build split-byte LUTs from Q8_0 activations.
// =========================================================================
static void build_luts(
    const block_q8_0 * activations,
    int block_start,
    int block_end
) {
    for (int b = block_start; b < block_end; b++) {
        const block_q8_0 * q8 = &activations[b];
        g_act_scales[b] = GGML_CPU_FP16_TO_FP32(q8->d);
        const int8_t * qs = q8->qs;

        for (int c = 0; c < 8; c++) {
            const int chunk_global = b * 8 + c;
            int8_t * lo = &g_lut_lo[chunk_global * 16];
            int8_t * hi = &g_lut_hi[chunk_global * 16];

            const int8_t a0 = qs[c * 4 + 0];
            const int8_t a1 = qs[c * 4 + 1];
            const int8_t a2 = qs[c * 4 + 2];
            const int8_t a3 = qs[c * 4 + 3];

            for (int p = 0; p < 16; p++) {
                int16_t sum = 0;
                sum += (p & 0x1) ? a0 : (int16_t)-a0;
                sum += (p & 0x2) ? a1 : (int16_t)-a1;
                sum += (p & 0x4) ? a2 : (int16_t)-a2;
                sum += (p & 0x8) ? a3 : (int16_t)-a3;
                lo[p] = (int8_t)(sum & 0xFF);
                hi[p] = (int8_t)(sum >> 8);
            }
        }
    }
}

// =========================================================================
// Phase C (NEON): compute 16-row groups in [group_start, group_end).
// =========================================================================
#if defined(__ARM_NEON)
static void compute_groups_neon(
    int K,
    const uint8_t   * rep_bits,
    const ggml_half * rep_scales,
    float           * output,
    int group_start, int group_end
) {
    const int64_t blocks_per_row = K / 128;
    const int64_t bits_per_group = blocks_per_row * 256;

    const uint8x16_t nibble_mask = vdupq_n_u8(0x0F);

    for (int g = group_start; g < group_end; g++) {
        const int row_base = g * 16;
        const int64_t group_bit_base   = (int64_t)g * bits_per_group;
        const int64_t group_scale_base = (int64_t)g * blocks_per_row * 16;

        float32x4_t row_sum_0 = vdupq_n_f32(0.0f);
        float32x4_t row_sum_1 = vdupq_n_f32(0.0f);
        float32x4_t row_sum_2 = vdupq_n_f32(0.0f);
        float32x4_t row_sum_3 = vdupq_n_f32(0.0f);

        for (int64_t B = 0; B < blocks_per_row; B++) {
            // 16 fp16 per-row weight scales at this block, contiguous.
            const __fp16 * sp = (const __fp16 *)&rep_scales[group_scale_base + B * 16];
            const float16x8_t s01 = vld1q_f16(sp);
            const float16x8_t s23 = vld1q_f16(sp + 8);
            const float32x4_t d0_0 = vcvt_f32_f16(vget_low_f16 (s01));
            const float32x4_t d0_1 = vcvt_f32_f16(vget_high_f16(s01));
            const float32x4_t d0_2 = vcvt_f32_f16(vget_low_f16 (s23));
            const float32x4_t d0_3 = vcvt_f32_f16(vget_high_f16(s23));

            const uint8_t * pair_base = &rep_bits[group_bit_base + B * 256];

            #pragma GCC unroll 4
            for (int k = 0; k < 4; k++) {
                const int   abs_block = (int)B * 4 + k;
                const float d1        = g_act_scales[abs_block];

                int16x8_t acc_lo8 = vdupq_n_s16(0);
                int16x8_t acc_hi8 = vdupq_n_s16(0);

                #pragma GCC unroll 4
                for (int pp = 0; pp < 4; pp++) {
                    const int pair_index     = k * 4 + pp;
                    const int chunk_even_loc = (pair_index * 2) & 7;
                    const int chunk_odd_loc  = chunk_even_loc + 1;
                    const int abs_ce = abs_block * 8 + chunk_even_loc;
                    const int abs_co = abs_block * 8 + chunk_odd_loc;

                    const uint8x16_t packed    = vld1q_u8(pair_base + pair_index * 16);
                    const uint8x16_t nibs_even = vandq_u8 (packed, nibble_mask);
                    const uint8x16_t nibs_odd  = vshrq_n_u8(packed, 4);

                    const int8x16_t tab_e_lo = vld1q_s8(&g_lut_lo[abs_ce * 16]);
                    const int8x16_t tab_e_hi = vld1q_s8(&g_lut_hi[abs_ce * 16]);
                    const int8x16_t val_e_lo = vqtbl1q_s8(tab_e_lo, vreinterpretq_s8_u8(nibs_even));
                    const int8x16_t val_e_hi = vqtbl1q_s8(tab_e_hi, vreinterpretq_s8_u8(nibs_even));
                    const int8x16x2_t ze     = vzipq_s8(val_e_lo, val_e_hi);
                    acc_lo8 = vaddq_s16(acc_lo8, vreinterpretq_s16_s8(ze.val[0]));
                    acc_hi8 = vaddq_s16(acc_hi8, vreinterpretq_s16_s8(ze.val[1]));

                    const int8x16_t tab_o_lo = vld1q_s8(&g_lut_lo[abs_co * 16]);
                    const int8x16_t tab_o_hi = vld1q_s8(&g_lut_hi[abs_co * 16]);
                    const int8x16_t val_o_lo = vqtbl1q_s8(tab_o_lo, vreinterpretq_s8_u8(nibs_odd));
                    const int8x16_t val_o_hi = vqtbl1q_s8(tab_o_hi, vreinterpretq_s8_u8(nibs_odd));
                    const int8x16x2_t zo     = vzipq_s8(val_o_lo, val_o_hi);
                    acc_lo8 = vaddq_s16(acc_lo8, vreinterpretq_s16_s8(zo.val[0]));
                    acc_hi8 = vaddq_s16(acc_hi8, vreinterpretq_s16_s8(zo.val[1]));
                }

                const int32x4_t acc32_0 = vmovl_s16(vget_low_s16 (acc_lo8));
                const int32x4_t acc32_1 = vmovl_s16(vget_high_s16(acc_lo8));
                const int32x4_t acc32_2 = vmovl_s16(vget_low_s16 (acc_hi8));
                const int32x4_t acc32_3 = vmovl_s16(vget_high_s16(acc_hi8));

                const float32x4_t accf_0 = vcvtq_f32_s32(acc32_0);
                const float32x4_t accf_1 = vcvtq_f32_s32(acc32_1);
                const float32x4_t accf_2 = vcvtq_f32_s32(acc32_2);
                const float32x4_t accf_3 = vcvtq_f32_s32(acc32_3);

                row_sum_0 = vfmaq_f32(row_sum_0, accf_0, vmulq_n_f32(d0_0, d1));
                row_sum_1 = vfmaq_f32(row_sum_1, accf_1, vmulq_n_f32(d0_1, d1));
                row_sum_2 = vfmaq_f32(row_sum_2, accf_2, vmulq_n_f32(d0_2, d1));
                row_sum_3 = vfmaq_f32(row_sum_3, accf_3, vmulq_n_f32(d0_3, d1));
            }
        }

        vst1q_f32(&output[row_base +  0], row_sum_0);
        vst1q_f32(&output[row_base +  4], row_sum_1);
        vst1q_f32(&output[row_base +  8], row_sum_2);
        vst1q_f32(&output[row_base + 12], row_sum_3);
    }
}
#endif  // __ARM_NEON

// =========================================================================
// Scalar fallback path (reads Q1_0 directly).
// =========================================================================
static void compute_rows_scalar(
    const block_q1_0 * weights,
    int64_t row_stride_blocks,
    float * output,
    int row_start,
    int row_end
) {
    for (int r = row_start; r < row_end; r++) {
        const block_q1_0 * w_row = &weights[(size_t)r * (size_t)row_stride_blocks];
        float row_sum = 0.0f;

        for (int i = 0; i < (int)row_stride_blocks; i++) {
            const float d0 = GGML_CPU_FP16_TO_FP32(w_row[i].d);
            const uint8_t * bits = w_row[i].qs;

            for (int k = 0; k < 4; k++) {
                const int abs_block   = i * 4 + k;
                const float d1        = g_act_scales[abs_block];
                const uint8_t * bytes = &bits[k * 4];

                int32_t block_sum = 0;

                for (int c = 0; c < 8; c++) {
                    const uint8_t byte    = bytes[c >> 1];
                    const uint8_t nibble  = (c & 1) ? (byte >> 4) : (byte & 0x0F);
                    const int idx         = (abs_block * 8 + c) * 16 + nibble;
                    const int16_t entry   = (int16_t)(((uint16_t)(uint8_t)g_lut_hi[idx] << 8)
                                                      | (uint8_t)g_lut_lo[idx]);
                    block_sum += (int32_t)entry;
                }

                row_sum += d0 * d1 * (float)block_sum;
            }
        }

        output[r] = row_sum;
    }
}

// =========================================================================
// Raw entry point for unit testing. Single-threaded, no cache.
// =========================================================================
void ggml_q1_0_lut_mul_mat_raw(
    int M,
    int K,
    const void * weights,
    const void * q8_activations,
    float * output
) {
    assert(K % 128 == 0);
    assert(K <= GGML_Q1_0_LUT_MAX_K);

    const int num_q8_blocks = K / 32;
    build_luts((const block_q8_0 *)q8_activations, 0, num_q8_blocks);

#if defined(__ARM_NEON)
    if (M % 16 == 0 && M <= GGML_Q1_0_LUT_MAX_M) {
        const size_t bits_bytes   = (size_t)M * (size_t)K / 8;
        const size_t scales_bytes = (size_t)M * (size_t)(K / 128) * sizeof(ggml_half);
        uint8_t   * bits   = (uint8_t   *)malloc(bits_bytes);
        ggml_half * scales = (ggml_half *)malloc(scales_bytes);
        repack_tensor((const block_q1_0 *)weights, M, K, bits, scales);
        compute_groups_neon(K, bits, scales, output, 0, M / 16);
        free(bits);
        free(scales);
        return;
    }
#endif

    compute_rows_scalar((const block_q1_0 *)weights, K / 128, output, 0, M);
}

// =========================================================================
// ggml hook (threaded). Cached repack, parallel LUT build, parallel query.
// =========================================================================
bool ggml_q1_0_lut_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (src0->type != GGML_TYPE_Q1_0) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (dst->ne[1]  != 1 || dst->ne[2]  != 1 || dst->ne[3]  != 1) return false;

    const int64_t M = dst->ne[0];
    const int64_t K = src0->ne[0];

    if (K % 128 != 0)             return false;
    if (K > GGML_Q1_0_LUT_MAX_K)  return false;

    const block_q8_0 * activations;
    if (src1->type == GGML_TYPE_Q8_0) {
        activations = (const block_q8_0 *)src1->data;
    } else if (src1->type == GGML_TYPE_F32) {
        activations = (const block_q8_0 *)params->wdata;
    } else {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const block_q1_0 * weights     = (const block_q1_0 *)src0->data;
    float *            output      = (float *)dst->data;
    const int          num_q8_blks = (int)(K / 32);

#if defined(__ARM_NEON)
    const bool can_neon = (M % 16 == 0) && (M <= GGML_Q1_0_LUT_MAX_M);
#else
    const bool can_neon = false;
#endif

    // --- Phase A (thread 0 only): find or populate cache entry. -----------
    if (can_neon) {
        if (ith == 0) {
            bool inserted;
            g_current_slot = cache_find_or_insert((const void *)weights, M, K, &inserted);
            if (g_current_slot >= 0 && inserted) {
                repack_tensor(weights, M, K,
                              g_cache[g_current_slot].bits,
                              g_cache[g_current_slot].scales);
            }
        }
    }

    // --- Phase B (all threads): build LUTs in parallel. -------------------
    const int blocks_per_thread = (num_q8_blks + nth - 1) / nth;
    const int block_start       = ith * blocks_per_thread;
    const int block_end         = MIN(block_start + blocks_per_thread, num_q8_blks);
    if (block_start < block_end) {
        build_luts(activations, block_start, block_end);
    }

    // Barrier: wait for Phase A (thread 0) and Phase B (all threads).
    ggml_barrier(params->threadpool);

    // --- Phase C: query + scale-apply, parallel across output rows. -------
    if (can_neon && g_current_slot >= 0) {
#if defined(__ARM_NEON)
        const int num_groups        = (int)(M / 16);
        const int groups_per_thread = (num_groups + nth - 1) / nth;
        const int g_start = ith * groups_per_thread;
        const int g_end   = MIN(g_start + groups_per_thread, num_groups);
        if (g_start < g_end) {
            const struct repack_entry * e = &g_cache[g_current_slot];
            compute_groups_neon((int)K, e->bits, e->scales, output, g_start, g_end);
        }
#endif
    } else {
        // Scalar path: cache full or M not divisible by 16.
        const int64_t rows_per_thread = (M + nth - 1) / nth;
        const int64_t row_start       = (int64_t)ith * rows_per_thread;
        const int64_t row_end         = MIN(row_start + rows_per_thread, M);
        if (row_start < row_end) {
            compute_rows_scalar(weights, K / 128, output, (int)row_start, (int)row_end);
        }
    }

    return true;
}
