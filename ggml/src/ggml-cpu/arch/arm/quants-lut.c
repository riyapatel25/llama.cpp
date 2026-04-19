// ggml-cpu/arch/arm/quants-lut.c
//
// Matmul-level LUT kernel for Q1_0 x Q8_0 (1-bit Bonsai experiment).
//
// Hook into `ggml_compute_forward_mul_mat` above the per-row vec_dot loop so
// activation-derived lookup tables are built *once per matmul* and reused
// across all output rows. This is the amortization vec_dot-level LUT
// couldn't provide.
//
// -------------------------------------------------------------------------
// Algorithm (scalar reference; this is commit 1)
// -------------------------------------------------------------------------
//
// For one matmul of shape (M, K) x (K,) -> (M,) with Q1_0 weights and
// Q8_0 activations:
//
//   Phase B: Build K/4 lookup tables from the Q8_0 activations (once).
//            Each table is 16 int16 entries; entry p stores the signed sum
//            sum_i=0..3 sign(bit_i of p) * activation[chunk*4 + i].
//
//   Phase C: For each output row (thread-partitioned), iterate K/4 chunks,
//            use the weight 4-bit nibble as a LUT index, accumulate into
//            int32. Apply fp16 scales at each Q8_0-block boundary.
//
// Int16 table entries are safe: |sum| <= 4 * 127 = 508 < 32767. int32
// per-Q8_0-block accumulator: |sum| <= 32 * 127 = 4064. fp32 row sum is
// always safe for realistic layer sizes.
//
// NEON optimization lands in later commits; this file's scalar loop is the
// correctness baseline that SIMD paths must match bit-for-bit at the int16
// table stage.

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
#include <assert.h>
#include <string.h>

// Maximum K (inner dim) this kernel supports. Larger matmuls fall through to
// the baseline path. 16384 covers Bonsai's largest MLP intermediate with
// headroom; bump if we ever need it.
#define GGML_Q1_0_LUT_MAX_K 16384

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// ---------- static scratch (shared across compute threads) -----------------
// One matmul op runs at a time in ggml's scheduler, so static globals are
// safe: all worker threads cooperate on the same op, then move on.
//
// g_lut_table:   (K/4) tables * 16 int16 entries.
//   indexed by [q8_block * 8 + chunk_within_block][pattern 0..15]
// g_act_scales:  (K/32) fp32 scales, one per Q8_0 block.
static int16_t g_lut_table[GGML_Q1_0_LUT_MAX_K / 4 * 16];
static float   g_act_scales[GGML_Q1_0_LUT_MAX_K / 32];

// ---------- Phase B: build LUT tables from Q8_0 activations ----------------
// Caller partitions q8_block range across threads; each thread writes its
// own slice of g_lut_table / g_act_scales. Slices never overlap.
static void build_luts(
    const block_q8_0 * activations,
    int block_start,
    int block_end
) {
    for (int b = block_start; b < block_end; b++) {
        const block_q8_0 * q8 = &activations[b];
        g_act_scales[b] = GGML_CPU_FP16_TO_FP32(q8->d);
        const int8_t * qs = q8->qs;

        // 8 chunks of 4 activations each within this Q8_0 block.
        for (int c = 0; c < 8; c++) {
            int16_t * table = &g_lut_table[(b * 8 + c) * 16];
            const int8_t a0 = qs[c * 4 + 0];
            const int8_t a1 = qs[c * 4 + 1];
            const int8_t a2 = qs[c * 4 + 2];
            const int8_t a3 = qs[c * 4 + 3];

            // Unrolled 16-way: entry p flips sign of a_i when bit_i of p is 0.
            // Matches baseline convention: w_i = s_g * (2*b_i - 1).
            for (int p = 0; p < 16; p++) {
                int16_t sum = 0;
                sum += (p & 0x1) ? a0 : (int16_t)-a0;
                sum += (p & 0x2) ? a1 : (int16_t)-a1;
                sum += (p & 0x4) ? a2 : (int16_t)-a2;
                sum += (p & 0x8) ? a3 : (int16_t)-a3;
                table[p] = sum;
            }
        }
    }
}

// ---------- Phase C+D: query LUTs for a row range, apply scales ------------
// Each thread processes a non-overlapping slice of output rows.
static void compute_rows(
    const block_q1_0 * weights,
    int64_t row_stride_blocks,  // Q1_0 blocks per row
    float * output,
    int row_start,
    int row_end
) {
    for (int r = row_start; r < row_end; r++) {
        const block_q1_0 * w_row = &weights[(size_t)r * (size_t)row_stride_blocks];
        float row_sum = 0.0f;

        for (int i = 0; i < (int)row_stride_blocks; i++) {
            const float d0 = GGML_CPU_FP16_TO_FP32(w_row[i].d);
            const uint8_t * bits = w_row[i].qs;  // 16 bytes = 128 weight bits

            // 4 Q8_0 activation blocks paired with this Q1_0 block.
            for (int k = 0; k < 4; k++) {
                const int abs_block   = i * 4 + k;
                const float d1        = g_act_scales[abs_block];
                const uint8_t * bytes = &bits[k * 4];  // 4 bytes = 32 weight bits

                int32_t block_sum = 0;

                // 8 chunks of 4 weights within this Q8_0 block.
                // Bit layout matches baseline: byte b holds chunks (2b, 2b+1)
                // as lower and upper nibble respectively.
                for (int c = 0; c < 8; c++) {
                    const uint8_t byte    = bytes[c >> 1];
                    const uint8_t nibble  = (c & 1) ? (byte >> 4) : (byte & 0x0F);
                    const int16_t * table = &g_lut_table[(abs_block * 8 + c) * 16];
                    block_sum += (int32_t)table[nibble];
                }

                row_sum += d0 * d1 * (float)block_sum;
            }
        }

        output[r] = row_sum;
    }
}

// ---------- Raw API: single-threaded, for unit testing ---------------------
// Mirrors what the ggml hook does but without threading or tensor plumbing.
// - weights:         array of block_q1_0, M rows x (K/128) blocks
// - q8_activations:  array of block_q8_0, K/32 blocks
// - output:          float[M], one value per output row
void ggml_q1_0_lut_mul_mat_raw(
    int M,
    int K,
    const void * weights,
    const void * q8_activations,
    float * output
) {
    assert(K % 128 == 0);
    assert(K <= GGML_Q1_0_LUT_MAX_K);

    const int num_q8_blocks      = K / 32;
    const int64_t row_stride_blk = K / 128;

    build_luts((const block_q8_0 *)q8_activations, 0, num_q8_blocks);
    compute_rows((const block_q1_0 *)weights, row_stride_blk, output, 0, M);
}

// ---------- ggml hook entry ------------------------------------------------
// Returns true if this matmul was handled. Returns false to fall through to
// the standard per-row vec_dot path (for unsupported shapes).
bool ggml_q1_0_lut_mul_mat(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];  // weights, Q1_0
    const struct ggml_tensor * src1 = dst->src[1];  // activations

    // --- Gate on supported shape/type set ---
    if (src0->type != GGML_TYPE_Q1_0) return false;
    // No batching / broadcasting in this first cut.
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (dst->ne[1]  != 1 || dst->ne[2]  != 1 || dst->ne[3]  != 1) return false;

    const int64_t M = dst->ne[0];
    const int64_t K = src0->ne[0];

    if (K % 128 != 0)            return false;
    if (K > GGML_Q1_0_LUT_MAX_K) return false;

    // Locate Q8_0 activations. ggml's from_float pass has already run before
    // our hook fires (see `ggml_compute_forward_mul_mat` around the second
    // GGML_USE_LLAMAFILE block).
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

    const block_q1_0 * weights      = (const block_q1_0 *)src0->data;
    float *            output       = (float *)dst->data;
    const int          num_q8_blks  = (int)(K / 32);
    const int64_t      row_stride_b = K / 128;

    // --- Phase B (parallel across Q8_0 blocks) ---
    const int blocks_per_thread = (num_q8_blks + nth - 1) / nth;
    const int block_start       = ith * blocks_per_thread;
    const int block_end         = MIN(block_start + blocks_per_thread, num_q8_blks);
    if (block_start < block_end) {
        build_luts(activations, block_start, block_end);
    }

    // --- Barrier: all threads must finish Phase B before any Phase C read ---
    ggml_barrier(params->threadpool);

    // --- Phase C+D (parallel across output rows) ---
    const int64_t rows_per_thread = (M + nth - 1) / nth;
    const int64_t row_start       = (int64_t)ith * rows_per_thread;
    const int64_t row_end         = MIN(row_start + rows_per_thread, M);
    if (row_start < row_end) {
        compute_rows(weights, row_stride_b, output, (int)row_start, (int)row_end);
    }

    return true;
}
