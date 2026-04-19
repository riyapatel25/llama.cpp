// ggml-cpu/arch/arm/quants-lut.c
//
// LUT-based Q1_0 x Q8_0 dot product kernel (1-bit Bonsai experiment).
//
// -------------------------------------------------------------------------
// Algorithm
// -------------------------------------------------------------------------
//
// Each Q1_0 block holds 128 weight bits and one fp16 scale d0.
// Each Q8_0 block holds 32 int8 activations and one fp16 scale d1.
// Four Q8_0 blocks pair with one Q1_0 block (128 / 32 = 4).
//
// Inside one Q8_0 block (32 weights, 32 activations) we chunk into 8 groups
// of 4 weights each. For each activation chunk we precompute all 16 possible
// signed-sum outcomes (the LUT). The weight chunk (4 bits packed as a nibble)
// indexes the table:
//
//     table[pat] = sum_{i=0..3} sign(bit_i of pat) * a[i]
//     where  sign(1) = +1, sign(0) = -1
//
// Then the per-block dot product is
//
//     sum = sum over 8 chunks of table_c[weight_nibble_c]
//
// and the final contribution to the overall dot product is d0 * d1 * sum.
//
// -------------------------------------------------------------------------
// Why this is expected to LOSE on tok/s at this level
// -------------------------------------------------------------------------
//
// ggml_vec_dot_* computes one output row at a time; the matmul dispatcher
// above us iterates rows. At this call site we query each of our 8 tables
// exactly once. The LUT amortization argument (build-table-once / query-
// many-times) requires rows to share the same activation tables -- that
// only happens at the matmul level, which we don't own from here.
//
// At vec_dot level the baseline SDOT path is near-optimal (1-cycle, 16-lane
// int8 MAC via ARM `sdot`). This kernel's purpose is:
//   1) A provably-correct reference for the LUT math, used to validate
//      the Phase 4 matmul-level kernel where LUT actually wins.
//   2) An honest measured baseline for the structural cost of LUT at this
//      level. Expected slowdown vs baseline: ~2-4x.
//
// -------------------------------------------------------------------------
// Correctness
// -------------------------------------------------------------------------
//
// Mathematically identical to the baseline; only the evaluation order
// differs. Floating-point sums within a Q8_0 block are taken in a different
// order (through the LUT intermediate), so expect non-zero but small numeric
// divergence (< 1e-3 relative for typical inputs). Coherent end-to-end model
// output is the practical correctness check.

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "../../quants.h"
#include "../../ggml-cpu-impl.h"

#include <stddef.h>
#include <stdint.h>
#include <assert.h>

void ggml_vec_dot_q1_0_q8_0_lut(int n, float * s, size_t bs,
                                const void * vx, size_t bx,
                                const void * vy, size_t by, int nrc) {
    const int qk = QK1_0;       // 128 weights per Q1_0 block
    const int nb = n / qk;      // number of Q1_0 blocks in the row

    assert(n % qk == 0);
    assert(nrc == 1);
    (void)bs; (void)bx; (void)by; (void)nrc;

    const block_q1_0 * x = vx;
    const block_q8_0 * y = vy;

    float sumf = 0.0f;

    // -----------------------------------------------------------------
    // Scalar LUT. No NEON here; see the header comment for rationale.
    // -----------------------------------------------------------------
    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        // 4 Q8_0 activation blocks per Q1_0 weight block
        for (int k = 0; k < 4; k++) {
            const block_q8_0 * yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);

            // Weight bits: 4 bytes = 32 bits = 8 weight-chunks of 4 bits each.
            // Bit layout (matches the baseline):
            //   byte[b], bit[0..3] -> chunk (2b + 0)  (lower nibble)
            //   byte[b], bit[4..7] -> chunk (2b + 1)  (upper nibble)
            const uint8_t * bits = &x[i].qs[k * 4];

            // 32 int8 activations
            const int8_t * a = yb->qs;

            int32_t block_sum = 0;  // accumulates all 8 chunks in this Q8_0 block

            for (int c = 0; c < 8; c++) {
                // ----- Extract the 4-bit weight pattern for this chunk -----
                const uint8_t byte    = bits[c >> 1];
                const uint8_t wpat    = (c & 1) ? (byte >> 4) : (byte & 0x0F);

                // ----- Build the 16-entry LUT for this 4-activation chunk --
                // Entry p stores  sum_{i=0..3} sign(bit_i of p) * a[c*4 + i]
                const int8_t a0 = a[c * 4 + 0];
                const int8_t a1 = a[c * 4 + 1];
                const int8_t a2 = a[c * 4 + 2];
                const int8_t a3 = a[c * 4 + 3];

                int16_t table[16];
                for (int p = 0; p < 16; p++) {
                    int16_t sum = 0;
                    sum += (p & 0x1) ? a0 : -a0;
                    sum += (p & 0x2) ? a1 : -a1;
                    sum += (p & 0x4) ? a2 : -a2;
                    sum += (p & 0x8) ? a3 : -a3;
                    table[p] = sum;
                }

                // ----- Query: one lookup at the weight-nibble index --------
                block_sum += (int32_t)table[wpat];
            }

            // Apply both scales once per Q8_0 block.
            sumf += d0 * d1 * (float)block_sum;
        }
    }

    *s = sumf;
}
