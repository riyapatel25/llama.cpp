// test-q1_0-lut.cpp
//
// Unit test for the matmul-level Q1_0 x Q8_0 LUT kernel.
//
// Strategy: for random but properly-quantized weight and activation data,
// compute one matmul two ways:
//   (1) reference: per-row ggml baseline vec_dot (what upstream uses today)
//   (2) ours:      the LUT kernel's raw single-threaded entry point
// The two results must agree within a tight numerical tolerance. Because
// both paths reduce the same signed-int products and apply the same fp16
// scales, any difference must come from associativity of floating-point
// sum order, which for realistic magnitudes stays well under 1e-3 relative.

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Our raw kernel entry point (from ggml/src/ggml-cpu/arch/arm/quants-lut.c).
// Available only when built with -DGGML_Q1_0_LUT=ON.
extern "C" void ggml_q1_0_lut_mul_mat_raw(
    int M, int K,
    const void * weights,
    const void * q8_activations,
    float * output);

// ---------------------------------------------------------------------------
// One test case: pick (M, K), generate random fp32 data, quantize, then
// compare the two computation paths.
// ---------------------------------------------------------------------------
static int run_case(int M, int K, uint64_t seed, float tolerance) {
    printf("\n[case M=%d K=%d seed=%llu tol=%g]\n",
           M, K, (unsigned long long)seed, tolerance);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> weights_f32((size_t)M * K);
    std::vector<float> acts_f32(K);
    for (auto & v : weights_f32) v = dist(rng);
    for (auto & v : acts_f32)    v = dist(rng);

    const auto * q1_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q1_0);
    const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    if (!q1_traits || !q8_traits) {
        printf("  FAIL: could not get Q1_0 or Q8_0 traits\n");
        return 1;
    }
    if (!q1_traits->from_float || !q1_traits->vec_dot || !q8_traits->from_float) {
        printf("  FAIL: missing quantize/vec_dot function pointers\n");
        return 1;
    }

    const size_t q1_row_bytes = ggml_row_size(GGML_TYPE_Q1_0, K);
    const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, K);

    std::vector<uint8_t> weights_q1((size_t)M * q1_row_bytes);
    std::vector<uint8_t> acts_q8(q8_row_bytes);

    // Quantize row-by-row (each call takes one row of K elements).
    for (int r = 0; r < M; r++) {
        q1_traits->from_float(weights_f32.data() + (size_t)r * K,
                              weights_q1.data() + (size_t)r * q1_row_bytes,
                              K);
    }
    q8_traits->from_float(acts_f32.data(), acts_q8.data(), K);

    // Reference: standard ggml per-row vec_dot.
    std::vector<float> ref(M, 0.0f);
    for (int r = 0; r < M; r++) {
        q1_traits->vec_dot(K, &ref[r], 0,
                           weights_q1.data() + (size_t)r * q1_row_bytes, 0,
                           acts_q8.data(),     0,
                           1);
    }

    // Ours: one call, full M rows.
    std::vector<float> ours(M, 0.0f);
    ggml_q1_0_lut_mul_mat_raw(M, K,
                              weights_q1.data(),
                              acts_q8.data(),
                              ours.data());

    // Compare. Track absolute and relative max diff.
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    int   worst_r = 0;
    for (int r = 0; r < M; r++) {
        const float a = std::fabs(ref[r] - ours[r]);
        const float denom = std::max(std::fabs(ref[r]), 1e-6f);
        const float rel = a / denom;
        if (a > max_abs) { max_abs = a; worst_r = r; }
        if (rel > max_rel) max_rel = rel;
    }

    printf("  max_abs=%.2e  max_rel=%.2e  worst row=%d (ref=%+.4e ours=%+.4e)\n",
           max_abs, max_rel, worst_r, ref[worst_r], ours[worst_r]);

    if (max_abs > tolerance) {
        printf("  FAIL: max_abs %.3e exceeds tolerance %.3e\n", max_abs, tolerance);
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Hand-computed tiny case: all weights = +1 (bit 1), all activations = +1
// scaled. Every row's dot product should equal K * w_scale * a_scale exactly.
// ---------------------------------------------------------------------------
static int run_sign_sanity_case() {
    printf("\n[sign sanity: all +1 weights vs all +1 activations]\n");

    const int M = 4;
    const int K = 256;

    std::vector<float> weights_f32((size_t)M * K, 0.5f);
    std::vector<float> acts_f32(K, 0.5f);

    const auto * q1_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q1_0);
    const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);

    const size_t q1_row_bytes = ggml_row_size(GGML_TYPE_Q1_0, K);
    const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, K);

    std::vector<uint8_t> weights_q1((size_t)M * q1_row_bytes);
    std::vector<uint8_t> acts_q8(q8_row_bytes);

    for (int r = 0; r < M; r++) {
        q1_traits->from_float(weights_f32.data() + (size_t)r * K,
                              weights_q1.data() + (size_t)r * q1_row_bytes, K);
    }
    q8_traits->from_float(acts_f32.data(), acts_q8.data(), K);

    std::vector<float> ref(M, 0.0f);
    for (int r = 0; r < M; r++) {
        q1_traits->vec_dot(K, &ref[r], 0,
                           weights_q1.data() + (size_t)r * q1_row_bytes, 0,
                           acts_q8.data(), 0, 1);
    }
    std::vector<float> ours(M, 0.0f);
    ggml_q1_0_lut_mul_mat_raw(M, K, weights_q1.data(), acts_q8.data(), ours.data());

    float max_abs = 0.0f;
    for (int r = 0; r < M; r++) {
        max_abs = std::max(max_abs, std::fabs(ref[r] - ours[r]));
        printf("  row %d: ref=%+.6e ours=%+.6e\n", r, ref[r], ours[r]);
    }
    printf("  max_abs=%.2e\n", max_abs);
    if (max_abs > 1e-4f) {
        printf("  FAIL: max_abs %.3e > 1e-4\n", max_abs);
        return 1;
    }
    printf("  PASS\n");
    return 0;
}

int main() {
    int failed = 0;

    // 1. Hand-sanity: constant weights/activations.
    failed += run_sign_sanity_case();

    // 2. Small random cases to exercise different K, M shapes.
    //    Tolerance 1e-3 on absolute difference is generous given the scales
    //    involved; a correct implementation typically lands 1-2 orders tighter.
    failed += run_case( 16,  128, 42, 1e-3f);   // smallest valid K (1 Q1_0 block)
    failed += run_case( 32,  256, 7,  1e-3f);   // 2 blocks
    failed += run_case(128,  512, 123, 1e-3f);  // 4 blocks, M aligned
    failed += run_case(  8,  640, 99,  1e-3f);  // non-power-of-two K
    failed += run_case(256, 1024, 17,  1e-3f);  // medium

    // 3. Bonsai-realistic shapes from Bonsai 1.7B forward pass.
    //    Tolerance 3e-3 abs; typical observed max-abs-diff << 1e-4 even at
    //    these sizes because the FP sum order differs only within each
    //    Q8_0 block.
    failed += run_case(256, 2048, 31337, 2e-3f);
    failed += run_case(2048, 2048, 101, 3e-3f);  // q_proj / o_proj
    failed += run_case(1024, 2048, 202, 3e-3f);  // k_proj / v_proj
    failed += run_case(6144, 2048, 303, 3e-3f);  // gate_proj / up_proj
    failed += run_case(2048, 6144, 404, 3e-3f);  // down_proj (large K)

    // 4. Non-aligned M: forces scalar fallback path.
    failed += run_case( 17, 256, 47, 1e-3f);
    failed += run_case( 48, 512, 53, 1e-3f);  // M=48 divisible -> NEON; sanity for 3 groups
    failed += run_case( 35, 256, 59, 1e-3f);

    printf("\n===== %s =====\n", failed ? "TEST FAILED" : "ALL TESTS PASSED");
    return failed ? 1 : 0;
}
