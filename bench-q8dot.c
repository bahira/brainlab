// Microbench: ggml XENO-Q8 dot, gather LUT (xeno_ggml_types.h) vs pshufb LUT (ingemv.c style).
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "xeno_ggml_types.h"

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// Same math as xeno_vec_dot_q8_f32_avx2, only the LUT lookup differs: shuffle_epi8 instead of i32gather.
static inline float dot_q8_pshufb(int n, const block_xeno_q8 *vx, const float *y, const xq_lut *L) {
    uint8_t lutb[32];
    for (int i = 0; i < 32; i++) lutb[i] = L->exp_lut[i & 15];
    const __m256i lut_v = _mm256_loadu_si256((const __m256i *)lutb);
    const __m256i m255 = _mm256_set1_epi32(0xFF);
    const __m256i vc = _mm256_set1_epi32(15), v7 = _mm256_set1_epi32(7), v8 = _mm256_set1_epi32(8);
    const __m256i v0 = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n / QK_XENO; b++) {
        const uint8_t *q = vx[b].qs;
        const float *yy = y + b * QK_XENO;
        for (int h = 0; h < 4; h++) {
            __m128i bytes = _mm_loadl_epi64((const __m128i *)(q + h * 8));
            __m256i bv = _mm256_cvtepu8_epi32(bytes);
            __m256i code = _mm256_and_si256(_mm256_srli_epi32(bv, 4), vc);
            __m256i e = _mm256_and_si256(_mm256_shuffle_epi8(lut_v, code), m255);
            __m256i sg = _mm256_and_si256(_mm256_srli_epi32(bv, 3), _mm256_set1_epi32(1));
            __m256i m = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(bv, v7), 4), v8);
            __m256i u = _mm256_or_si256(_mm256_slli_epi32(sg, 31),
                        _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
            __m256 w = _mm256_castsi256_ps(u);
            __m256 keep = _mm256_castsi256_ps(_mm256_cmpgt_epi32(e, v0));
            w = _mm256_and_ps(w, keep);
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(yy + h * 8), acc);
        }
    }
    return xeno_hsum256(acc);
}

int main(void) {
    srand(1234);
    const int n = 1 << 20;                     // 1 Mi weights
    float *w = malloc(n * sizeof(float)), *x = malloc(n * sizeof(float));
    uint16_t *bf = malloc(n * sizeof(uint16_t));
    for (int i = 0; i < n; i++) { w[i] = (float)(rand() / (double)RAND_MAX - 0.5) * 0.08f; x[i] = (float)(rand() / (double)RAND_MAX - 0.5); bf[i] = xeno_f32_bf16(w[i]); }
    xq_lut L; xq_build_lut(&L, bf, n);
    block_xeno_q8 *q8 = malloc(n / QK_XENO * sizeof(block_xeno_q8));
    xeno_quantize_row_q8(w, q8, n, &L);

    float ref = xeno_vec_dot_q8_f32(n, q8, x, &L);
    float a_gather = xeno_vec_dot_q8_f32_avx2(n, q8, x, &L);
    float a_pshufb = dot_q8_pshufb(n, q8, x, &L);
    printf("scalar=%.6f gather=%.6f pshufb=%.6f\n", (double)ref, (double)a_gather, (double)a_pshufb);
    printf("rel err gather=%.2e pshufb=%.2e  gather-vs-pshufb=%.2e\n",
           fabs((double)a_gather - ref) / fabs(ref), fabs((double)a_pshufb - ref) / fabs(ref),
           fabs((double)a_gather - a_pshufb) / fabs(ref));

    const int R = 200;
    double bg = 1e9, bp = 1e9, bs = 1e9; float sink = 0;
    for (int r = 0; r < R; r++) {
        double t0 = now_s(); sink += xeno_vec_dot_q8_f32_avx2(n, q8, x, &L); double t1 = now_s();
        sink += dot_q8_pshufb(n, q8, x, &L);                            double t2 = now_s();
        sink += xeno_vec_dot_q8_f32(n, q8, x, &L);                      double t3 = now_s();
        if (t1 - t0 < bg) bg = t1 - t0; if (t2 - t1 < bp) bp = t2 - t1; if (t3 - t2 < bs) bs = t3 - t2;
    }
    printf("%-22s %8.3f ms  %6.2f Gweight/s\n", "scalar q8 dot", bs * 1e3, n / bs / 1e9);
    printf("%-22s %8.3f ms  %6.2f Gweight/s  (%.2fx scalar)\n", "avx2 gather LUT", bg * 1e3, n / bg / 1e9, bs / bg);
    printf("%-22s %8.3f ms  %6.2f Gweight/s  (%.2fx scalar, %.2fx gather)\n", "avx2 pshufb LUT", bp * 1e3, n / bp / 1e9, bs / bp, bg / bp);
    return sink == 12345.0f; // keep the compiler from folding
}
