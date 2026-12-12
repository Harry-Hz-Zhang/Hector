module;

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

module hector.distance;

namespace hector {
namespace {

inline float32x4_t AccumulateL2(float32x4_t acc, const float *a, const float *b) {
    const float32x4_t diff = vsubq_f32(vld1q_f32(a), vld1q_f32(b));
    return vfmaq_f32(acc, diff, diff);
}

inline float32x4_t AccumulateIP(float32x4_t acc, const float *a, const float *b) { return vfmaq_f32(acc, vld1q_f32(a), vld1q_f32(b)); }

} // namespace

float L2SquaredNeon(const float *a, const float *b, size_t dim) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = AccumulateL2(acc0, a + i, b + i);
        acc1 = AccumulateL2(acc1, a + i + 4, b + i + 4);
        acc2 = AccumulateL2(acc2, a + i + 8, b + i + 8);
        acc3 = AccumulateL2(acc3, a + i + 12, b + i + 12);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= dim; i += 4) {
        acc = AccumulateL2(acc, a + i, b + i);
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float InnerProductNeon(const float *a, const float *b, size_t dim) {
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc0 = AccumulateIP(acc0, a + i, b + i);
        acc1 = AccumulateIP(acc1, a + i + 4, b + i + 4);
        acc2 = AccumulateIP(acc2, a + i + 8, b + i + 8);
        acc3 = AccumulateIP(acc3, a + i + 12, b + i + 12);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= dim; i += 4) {
        acc = AccumulateIP(acc, a + i, b + i);
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

int32_t Int8DotNeon(const int8_t *a, const int8_t *b, size_t dim) {
    int32x4_t acc = vdupq_n_s32(0);
    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

} // namespace hector
