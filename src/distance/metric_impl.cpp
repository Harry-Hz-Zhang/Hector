module;

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

module hector.distance;
import hector.common;

namespace hector {
namespace {

float NegativeInnerProductScalar(const float *a, const float *b, size_t dim) { return -InnerProductScalar(a, b, dim); }

float NegativeInnerProductAutoVec(const float *a, const float *b, size_t dim) { return -InnerProductAutoVec(a, b, dim); }

float NegativeInnerProductNeon(const float *a, const float *b, size_t dim) { return -InnerProductNeon(a, b, dim); }

} // namespace

float L2SquaredScalar(const float *a, const float *b, size_t dim) {
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float InnerProductScalar(const float *a, const float *b, size_t dim) {
    float sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

DistanceFn GetDistanceFn(MetricType m, DistanceKernel kernel) {
    DistanceFn l2 = nullptr;
    DistanceFn negative_ip = nullptr;
    switch (kernel) {
    case DistanceKernel::kScalar:
        l2 = &L2SquaredScalar;
        negative_ip = &NegativeInnerProductScalar;
        break;
    case DistanceKernel::kAutoVec:
        l2 = &L2SquaredAutoVec;
        negative_ip = &NegativeInnerProductAutoVec;
        break;
    case DistanceKernel::kNeon:
        l2 = &L2SquaredNeon;
        negative_ip = &NegativeInnerProductNeon;
        break;
    }
    switch (m) {
    case MetricType::kL2:
        return l2;
    case MetricType::kInnerProduct:
    case MetricType::kCosine:
        return negative_ip;
    }
    return nullptr;
}

DistanceFn GetDistanceFn(MetricType m) { return GetDistanceFn(m, DistanceKernel::kNeon); }

Int8Params QuantizeInt8(std::span<const float> row, std::span<int8_t> code) {
    float peak = 0;
    for (float x : row) {
        peak = std::max(peak, std::abs(x));
    }
    if (peak == 0) {
        std::fill(code.begin(), code.end(), 0);
        return {0, 0};
    }

    const double scale = static_cast<double>(peak) / 127;
    int32_t norm = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        code[i] = static_cast<int8_t>(std::round(static_cast<double>(row[i]) / scale));
        norm += code[i] * code[i];
    }
    return {scale, norm * scale * scale};
}

int32_t Int8DotScalar(const int8_t *a, const int8_t *b, size_t dim) {
    int32_t sum = 0;
    for (size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float Int8Distance(MetricType metric, const Int8Params &a, const Int8Params &b, int32_t dot) {
    const double product = dot * a.scale * b.scale;
    return static_cast<float>(metric == MetricType::kL2 ? a.norm_squared + b.norm_squared - 2 * product : -product);
}

void NormalizeInPlace(std::span<float> v) {
    // 用 double 累加：有限 float 的平方和不会溢出 double（4096 维时约 1e80）。
    double sum = 0;
    for (const float x : v) {
        sum += static_cast<double>(x) * static_cast<double>(x);
    }
    const double norm = std::sqrt(sum);
    for (float &x : v) {
        x = static_cast<float>(static_cast<double>(x) / norm);
    }
}

} // namespace hector
