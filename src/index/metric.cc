#include "hector/index/metric.h"

#include <cmath>
#include <cstddef>
#include <span>

#include "absl/status/status.h"

namespace hector {
namespace {

float NegativeInnerProductScalar(const float* a, const float* b, size_t dim) {
  return -InnerProductScalar(a, b, dim);
}

float NegativeInnerProductAutoVec(const float* a, const float* b, size_t dim) {
  return -InnerProductAutoVec(a, b, dim);
}

float NegativeInnerProductNeon(const float* a, const float* b, size_t dim) {
  return -InnerProductNeon(a, b, dim);
}

}  // namespace

float L2SquaredScalar(const float* a, const float* b, size_t dim) {
  float sum = 0;
  for (size_t i = 0; i < dim; ++i) {
    const float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
}

float InnerProductScalar(const float* a, const float* b, size_t dim) {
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

DistanceFn GetDistanceFn(MetricType m) {
  return GetDistanceFn(m, DistanceKernel::kNeon);
}

absl::Status NormalizeInPlace(std::span<float> v) {
  // 用 double 累加：有限 float 的平方和不会溢出 double（4096 维时约 1e80）。
  double sum = 0;
  for (const float x : v) {
    if (!std::isfinite(x)) {
      return absl::InvalidArgumentError("vector contains a non-finite value");
    }
    sum += static_cast<double>(x) * static_cast<double>(x);
  }
  if (sum == 0) {
    return absl::InvalidArgumentError("cannot normalize a zero vector");
  }
  const double norm = std::sqrt(sum);
  for (float& x : v) {
    x = static_cast<float>(static_cast<double>(x) / norm);
  }
  return absl::OkStatus();
}

}  // namespace hector
