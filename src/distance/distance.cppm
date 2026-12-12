module;

#include <cstddef>
#include <span>

export module hector.distance;
import hector.common;

export namespace hector {

enum class DistanceKernel { kScalar, kAutoVec, kNeon };

// 返回「越小越好」的距离。
using DistanceFn = float (*)(const float* a, const float* b, size_t dim);

// 平方欧氏距离 Σ (a[i] - b[i])^2。
float L2SquaredScalar(const float* a, const float* b, size_t dim);
// 内积 Σ a[i] * b[i]。
float InnerProductScalar(const float* a, const float* b, size_t dim);

float L2SquaredAutoVec(const float* a, const float* b, size_t dim);
float InnerProductAutoVec(const float* a, const float* b, size_t dim);

float L2SquaredNeon(const float* a, const float* b, size_t dim);
float InnerProductNeon(const float* a, const float* b, size_t dim);

// kL2 返回 L2 平方；kInnerProduct / kCosine 返回负内积。
// 度量或写法的取值无效时返回 nullptr。
DistanceFn GetDistanceFn(MetricType m, DistanceKernel kernel);
// 默认使用 NEON 写法。
DistanceFn GetDistanceFn(MetricType m);

// 由 Table 保证所有分量有限且向量非零。
void NormalizeInPlace(std::span<float> v);

}  // namespace hector
