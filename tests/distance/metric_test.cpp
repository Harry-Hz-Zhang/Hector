#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

import hector.common;
import hector.distance;

namespace hector {
namespace {

TEST(MetricTest, ScalarKernelsMatchHandComputed) {
    const std::vector<float> a = {1, 2, 3};
    const std::vector<float> b = {4, 5, 6};
    EXPECT_FLOAT_EQ(L2SquaredScalar(a.data(), b.data(), 3), 27.0F);
    EXPECT_FLOAT_EQ(InnerProductScalar(a.data(), b.data(), 3), 32.0F);

    // dim=1：(2-5)^2 = 9，2*5 = 10。
    const float x1 = 2;
    const float y1 = 5;
    EXPECT_FLOAT_EQ(L2SquaredScalar(&x1, &y1, 1), 9.0F);
    EXPECT_FLOAT_EQ(InnerProductScalar(&x1, &y1, 1), 10.0F);

    // dim=7：x = (1..7)，y = 全 1 → L2 = Σ (i-1)^2 = 0+1+4+9+16+25+36 = 91，
    // IP = Σ i = 28。
    const std::vector<float> x7 = {1, 2, 3, 4, 5, 6, 7};
    const std::vector<float> y7 = {1, 1, 1, 1, 1, 1, 1};
    EXPECT_FLOAT_EQ(L2SquaredScalar(x7.data(), y7.data(), 7), 91.0F);
    EXPECT_FLOAT_EQ(InnerProductScalar(x7.data(), y7.data(), 7), 28.0F);

    // GetDistanceFn：L2 为平方距离，IP 与 COSINE 为负内积。
    EXPECT_FLOAT_EQ(GetDistanceFn(MetricType::kL2)(a.data(), b.data(), 3), 27.0F);
    EXPECT_FLOAT_EQ(GetDistanceFn(MetricType::kInnerProduct)(a.data(), b.data(), 3), -32.0F);
    EXPECT_FLOAT_EQ(GetDistanceFn(MetricType::kCosine)(a.data(), b.data(), 3), -32.0F);
}

TEST(MetricTest, DefaultGetDistanceFnIsNeon) {
    EXPECT_EQ(GetDistanceFn(MetricType::kL2), &L2SquaredNeon);

    std::array<float, 128> a{}, b{};
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_real_distribution<float> dist(-1, 1);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }
    const float expected = -InnerProductNeon(a.data(), b.data(), a.size());
    for (const auto metric : {MetricType::kInnerProduct, MetricType::kCosine}) {
        const DistanceFn fn = GetDistanceFn(metric);
        ASSERT_NE(fn, nullptr);
        EXPECT_EQ(std::bit_cast<uint32_t>(fn(a.data(), b.data(), a.size())), std::bit_cast<uint32_t>(expected));
    }
}

TEST(MetricTest, NormalizesFiniteVectorsWithDoublePrecision) {
    std::vector<float> v = {3, 4};
    NormalizeInPlace(v);
    EXPECT_NEAR(v[0], 0.6F, 1e-6);
    EXPECT_NEAR(v[1], 0.8F, 1e-6);

    // 平方和超出 float 范围的有限向量仍能正确归一化。
    const float big = std::numeric_limits<float>::max();
    std::vector<float> large = {big, big};
    NormalizeInPlace(large);
    EXPECT_NEAR(large[0], std::sqrt(0.5F), 1e-6);
    EXPECT_NEAR(large[1], std::sqrt(0.5F), 1e-6);
}

} // namespace
} // namespace hector
