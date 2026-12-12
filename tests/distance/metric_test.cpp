#include <gtest/gtest.h>

#include <algorithm>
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

TEST(Int8DistanceTest, SymmetricRoundingAndZero) {
    std::array<int8_t, 6> code{};
    const auto params = QuantizeInt8(std::array{254.F, -254.F, 1.F, -1.F, 0.9F, -0.9F}, code);
    EXPECT_EQ(code, (std::array<int8_t, 6>{127, -127, 1, -1, 0, 0}));
    EXPECT_EQ(params.scale, 2);
    EXPECT_EQ(params.norm_squared, 2 * (254 * 254 + 2 * 2));

    const auto zero = QuantizeInt8(std::array<float, 6>{}, code);
    EXPECT_EQ(code, (std::array<int8_t, 6>{}));
    EXPECT_EQ(zero.scale, 0);
    EXPECT_EQ(zero.norm_squared, 0);
    EXPECT_EQ(Int8Distance(MetricType::kL2, zero, params, 0), params.norm_squared);
    EXPECT_EQ(Int8Distance(MetricType::kInnerProduct, zero, params, 0), 0);
}

TEST(Int8DistanceTest, IndependentScalesAndReconstructedNorms) {
    std::array<int8_t, 3> a{}, b{};
    const auto x = QuantizeInt8(std::array{127.F, 0.49F, -2.F}, a);
    const auto y = QuantizeInt8(std::array{254.F, 0.F, 6.F}, b);
    const auto dot = Int8DotNeon(a.data(), b.data(), a.size());
    EXPECT_EQ(dot, 127 * 127 - 6);
    EXPECT_EQ(Int8Distance(MetricType::kL2, x, y, dot), 127 * 127 + 8 * 8);
    EXPECT_EQ(Int8Distance(MetricType::kInnerProduct, x, y, dot), -2 * dot);
    EXPECT_EQ(Int8Distance(MetricType::kCosine, x, y, dot), -2 * dot);
}

TEST(Int8DistanceTest, SignedNeonBlocksAndEveryTailMatchScalar) {
    std::vector<int8_t> a(4096), b(4096);
    for (int i = 0; i < 4096; ++i) {
        a[i] = static_cast<int8_t>((i * 31 + 1) % 255 - 127);
        b[i] = static_cast<int8_t>((i * 7 + 11) % 255 - 127);
    }
    for (size_t n = 1; n <= 64; ++n) {
        EXPECT_EQ(Int8DotNeon(a.data(), b.data(), n), Int8DotScalar(a.data(), b.data(), n)) << n;
    }
    std::fill(a.begin(), a.end(), 127);
    std::fill(b.begin(), b.end(), -127);
    EXPECT_EQ(Int8DotNeon(a.data(), b.data(), a.size()), -4096 * 127 * 127);
}

} // namespace
} // namespace hector
