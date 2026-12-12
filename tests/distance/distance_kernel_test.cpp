#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

import hector.common;
import hector.distance;

namespace hector {
namespace {

constexpr size_t kDims[] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,  16,  17,  18,  19,  20,   21,   22,
    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 63, 64, 65, 127, 128, 129, 384, 768, 1024, 4095, 4096,
};

struct Kernel {
    const char *name;
    DistanceKernel kind;
    DistanceFn l2;
    DistanceFn ip;
};

constexpr Kernel kKernels[] = {
    {"scalar", DistanceKernel::kScalar, L2SquaredScalar, InnerProductScalar},
    {"autovec", DistanceKernel::kAutoVec, L2SquaredAutoVec, InnerProductAutoVec},
    {"neon", DistanceKernel::kNeon, L2SquaredNeon, InnerProductNeon},
};

struct Reference {
    double l2 = 0;
    double ip = 0;
    double ip_abs_sum = 0;
};

Reference ComputeReference(std::span<const float> a, std::span<const float> b) {
    Reference ref;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i];
        const double y = b[i];
        const double diff = x - y;
        const double product = x * y;
        ref.l2 += diff * diff;
        ref.ip += product;
        ref.ip_abs_sum += std::abs(product);
    }
    return ref;
}

template <typename Distribution> void FillRandom(std::span<float> values, std::mt19937 &rng, Distribution &dist) {
    for (float &value : values) {
        value = static_cast<float>(dist(rng));
    }
}

TEST(DistanceKernelTest, IntegerDataExactAcrossKernels) {
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_int_distribution<int> dist(-8, 8);
    for (const size_t dim : kDims) {
        SCOPED_TRACE(dim);
        std::vector<float> a(dim), b(dim);
        for (int sample = 0; sample < 10; ++sample) {
            SCOPED_TRACE(sample);
            FillRandom(a, rng, dist);
            FillRandom(b, rng, dist);
            const Reference ref = ComputeReference(a, b);
            for (const auto &kernel : kKernels) {
                SCOPED_TRACE(kernel.name);
                EXPECT_EQ(kernel.l2(a.data(), b.data(), dim), ref.l2);
                EXPECT_EQ(kernel.ip(a.data(), b.data(), dim), ref.ip);
            }
        }
    }
}

TEST(DistanceKernelTest, RandomDataWithinBound) {
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_real_distribution<float> dist(-1, 1);
    for (const size_t dim : kDims) {
        SCOPED_TRACE(dim);
        const double factor = static_cast<double>(dim + 2) * FLT_EPSILON;
        std::vector<float> a(dim), b(dim);
        for (int sample = 0; sample < 100; ++sample) {
            SCOPED_TRACE(sample);
            FillRandom(a, rng, dist);
            FillRandom(b, rng, dist);
            const Reference ref = ComputeReference(a, b);
            for (const auto &kernel : kKernels) {
                SCOPED_TRACE(kernel.name);
                EXPECT_NEAR(kernel.l2(a.data(), b.data(), dim), ref.l2, factor * ref.l2);
                EXPECT_NEAR(kernel.ip(a.data(), b.data(), dim), ref.ip, factor * ref.ip_abs_sum);
            }
        }
    }
}

TEST(DistanceKernelTest, IdenticalAndZeroVectors) {
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_real_distribution<float> dist(-1, 1);
    for (const size_t dim : kDims) {
        SCOPED_TRACE(dim);
        std::vector<float> a(dim);
        FillRandom(a, rng, dist);
        const std::vector<float> zeros(dim, 0);
        for (const auto &kernel : kKernels) {
            SCOPED_TRACE(kernel.name);
            EXPECT_EQ(kernel.l2(a.data(), a.data(), dim), 0.0F);
            EXPECT_EQ(kernel.l2(zeros.data(), zeros.data(), dim), 0.0F);
            EXPECT_EQ(kernel.ip(zeros.data(), zeros.data(), dim), 0.0F);
        }
    }
}

TEST(DistanceKernelTest, NanPropagatesInAllKernels) {
    constexpr size_t kDim = 37;
    const std::array<float, kDim> zeros{};
    for (const size_t index : {0, 33, 36}) {
        SCOPED_TRACE(index);
        std::array<float, kDim> with_nan{};
        with_nan[index] = std::numeric_limits<float>::quiet_NaN();
        for (const auto &kernel : kKernels) {
            SCOPED_TRACE(kernel.name);
            for (const auto fn : {kernel.l2, kernel.ip}) {
                EXPECT_TRUE(std::isnan(fn(with_nan.data(), zeros.data(), kDim)));
                EXPECT_TRUE(std::isnan(fn(zeros.data(), with_nan.data(), kDim)));
            }
        }
    }
}

TEST(DistanceKernelTest, UnalignedPointersMatchAligned) {
    constexpr size_t kDim = 128;
    alignas(16) std::array<float, kDim + 2> a{}, b{};
    alignas(16) std::array<float, kDim> aligned_a{}, aligned_b{};
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_real_distribution<float> dist(-1, 1);
    FillRandom(a, rng, dist);
    FillRandom(b, rng, dist);
    std::copy_n(a.data() + 1, kDim, aligned_a.data());
    std::copy_n(b.data() + 1, kDim, aligned_b.data());
    for (const auto fn : {L2SquaredNeon, InnerProductNeon}) {
        EXPECT_EQ(fn(a.data() + 1, b.data() + 1, kDim), fn(aligned_a.data(), aligned_b.data(), kDim));
    }
}

TEST(DistanceKernelTest, GetDistanceFnSelectsKernel) {
    constexpr size_t kDim = 128;
    std::array<float, kDim> a{}, b{};
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定样本便于复现。
    std::uniform_real_distribution<float> dist(-1, 1);
    FillRandom(a, rng, dist);
    FillRandom(b, rng, dist);
    for (const auto &kernel : kKernels) {
        SCOPED_TRACE(kernel.name);
        EXPECT_EQ(GetDistanceFn(MetricType::kL2, kernel.kind), kernel.l2);
        const float expected = -kernel.ip(a.data(), b.data(), kDim);
        for (const auto metric : {MetricType::kInnerProduct, MetricType::kCosine}) {
            const DistanceFn fn = GetDistanceFn(metric, kernel.kind);
            ASSERT_NE(fn, nullptr);
            EXPECT_EQ(std::bit_cast<uint32_t>(fn(a.data(), b.data(), kDim)), std::bit_cast<uint32_t>(expected));
        }
        EXPECT_EQ(GetDistanceFn(static_cast<MetricType>(99), kernel.kind), nullptr);
    }
    EXPECT_EQ(GetDistanceFn(MetricType::kL2, static_cast<DistanceKernel>(99)), nullptr);
}

} // namespace
} // namespace hector
