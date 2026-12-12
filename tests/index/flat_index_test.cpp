#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "fake_accessors.h"

import hector.common;
import hector.distance;
import hector.index;

namespace hector {
namespace {

using ::hector::testing::FakeDenseAccessor;

constexpr std::array kKernels = {DistanceKernel::kScalar, DistanceKernel::kAutoVec, DistanceKernel::kNeon};

struct ExpectedHit {
    RowId row_id;
    float distance;
};

void ExpectHits(const std::vector<Hit> &actual, const std::vector<ExpectedHit> &expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i].row_id, expected[i].row_id) << "at " << i;
        EXPECT_NEAR(actual[i].distance, expected[i].distance, 1e-6) << "at " << i;
    }
}

std::vector<RowId> RowIds(const std::vector<Hit> &hits) {
    std::vector<RowId> ids;
    ids.reserve(hits.size());
    for (const Hit &hit : hits) {
        ids.push_back(hit.row_id);
    }
    return ids;
}

void AddAll(FlatIndex &index, RowId n) {
    for (RowId id = 0; id < n; ++id) {
        index.Add(id);
    }
}

TEST(FlatIndexTest, L2SearchReturnsExactTopK) {
    FakeDenseAccessor accessor(2, {{0, 0}, {1, 0}, {3, 0}});
    FlatIndex index(2, MetricType::kL2, &accessor);
    AddAll(index, 3);

    const std::vector<float> query = {0.9F, 0};
    ExpectHits(index.Search(query, 2, SearchParams{}, RowFilter::AllowAll(3)), {{1, 0.01F}, {0, 0.81F}});
}

TEST(FlatIndexTest, InnerProductOrdersByNegativeDot) {
    FakeDenseAccessor accessor(2, {{0.5F, 0}, {2, 0}});
    FlatIndex index(2, MetricType::kInnerProduct, &accessor);
    AddAll(index, 2);

    const std::vector<float> query = {1, 0};
    ExpectHits(index.Search(query, 2, SearchParams{}, RowFilter::AllowAll(2)), {{1, -2.0F}, {0, -0.5F}});
}

std::vector<std::vector<float>> RandomVectors(size_t count, uint32_t dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<std::vector<float>> rows(count, std::vector<float>(dim));
    for (auto &row : rows) {
        for (float &value : row) {
            value = dist(rng);
        }
    }
    return rows;
}

double ReferenceDistance(MetricType metric, std::span<const float> query, std::span<const float> row) {
    double sum = 0;
    for (size_t i = 0; i < query.size(); ++i) {
        const double x = query[i];
        const double y = row[i];
        const double diff = x - y;
        sum += metric == MetricType::kL2 ? diff * diff : -x * y;
    }
    return sum;
}

TEST(FlatIndexTest, KernelsReturnSameTopK) {
    constexpr uint32_t kDim = 128;
    constexpr uint32_t kTopK = 10;
    FakeDenseAccessor accessor(kDim, RandomVectors(1000, kDim, 42));
    const auto queries = RandomVectors(10, kDim, 7);
    for (const auto metric : {MetricType::kL2, MetricType::kInnerProduct}) {
        SCOPED_TRACE(static_cast<int>(metric));
        FlatIndex indexes[] = {
            {kDim, metric, &accessor, kKernels[0]}, {kDim, metric, &accessor, kKernels[1]}, {kDim, metric, &accessor, kKernels[2]}};
        for (auto &index : indexes) {
            AddAll(index, accessor.size());
        }

        for (size_t q = 0; q < queries.size(); ++q) {
            SCOPED_TRACE(q);
            const auto &query = queries[q];
            std::vector<std::pair<double, RowId>> reference;
            reference.reserve(accessor.size());
            for (RowId id = 0; id < accessor.size(); ++id) {
                reference.emplace_back(ReferenceDistance(metric, query, accessor.Get(id)), id);
            }
            std::sort(reference.begin(), reference.end());

            double max_error = 0;
            for (size_t i = 0; i <= kTopK; ++i) {
                const auto [distance, id] = reference[i];
                const auto row = accessor.Get(id);
                for (const auto kernel : kKernels) {
                    const auto fn = GetDistanceFn(metric, kernel);
                    max_error = std::max(max_error, std::abs(fn(query.data(), row.data(), kDim) - distance));
                }
            }
            std::vector<RowId> expected;
            for (size_t i = 0; i < kTopK; ++i) {
                ASSERT_GT(reference[i + 1].first - reference[i].first, 2 * max_error) << "测试数据出现近似并列，排名 " << i + 1;
                expected.push_back(reference[i].second);
            }

            std::array<std::vector<RowId>, kKernels.size()> ids;
            for (size_t k = 0; k < kKernels.size(); ++k) {
                SCOPED_TRACE(k);
                const auto hits = indexes[k].Search(query, kTopK, SearchParams{}, RowFilter::AllowAll(accessor.size()));
                ids[k] = RowIds(hits);
                ASSERT_EQ(ids[k], expected);
                const auto fn = GetDistanceFn(metric, kKernels[k]);
                for (const auto &hit : hits) {
                    const auto row = accessor.Get(hit.row_id);
                    EXPECT_EQ(std::bit_cast<uint32_t>(hit.distance), std::bit_cast<uint32_t>(fn(query.data(), row.data(), kDim)));
                }
            }
            EXPECT_EQ(ids[0], ids[1]);
            EXPECT_EQ(ids[0], ids[2]);
        }
    }
}

TEST(FlatIndexTest, DefaultKernelMatchesNeon) {
    constexpr uint32_t kDim = 5;
    const std::array<float, kDim> query{};
    FakeDenseAccessor accessor(kDim, {{4096, 1, 1, 1, 0}, {0, 2, 0, 0, 1}, {1, 0, 0, 0, 0}});
    const auto first = accessor.Get(0);
    ASSERT_NE(L2SquaredNeon(query.data(), first.data(), kDim), L2SquaredScalar(query.data(), first.data(), kDim));
    FlatIndex index(kDim, MetricType::kL2, &accessor);
    AddAll(index, accessor.size());

    const auto hits = index.Search(query, 3, SearchParams{}, RowFilter::AllowAll(accessor.size()));
    ASSERT_EQ(RowIds(hits), (std::vector<RowId>{2, 1, 0}));
    for (const auto &hit : hits) {
        const auto row = accessor.Get(hit.row_id);
        EXPECT_EQ(std::bit_cast<uint32_t>(hit.distance), std::bit_cast<uint32_t>(L2SquaredNeon(query.data(), row.data(), kDim)));
    }
}

TEST(FlatIndexTest, RespectsRowFilter) {
    FakeDenseAccessor accessor(2, {{0, 0}, {1, 0}, {2, 0}, {3, 0}});
    FlatIndex index(2, MetricType::kL2, &accessor);
    AddAll(index, 4);
    ConcurrentBitmap tombstones(16);
    tombstones.Set(0);
    Bitmap allow(4);
    allow.Set(0);
    allow.Set(1);
    allow.Set(3);
    accessor.ResetCounts();

    const std::vector<float> query = {0, 0};
    const auto hits = index.Search(query, 4, SearchParams{}, RowFilter(4, &tombstones, &allow));
    EXPECT_EQ(RowIds(hits), (std::vector<RowId>{1, 3}));
    EXPECT_EQ(accessor.get_count(0), 0);
    EXPECT_EQ(accessor.get_count(2), 0);
    EXPECT_EQ(accessor.get_count(1), 1);
    EXPECT_EQ(accessor.get_count(3), 1);
}

TEST(FlatIndexTest, ExcludesRowsBeyondPublishedCount) {
    FakeDenseAccessor accessor(1, {{0}, {1}, {2}, {3}, {4}});
    FlatIndex index(1, MetricType::kL2, &accessor);
    AddAll(index, 5);
    accessor.ResetCounts();

    // 查询靠近未发布的行 4，但只能看到 row_count=3 以内的行。
    const std::vector<float> query = {4};
    const auto hits = index.Search(query, 5, SearchParams{}, RowFilter::AllowAll(3));
    EXPECT_EQ(RowIds(hits), (std::vector<RowId>{2, 1, 0}));
    EXPECT_EQ(accessor.get_count(3), 0);
    EXPECT_EQ(accessor.get_count(4), 0);
}

TEST(FlatIndexTest, FewerRowsThanTopK) {
    FakeDenseAccessor accessor(2, {{0, 0}, {1, 1}});
    const std::vector<float> query = {0, 0};

    FlatIndex index(2, MetricType::kL2, &accessor);
    AddAll(index, 2);
    ExpectHits(index.Search(query, 10, SearchParams{}, RowFilter::AllowAll(2)), {{0, 0.0F}, {1, 2.0F}});

    FlatIndex empty(2, MetricType::kL2, &accessor);
    const auto none = empty.Search(query, 10, SearchParams{}, RowFilter::AllowAll(2));
    EXPECT_TRUE(none.empty());
}

TEST(FlatIndexTest, NoncontiguousRowsKeepOriginalIds) {
    FakeDenseAccessor accessor(1, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}});
    FlatIndex index(1, MetricType::kL2, &accessor);
    index.Add(1);
    index.Add(3);
    index.Add(7);
    EXPECT_EQ(index.Size(), 3U);
    ConcurrentBitmap tombstones(8);
    tombstones.Set(3);
    const std::array<float, 1> query{5};
    ExpectHits(index.Search(query, 3, {}, RowFilter(8, &tombstones, nullptr)), {{7, 4.0F}, {1, 16.0F}});
}

TEST(FlatIndexTest, TiesBreakByRowIdAscending) {
    FakeDenseAccessor accessor(1, {{1}, {1}, {1}, {1}, {1}});
    FlatIndex index(1, MetricType::kL2, &accessor);
    // 倒序加入，迫使堆在距离相同时淘汰 row id 较大的一方。
    for (RowId id = 5; id-- > 0;) {
        index.Add(id);
    }
    const std::vector<float> query = {0};
    ExpectHits(index.Search(query, 3, SearchParams{}, RowFilter::AllowAll(5)), {{0, 1.0F}, {1, 1.0F}, {2, 1.0F}});
}

TEST(FlatIndexTest, NanDistanceRanksLast) {
    // 两个 NEON 累加器分别得到正、负无穷，归并时才产生 NaN。
    constexpr uint32_t kDim = 16;
    constexpr float kMax = std::numeric_limits<float>::max();
    std::vector<float> query(kDim);
    query[0] = kMax;
    query[4] = kMax;
    auto overflow = query;
    overflow[4] = -kMax;
    std::vector<float> finite(kDim);
    finite[0] = 0.5F;
    FakeDenseAccessor accessor(kDim, {overflow, finite, std::vector<float>(kDim), overflow});
    ASSERT_TRUE(std::isnan(InnerProductNeon(query.data(), overflow.data(), kDim)));
    FlatIndex index(kDim, MetricType::kInnerProduct, &accessor);
    AddAll(index, 4);
    const auto hits = index.Search(query, 4, {}, RowFilter::AllowAll(4));
    ASSERT_EQ(RowIds(hits), (std::vector<RowId>{1, 2, 0, 3}));
    EXPECT_EQ(hits[2].distance, std::numeric_limits<float>::infinity());
    EXPECT_EQ(hits[3].distance, std::numeric_limits<float>::infinity());
    EXPECT_EQ(RowIds(index.Search(query, 2, {}, RowFilter::AllowAll(4))), (std::vector<RowId>{1, 2}));
}

TEST(FlatIndexTest, ConcurrentSearchAndAdd) {
    constexpr RowId kInitial = 100;
    constexpr RowId kAdded = 1000;
    constexpr uint32_t kDim = 8;
    std::vector<std::vector<float>> rows;
    rows.reserve(kInitial + kAdded);
    for (RowId id = 0; id < kInitial + kAdded; ++id) {
        std::vector<float> row(kDim);
        for (uint32_t d = 0; d < kDim; ++d) {
            row[d] = static_cast<float>((id * 31 + d * 7) % 101);
        }
        rows.push_back(std::move(row));
    }
    FakeDenseAccessor accessor(kDim, std::move(rows));
    FlatIndex index(kDim, MetricType::kL2, &accessor);
    AddAll(index, kInitial);

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&index, &failures, t] {
            const std::vector<float> query(kDim, static_cast<float>(t * 10));
            const RowFilter filter = RowFilter::AllowAll(kInitial + kAdded);
            for (int i = 0; i < 1000; ++i) {
                const auto hits = index.Search(query, 10, SearchParams{}, filter);
                if (hits.size() != 10) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    threads.emplace_back([&index] {
        for (RowId id = kInitial; id < kInitial + kAdded; ++id) {
            index.Add(id);
        }
    });
    for (std::thread &t : threads) {
        t.join();
    }

    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(index.Size(), static_cast<size_t>(kInitial + kAdded));
}

TEST(FlatIndexTest, Int8ReranksOnlyVisibleCandidates) {
    // 1 和 3 的量化码相同，精排后 3 的原向量更接近查询。
    FakeDenseAccessor data(2, {{0, 0}, {127, 0.375F}, {0, 0}, {127, 0}, {0, 0}, {127, 0.125F}, {0, 0}, {0, 0}});
    const std::array query{127.F, 0.F};
    ConcurrentBitmap deleted(8);
    deleted.Set(5);
    const RowFilter filter(8, &deleted, nullptr);
    for (auto kernel : kKernels) {
        FlatIndex index(2, MetricType::kL2, &data, kernel, true);
        for (RowId id : {7U, 5U, 3U, 1U}) {
            index.Add(id);
        }
        ExpectHits(index.Search(query, 1, {64, 1}, filter), {{1, 0.140625F}});
        data.ResetCounts();
        ExpectHits(index.Search(query, 1, {}, filter), {{3, 0.F}});
        for (RowId id = 0; id < data.size(); ++id) {
            EXPECT_EQ(data.get_count(id), id == 1 || id == 3 ? 1 : 0);
        }
        ExpectHits(index.Search(query, 2, {64, 1}, filter), {{3, 0.F}, {1, 0.140625F}});
        ExpectHits(index.Search(query, 3, {64, 10}, filter), {{3, 0.F}, {1, 0.140625F}, {7, 16129.F}});
    }
}

TEST(FlatIndexTest, Int8InnerProductUsesOriginalDistances) {
    FakeDenseAccessor data(2, {{0, 0}, {3.125F, -4}, {1, 0}, {-2, 3}});
    FlatIndex index(2, MetricType::kInnerProduct, &data, DistanceKernel::kNeon, true);
    AddAll(index, data.size());
    const auto all = RowFilter::AllowAll(data.size());
    ExpectHits(index.Search(std::array{1.F, -1.F}, 4, {}, all), {{1, -7.125F}, {2, -1}, {0, 0}, {3, 5}});
    ExpectHits(index.Search(std::array{0.F, 0.F}, 2, {}, all), {{0, 0}, {1, 0}});
}

} // namespace
} // namespace hector
