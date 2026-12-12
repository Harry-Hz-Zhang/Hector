#include <gtest/gtest.h>

#include <algorithm>
#include <barrier>
#include <cstdint>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "fake_accessors.h"

import hector.common;
import hector.index;

namespace hector {
namespace {

using ::hector::testing::FakeSparseAccessor;

SparseVectorView View(const SparseVector &v) { return {v.indices, v.values}; }

void ExpectHits(const std::vector<Hit> &actual, const std::vector<Hit> &expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(actual[i].row_id, expected[i].row_id);
        EXPECT_EQ(actual[i].distance, expected[i].distance);
    }
}

TEST(InvertedIndexTest, NoncontiguousRowsRespectVisibilityAndTies) {
    const FakeSparseAccessor accessor(std::vector<SparseVector>(10, SparseVector{{7}, {2}}));
    InvertedIndex index(&accessor);
    const SparseVector query{{7}, {1}};
    EXPECT_TRUE(index.Search(View(query), 5, RowFilter::AllowAll(10)).empty());
    for (RowId id : {9U, 2U, 4U, 7U, 1U, 5U}) {
        index.Add(id);
    }
    EXPECT_EQ(index.Size(), 6U);
    EXPECT_GE(index.MemoryBytes(), 6U * (sizeof(RowId) + sizeof(float)));
    Bitmap allow(10);
    for (RowId id : {0U, 1U, 4U, 5U, 7U, 9U}) {
        allow.Set(id);
    }
    ConcurrentBitmap tombstones(10);
    tombstones.Set(4);
    const RowFilter filter(9, &tombstones, &allow);
    for (auto algorithm : {SparseAlgorithm::kAuto, SparseAlgorithm::kWand, SparseAlgorithm::kTermAtATime}) {
        ExpectHits(index.Search(View(query), 10, filter, algorithm), {{1, -2}, {5, -2}, {7, -2}});
        ExpectHits(index.Search(View(query), 2, filter, algorithm), {{1, -2}, {5, -2}});
    }
    EXPECT_EQ(accessor.get_count(1), 1);
    EXPECT_EQ(accessor.get_count(0), 0);
}

TEST(InvertedIndexTest, SignedBoundsIncludeZeroAndNegativeWeights) {
    // 行 0 先抬高阈值。行 2 不含第二个词，其贡献为零。行 3 的负权重与负查询相乘得正分。
    const FakeSparseAccessor accessor({
        {{1}, {5}},
        {{2}, {-20}},
        {{3}, {6}},
        {{4}, {-7}},
        {{1, 2}, {1, -1}},
        {{5}, {42}},
        {{1}, {-3}},
    });
    InvertedIndex index(&accessor);
    for (RowId id = 0; id < accessor.size(); ++id) {
        index.Add(id);
    }
    const SparseVector query{{1, 2, 3, 4, 6}, {1, 1, 1, -1, 1}};
    const auto filter = RowFilter::AllowAll(accessor.size());
    for (auto algorithm : {SparseAlgorithm::kWand, SparseAlgorithm::kTermAtATime}) {
        ExpectHits(index.Search(View(query), 1, filter, algorithm), {{3, -7}});
        ExpectHits(index.Search(View(query), 2, filter, algorithm), {{3, -7}, {2, -6}});
        ExpectHits(index.Search(View(query), 10, filter, algorithm), {{3, -7}, {2, -6}, {0, -5}, {4, 0}, {6, 3}, {1, 20}});
        EXPECT_TRUE(index.Search(View(SparseVector{{99}, {1}}), 1, filter, algorithm).empty());
    }
}

TEST(InvertedIndexTest, AccumulatesInTermOrderUsingDouble) {
    const FakeSparseAccessor accessor({
        {{1, 2, 3}, {16777216, 1, -16777216}},
        {{2}, {0.5F}},
        {{1, 2, 3}, {1e30F, 1, -1e30F}},
    });
    InvertedIndex index(&accessor);
    index.Add(0);
    index.Add(1);
    index.Add(2);
    const SparseVector query{{1, 2, 3}, {1, 1, 1}};
    for (auto algorithm : {SparseAlgorithm::kWand, SparseAlgorithm::kTermAtATime}) {
        ExpectHits(index.Search(View(query), 3, RowFilter::AllowAll(3), algorithm), {{0, -1}, {1, -0.5F}, {2, 0}});
    }
}

TEST(InvertedIndexTest, MatchesFlatOnShuffledSignedRows) {
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 固定对照样本。
    auto generate = [&] {
        SparseVector row;
        for (uint32_t term = 0; term < 64; ++term) {
            if (rng() % 8 == 0) {
                row.indices.push_back(term);
                row.values.push_back(static_cast<float>(rng() % 8) - 4.0F);
            }
        }
        return row;
    };
    std::vector<SparseVector> rows(300);
    std::generate(rows.begin(), rows.end(), generate);
    const FakeSparseAccessor accessor(std::move(rows));
    InvertedIndex inverted(&accessor);
    FlatSparseIndex flat(&accessor);
    std::vector<RowId> ids(accessor.size());
    std::iota(ids.begin(), ids.end(), 0U);
    std::shuffle(ids.begin(), ids.end(), rng);
    Bitmap allow(accessor.size());
    for (auto id : ids) {
        flat.Add(id);
        inverted.Add(id);
        if (id % 3 != 0) {
            allow.Set(id);
        }
    }
    const RowFilter filter(261, nullptr, &allow);
    for (int i = 0; i < 32; ++i) {
        const auto query = generate();
        for (auto k : {1U, 7U, 100U}) {
            const auto expected = flat.Search(View(query), k, filter);
            ExpectHits(inverted.Search(View(query), k, filter, SparseAlgorithm::kTermAtATime), expected);
            ExpectHits(inverted.Search(View(query), k, filter, SparseAlgorithm::kWand), expected);
        }
    }
}

TEST(InvertedIndexTest, ConcurrentSearchAndAdd) {
    constexpr RowId kRows = 128;
    std::vector<SparseVector> rows;
    rows.reserve(kRows);
    for (RowId id = 0; id < kRows; ++id) {
        rows.push_back({{1}, {static_cast<float>(id)}});
    }
    const FakeSparseAccessor accessor(std::move(rows));
    InvertedIndex index(&accessor);
    index.Add(0);
    const SparseVector query{{1}, {1}};
    std::barrier start(3);
    auto read = [&](SparseAlgorithm algorithm) {
        for (RowId id = 1; id < kRows; ++id) {
            start.arrive_and_wait();
            ExpectHits(index.Search(View(query), 1, RowFilter::AllowAll(id), algorithm), {{id - 1, -static_cast<float>(id - 1)}});
        }
    };
    std::thread taat(read, SparseAlgorithm::kTermAtATime);
    std::thread wand(read, SparseAlgorithm::kWand);
    for (RowId id = 1; id < kRows; ++id) {
        start.arrive_and_wait();
        index.Add(id);
    }
    taat.join();
    wand.join();
    EXPECT_EQ(index.Size(), kRows);
}

} // namespace
} // namespace hector
