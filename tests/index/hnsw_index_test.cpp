#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include "fake_accessors.h"

import hector.common;
import hector.distance;
import hector.index;

namespace hector {
namespace {

using testing::FakeDenseAccessor;

constexpr HnswConfig kConfig{16, 200, 42};
constexpr uint32_t kDim = 32;
constexpr RowId kRows = 5000;
constexpr RowId kQueries = 200;

std::vector<std::vector<float>> Clustered(RowId n, uint32_t dim = kDim) {
    std::mt19937 rng(42); // NOLINT(bugprone-random-generator-seed) 召回测试固定样本。
    std::normal_distribution<float> normal;
    std::vector<std::vector<float>> centers(16, std::vector<float>(dim));
    for (auto &center : centers) {
        for (auto &x : center) {
            x = normal(rng);
        }
    }
    std::vector<std::vector<float>> rows(n, std::vector<float>(dim));
    for (RowId id = 0; id < n; ++id) {
        const auto &center = centers[id % centers.size()];
        for (uint32_t d = 0; d < dim; ++d) {
            rows[id][d] = center[d] + 0.5F * normal(rng);
        }
    }
    return rows;
}

void AddRows(VectorIndex &index, RowId n) {
    for (RowId id = 0; id < n; ++id) {
        index.Add(id);
    }
}

TEST(HnswIndexTest, EmptyAndFirstRow) {
    FakeDenseAccessor data(2, {{1, 2}});
    HnswIndex graph(2, MetricType::kL2, kConfig, &data);
    const std::array query{1.F, 0.F};
    EXPECT_EQ(graph.Size(), 0U);
    EXPECT_EQ(graph.Stats().level0_reachable, 0U);
    EXPECT_TRUE(graph.Search(query, 10, {}, RowFilter::AllowAll(0)).empty());
    graph.Add(0);
    EXPECT_EQ(graph.Size(), 1U);
    const auto hits = graph.Search(query, 10, {}, RowFilter::AllowAll(1));
    ASSERT_EQ(hits.size(), 1U);
    EXPECT_EQ(hits.front().row_id, 0U);
    EXPECT_EQ(hits.front().distance, 4.F);
}

TEST(HnswIndexTest, NonContiguousIds) {
    FakeDenseAccessor data(1, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}});
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    graph.Add(1);
    graph.Add(3);
    graph.Add(7);
    EXPECT_EQ(graph.Size(), 3U);
    EXPECT_EQ(graph.Stats().nodes, 3U);
    const auto hits = graph.Search(std::array{0.F}, 8, {64}, RowFilter::AllowAll(8));
    ASSERT_EQ(hits.size(), 3U);
    EXPECT_EQ(hits[0].row_id, 1U);
    EXPECT_EQ(hits[1].row_id, 3U);
    EXPECT_EQ(hits[2].row_id, 7U);
}

TEST(HnswIndexTest, EqualDistanceNavigation) {
    FakeDenseAccessor data(2, {{5, 0}, {4, 3}, {0, 2}});
    HnswIndex graph(2, MetricType::kL2, kConfig, &data);
    const std::array query{0.F, 0.F};
    AddRows(graph, 2);
    const auto pair = graph.Search(query, 1, {1}, RowFilter::AllowAll(2));
    ASSERT_EQ(pair.size(), 1U);
    EXPECT_EQ(pair[0].row_id, 0U);
    EXPECT_EQ(pair[0].distance, 25.F);
    graph.Add(2);
    EXPECT_EQ(graph.Stats().nodes_per_level, (std::vector<size_t>{3}));
    const auto hits = graph.Search(query, 1, {1}, RowFilter::AllowAll(3));
    ASSERT_EQ(hits.size(), 1U);
    EXPECT_EQ(hits[0].row_id, 2U);
    EXPECT_EQ(hits[0].distance, 4.F);
}

TEST(HnswIndexTest, DegreeBoundsHold) {
    FakeDenseAccessor data(kDim, Clustered(kRows));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, kRows);
    const auto stats = graph.Stats();
    EXPECT_EQ(stats.nodes, kRows);
    ASSERT_GT(stats.nodes_per_level.size(), 1U);
    EXPECT_EQ(stats.nodes_per_level[0], kRows);
    ASSERT_EQ(stats.max_degree.size(), stats.nodes_per_level.size());
    ASSERT_EQ(stats.mean_degree.size(), stats.nodes_per_level.size());
    for (size_t layer = 0; layer < stats.max_degree.size(); ++layer) {
        SCOPED_TRACE(layer);
        EXPECT_LE(stats.max_degree[layer], layer == 0 ? 32U : 16U);
        EXPECT_LE(stats.mean_degree[layer], stats.max_degree[layer]);
        const auto n = stats.nodes_per_level[layer];
        EXPECT_GT(n, 0U);
        if (n > 1) {
            EXPECT_GT(stats.mean_degree[layer], 0.);
        }
    }
}

TEST(HnswIndexTest, LevelsIndependentOfInsertionOrder) {
    constexpr RowId kN = 2000;
    FakeDenseAccessor data(kDim, Clustered(kN));
    HnswIndex first(kDim, MetricType::kL2, kConfig, &data);
    HnswIndex reverse(kDim, MetricType::kL2, kConfig, &data);
    HnswIndex changed(kDim, MetricType::kL2, {16, 200, 43}, &data);
    AddRows(first, kN);
    AddRows(changed, kN);
    for (RowId i = 0; i < kN; ++i) {
        reverse.Add(kN - i - 1);
    }
    bool differs = false;
    for (RowId id = 0; id < kN; ++id) {
        EXPECT_EQ(first.LevelOf(id), reverse.LevelOf(id)) << id;
        differs |= first.LevelOf(id) != changed.LevelOf(id);
    }
    EXPECT_TRUE(differs);
}

TEST(HnswIndexTest, Level0MostlyReachable) {
    FakeDenseAccessor data(kDim, Clustered(kRows));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, kRows);
    const size_t reachable = graph.Stats().level0_reachable;
    EXPECT_GE(reachable, kRows * 99 / 100);
    EXPECT_LE(reachable, kRows);
}

TEST(HnswIndexTest, MemoryBytesExcludesRawVectors) {
    constexpr RowId kN = 2000;
    FakeDenseAccessor data(128, Clustered(kN, 128));
    HnswIndex graph(128, MetricType::kL2, kConfig, &data);
    AddRows(graph, kN);
    EXPECT_GE(graph.MemoryBytes(), sizeof(RowId) * 33 * kN);
    EXPECT_LT(graph.MemoryBytes(), sizeof(float) * 128 * kN);
}

void ExpectRecall(MetricType metric, const RowFilter &filter, double threshold) {
    SCOPED_TRACE(static_cast<int>(metric));
    // 最后 200 行只作查询，不加入索引。
    FakeDenseAccessor data(kDim, Clustered(kRows + kQueries));
    HnswIndex graph(kDim, metric, kConfig, &data);
    FlatIndex flat(kDim, metric, &data);
    AddRows(graph, kRows);
    AddRows(flat, kRows);
    size_t matches = 0;
    for (RowId i = 0; i < kQueries; ++i) {
        SCOPED_TRACE(i);
        const auto query = data.Get(kRows + i);
        const auto expected = flat.Search(query, 10, {}, filter);
        const auto hits = graph.Search(query, 10, {64}, filter);
        ASSERT_EQ(expected.size(), 10U);
        ASSERT_EQ(hits.size(), 10U);
        for (size_t j = 0; j < hits.size(); ++j) {
            const auto &hit = hits[j];
            EXPECT_TRUE(filter.Allows(hit.row_id));
            if (j > 0) {
                EXPECT_TRUE(HitLess(hits[j - 1], hit));
            }
            if (std::any_of(expected.begin(), expected.end(), [&](const Hit &ref) { return hit.row_id == ref.row_id; })) {
                ++matches;
            }
        }
    }
    EXPECT_GE(static_cast<double>(matches) / (10 * kQueries), threshold);
}

TEST(HnswIndexTest, RecallAtEf64AgainstFlat) {
    for (auto metric : {MetricType::kL2, MetricType::kInnerProduct}) {
        ExpectRecall(metric, RowFilter::AllowAll(kRows), 0.95);
    }
}

TEST(HnswIndexTest, EfBelowTopKUsesTopK) {
    FakeDenseAccessor data(kDim, Clustered(1000));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, data.size());
    const auto filter = RowFilter::AllowAll(data.size());
    EXPECT_EQ(graph.Search(data.Get(0), 20, {5}, filter).size(), 20U);
    EXPECT_EQ(graph.Search(data.Get(0), 10, {}, filter).size(), 10U);
}

TEST(HnswIndexTest, FilterCountsOnlyAllowedRows) {
    Bitmap even(kRows);
    for (RowId id = 0; id < kRows; id += 2) {
        even.Set(id);
    }
    for (auto metric : {MetricType::kL2, MetricType::kInnerProduct}) {
        ExpectRecall(metric, RowFilter(kRows, nullptr, &even), 0.9);
    }
}

TEST(HnswIndexTest, UnpublishedAndTombstonedRowsExcluded) {
    FakeDenseAccessor data(kDim, Clustered(100));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, data.size());
    ConcurrentBitmap tombstones(100);
    tombstones.Set(5);
    const auto hits = graph.Search(data.Get(5), 100, {}, RowFilter(60, &tombstones, nullptr));
    ASSERT_EQ(hits.size(), 59U);
    for (const auto &hit : hits) {
        EXPECT_LT(hit.row_id, 60U);
        EXPECT_NE(hit.row_id, 5U);
    }
}

TEST(HnswIndexTest, FilteredBridgeStillNavigates) {
    FakeDenseAccessor data(2, {{5, 0}, {4, 3}, {0, 2}});
    HnswIndex graph(2, MetricType::kL2, kConfig, &data);
    AddRows(graph, 3);
    Bitmap allowed(3);
    allowed.Set(2);
    const auto hits = graph.Search(std::array{0.F, 0.F}, 1, {1}, RowFilter(3, nullptr, &allowed));
    ASSERT_EQ(hits.size(), 1U);
    EXPECT_EQ(hits[0].row_id, 2U);
}

// 第一名读者在访问向量时等待第二名读者。若 Search 持独占锁，第一名读者会超时退出。
class OverlapProbe final : public DenseVectorAccessor {
  public:
    uint32_t dim() const override { return 1; }
    RowId size() const override { return 1; }
    std::span<const float> Get(RowId) const override {
        std::unique_lock lock(mu_);
        if (armed_) {
            if (++inside_ == 2) {
                overlapped_ = true;
                cv_.notify_all();
            } else {
                cv_.wait_for(lock, std::chrono::seconds(2), [&] { return overlapped_; });
            }
            --inside_;
            armed_ = false;
        }
        return row_;
    }

    void Arm() { armed_ = true; }
    bool Overlapped() const { return overlapped_; }

  private:
    const std::array<float, 1> row_{};
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    mutable int inside_ = 0;
    mutable bool armed_ = false;
    mutable bool overlapped_ = false;
};

TEST(HnswIndexTest, ConcurrentReadersOverlap) {
    OverlapProbe data;
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    graph.Add(0);
    data.Arm();
    auto query = [&] {
        const auto hits = graph.Search(std::array{0.F}, 1, {}, RowFilter::AllowAll(1));
        EXPECT_EQ(hits.size(), 1U);
    };
    std::thread first(query);
    std::thread second(query);
    first.join();
    second.join();
    EXPECT_TRUE(data.Overlapped());
}

TEST(HnswIndexTest, ConcurrentSearchAndAdd) {
    constexpr RowId kInitial = 64;
    constexpr RowId kBatch = 32;
    constexpr RowId kRounds = 16;
    constexpr RowId kN = kInitial + kRounds * kBatch;
    FakeDenseAccessor data(kDim, Clustered(kN));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, kInitial);
    std::atomic<RowId> published{kInitial};
    std::barrier start(5);
    std::vector<std::thread> readers;
    readers.reserve(4);
    for (RowId t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            for (RowId round = 0; round < kRounds; ++round) {
                start.arrive_and_wait();
                for (RowId i = 0; i < kBatch; ++i) {
                    const auto limit = published.load(std::memory_order_acquire);
                    const auto hits = graph.Search(data.Get((limit + i + t) % kN), 10, {}, RowFilter::AllowAll(limit));
                    EXPECT_EQ(hits.size(), 10U);
                    EXPECT_TRUE(std::is_sorted(hits.begin(), hits.end(), HitLess));
                    for (const Hit &hit : hits) {
                        EXPECT_LT(hit.row_id, limit);
                    }
                }
            }
        });
    }
    for (RowId id = kInitial; id < kN; ++id) {
        if ((id - kInitial) % kBatch == 0) {
            start.arrive_and_wait();
        }
        graph.Add(id);
        published.store(id + 1, std::memory_order_release);
    }
    for (auto &reader : readers) {
        reader.join();
    }
    EXPECT_EQ(graph.Size(), kN);
}

TEST(HnswIndexTest, NanDistanceRanksLast) {
    constexpr float kMax = std::numeric_limits<float>::max();
    std::vector<float> query(16);
    query[0] = query[4] = kMax;
    auto overflow = query;
    overflow[4] = -kMax;
    FakeDenseAccessor data(16, {overflow, std::vector<float>(16)});
    HnswIndex graph(16, MetricType::kInnerProduct, kConfig, &data);
    AddRows(graph, 2);
    const auto hits = graph.Search(query, 2, {}, RowFilter::AllowAll(2));
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].row_id, 1U);
    EXPECT_EQ(hits[1].row_id, 0U);
    EXPECT_EQ(hits[1].distance, std::numeric_limits<float>::infinity());
}

TEST(HnswIndexTest, VisitedEpochWrapsAcrossGraphs) {
    FakeDenseAccessor data(1, {{1}, {2}});
    HnswIndex first(1, MetricType::kL2, kConfig, &data);
    HnswIndex second(1, MetricType::kL2, kConfig, &data);
    AddRows(first, 2);
    AddRows(second, 2);
    for (uint32_t i = 0; i <= (1U << 16U); ++i) {
        const auto &graph = i % 2 == 0 ? first : second;
        const auto hits = graph.Search(std::array{2.F}, 1, {1}, RowFilter::AllowAll(2));
        ASSERT_EQ(hits.size(), 1U) << i;
        ASSERT_EQ(hits[0].row_id, 1U) << i;
    }
}

// 建图线程第一次取向量时暂停，让读者在图尚未连通时发起查询。
class BuildProbe final : public DenseVectorAccessor {
  public:
    uint32_t dim() const override { return 1; }
    RowId size() const override { return rows_.size(); }
    std::span<const float> Get(RowId id) const override {
        if (!paused_.exchange(true)) {
            entered.set_value();
            resume.get_future().wait();
        }
        return {&rows_[id], 1};
    }
    mutable std::promise<void> entered;
    mutable std::promise<void> resume;

  private:
    mutable std::atomic<bool> paused_{false};
    const std::array<float, 4> rows_{0, 1, 2, 3};
};

TEST(HnswIndexTest, ConcurrentBatchPublishesWholeGraph) {
    BuildProbe data;
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    auto build = std::async(std::launch::async, [&] { graph.Build(std::array<RowId, 4>{0, 1, 2, 3}, 2); });
    const auto state = data.entered.get_future().wait_for(std::chrono::seconds(5));
    if (state != std::future_status::ready) {
        data.resume.set_value();
        FAIL() << "builder did not reach accessor";
    }
    std::promise<void> started;
    auto read = std::async(std::launch::async, [&] {
        started.set_value();
        return graph.Search(std::array{0.F}, 4, {}, RowFilter::AllowAll(4));
    });
    started.get_future().wait();
    EXPECT_EQ(read.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    data.resume.set_value();
    build.get();
    EXPECT_EQ(read.get().size(), 4U);
}

TEST(HnswIndexTest, BatchPreservesRowIds) {
    FakeDenseAccessor data(1, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}});
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    graph.Build({}, 4);
    EXPECT_EQ(graph.Size(), 0U);
    graph.Build(std::array<RowId, 3>{7, 1, 3}, 8);
    graph.Add(8);
    EXPECT_EQ(graph.Size(), 4U);
    ConcurrentBitmap tombstones(9);
    tombstones.Set(3);
    const auto hits = graph.Search(data.Get(0), 9, {}, RowFilter(8, &tombstones, nullptr));
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].row_id, 1U);
    EXPECT_EQ(hits[1].row_id, 7U);
    HnswIndex single(1, MetricType::kL2, kConfig, &data);
    single.Build(std::array<RowId, 1>{6}, 8);
    EXPECT_EQ(single.Stats().level0_reachable, 1U);
}

TEST(HnswIndexTest, SingleWorkerMatchesOnlineOrder) {
    FakeDenseAccessor data(kDim, Clustered(360));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    HnswIndex online(kDim, MetricType::kL2, kConfig, &data);
    std::vector<RowId> ids;
    for (RowId i = 0; i < 320; ++i) {
        ids.push_back(319 - i);
        online.Add(ids.back());
    }
    graph.Build(ids, 1);
    EXPECT_EQ(graph.Stats().mean_degree, online.Stats().mean_degree);
    for (RowId i = 320; i < data.size(); ++i) {
        const auto filter = RowFilter::AllowAll(320);
        const auto actual = graph.Search(data.Get(i), 10, {10}, filter);
        const auto expected = online.Search(data.Get(i), 10, {10}, filter);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t r = 0; r < expected.size(); ++r) {
            EXPECT_EQ(actual[r].row_id, expected[r].row_id);
        }
    }
}

TEST(HnswIndexTest, ConcurrentBatchRecallAndDegree) {
    constexpr RowId n = 1800;
    FakeDenseAccessor data(kDim, Clustered(n + 100));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data);
    FlatIndex flat(kDim, MetricType::kL2, &data);
    std::vector<RowId> ids(n);
    std::iota(ids.begin(), ids.end(), 0U);
    graph.Build(ids, 4);
    AddRows(flat, n);
    auto stats = graph.Stats();
    ASSERT_EQ(stats.nodes, n);
    EXPECT_GE(stats.level0_reachable, n * 99 / 100);
    for (size_t level = 0; level < stats.max_degree.size(); ++level) {
        EXPECT_LE(stats.max_degree[level], level == 0 ? 32U : 16U);
    }
    size_t matched = 0;
    for (RowId i = n; i < data.size(); ++i) {
        const auto filter = RowFilter::AllowAll(n);
        const auto hits = graph.Search(data.Get(i), 10, {64}, filter);
        const auto truth = flat.Search(data.Get(i), 10, {}, filter);
        ASSERT_EQ(hits.size(), 10U);
        for (const auto &hit : hits) {
            matched += std::any_of(truth.begin(), truth.end(), [&](const Hit &row) { return row.row_id == hit.row_id; });
        }
    }
    EXPECT_GE(matched, 950U);
}

TEST(HnswIndexTest, SelectiveFilterScoresOnlyVisibleIndexedRows) {
    FakeDenseAccessor data(1, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}});
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    graph.Build(std::array<RowId, 5>{0, 2, 3, 4, 7}, 1);
    Bitmap allow(8);
    for (RowId id : {1U, 2U, 3U, 4U, 7U}) {
        allow.Set(id);
    }
    ConcurrentBitmap deleted(8);
    deleted.Set(3);
    data.ResetCounts();
    const auto hits = graph.Search(std::array{3.F}, 5, {}, RowFilter(7, &deleted, &allow));
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].row_id, 2U);
    EXPECT_EQ(hits[1].row_id, 4U);
    for (RowId id = 0; id < 8; ++id) {
        EXPECT_EQ(data.get_count(id), id == 2 || id == 4 ? 1 : 0);
    }
}

TEST(HnswIndexTest, RebuildCountsOnlyRemainingTombstones) {
    FakeDenseAccessor data(1, {{0}, {1}, {2}, {3}, {4}, {5}});
    HnswIndex graph(1, MetricType::kL2, kConfig, &data);
    AddRows(graph, 6);
    ConcurrentBitmap deleted(6);
    deleted.Set(1);
    deleted.Set(2);
    EXPECT_EQ(graph.DeletedNodes(deleted), 2U);
    auto prefix = graph.RebuildLive(4, deleted, 1);
    ASSERT_EQ(prefix->Size(), 2U);
    auto published = prefix->Search(data.Get(5), 6, {}, RowFilter::AllowAll(6));
    ASSERT_EQ(published.size(), 2U);
    EXPECT_EQ(published[0].row_id, 3U);
    EXPECT_EQ(published[1].row_id, 0U);
    auto resumed = prefix->RebuildLive(4, deleted, 1);
    resumed->Add(4);
    resumed->Add(5);
    EXPECT_EQ(resumed->Size(), 4U);
    EXPECT_EQ(resumed->Search(data.Get(5), 1, {}, RowFilter::AllowAll(6)).at(0).row_id, 5U);
    auto next = graph.RebuildLive(6, deleted, 2);
    EXPECT_EQ(next->Size(), 4U);
    EXPECT_EQ(graph.Size(), 6U);
    EXPECT_EQ(next->DeletedNodes(deleted), 0U);
    for (RowId id : {0U, 3U, 4U, 5U}) {
        EXPECT_EQ(next->LevelOf(id), graph.LevelOf(id));
    }
    auto hits = next->Search(data.Get(4), 6, {}, RowFilter::AllowAll(6));
    ASSERT_EQ(hits.size(), 4U);
    EXPECT_EQ(hits[0].row_id, 4U);
    EXPECT_EQ(graph.Search(data.Get(1), 6, {}, RowFilter::AllowAll(6)).size(), 6U);
    deleted.Set(4);
    EXPECT_EQ(next->DeletedNodes(deleted), 1U);
    EXPECT_EQ(graph.DeletedNodes(deleted), 3U);
    deleted.Set(0);
    deleted.Set(3);
    deleted.Set(5);
    EXPECT_EQ(next->RebuildLive(6, deleted, 2)->Size(), 0U);
}

TEST(HnswIndexTest, Int8GraphRetainsFloatTopologyAndReranks) {
    FakeDenseAccessor data(kDim, Clustered(257));
    HnswIndex graph(kDim, MetricType::kL2, kConfig, &data, DistanceKernel::kNeon, true);
    HnswIndex original(kDim, MetricType::kL2, kConfig, &data);
    AddRows(graph, 256);
    AddRows(original, 256);
    const auto stats = original.Stats();
    const auto actual = graph.Stats();
    EXPECT_EQ(actual.nodes_per_level, stats.nodes_per_level);
    EXPECT_EQ(actual.mean_degree, stats.mean_degree);
    EXPECT_EQ(actual.max_degree, stats.max_degree);
    EXPECT_EQ(actual.level0_reachable, stats.level0_reachable);
    EXPECT_GE(graph.MemoryBytes(), original.MemoryBytes() + 256 * (kDim + sizeof(Int8Params)));

    const auto query = data.Get(256);
    data.ResetCounts();
    const auto hits = graph.Search(query, 5, {4, 16}, RowFilter::AllowAll(256));
    ASSERT_EQ(hits.size(), 5U);
    int reads = 0;
    for (RowId id = 0; id < 256; ++id) {
        reads += data.get_count(id);
    }
    EXPECT_EQ(reads, 16);
    EXPECT_TRUE(std::is_sorted(hits.begin(), hits.end(), HitLess));
    for (const auto &hit : hits) {
        EXPECT_EQ(hit.distance, L2SquaredNeon(query.data(), data.Get(hit.row_id).data(), kDim));
    }
}

TEST(HnswIndexTest, Int8CodesSurviveNonContiguousBatchAndLiveRebuild) {
    FakeDenseAccessor data(2, {{0, 0}, {127, 0.375F}, {0, 0}, {127, 0}, {0, 0}, {0, 0}, {0, 0}, {127, 5}, {127, -3}});
    HnswIndex graph(2, MetricType::kL2, kConfig, &data, DistanceKernel::kScalar, true);
    graph.Build(std::array<RowId, 3>{1, 3, 7}, 2);
    graph.Add(8);
    ConcurrentBitmap deleted(9);
    deleted.Set(7);
    auto rebuilt = graph.RebuildLive(9, deleted, 2);
    ASSERT_EQ(rebuilt->Size(), 3U);
    const std::array query{127.F, 0.F};
    const RowFilter live(9, &deleted, nullptr);
    for (const auto *index : {&graph, rebuilt.get()}) {
        const auto single = index->Search(query, 1, {64, 1}, live);
        ASSERT_EQ(single.size(), 1U);
        EXPECT_EQ(single[0].row_id, 1U);
        EXPECT_EQ(single[0].distance, 0.140625F);
        data.ResetCounts();
        const auto automatic = index->Search(query, 1, {}, live);
        ASSERT_EQ(automatic.size(), 1U);
        EXPECT_EQ(automatic[0].row_id, 3U);
        EXPECT_EQ(automatic[0].distance, 0.F);
        EXPECT_EQ(data.get_count(1), 1);
        EXPECT_EQ(data.get_count(3), 1);
        EXPECT_EQ(data.get_count(7), 0);
        EXPECT_EQ(data.get_count(8), 0);
    }
}

} // namespace
} // namespace hector
