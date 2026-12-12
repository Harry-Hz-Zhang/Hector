#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "fake_accessors.h"

import hector.common;
import hector.index;

namespace hector {
namespace {

using ::hector::testing::FakeSparseAccessor;

// 行 0={1:1.0}、行 1={2:1.0}、行 2={1:0.5,2:3.0}。
FakeSparseAccessor MakeThreeRows() {
    return FakeSparseAccessor({
        SparseVector{{1}, {1.0F}},
        SparseVector{{2}, {1.0F}},
        SparseVector{{1, 2}, {0.5F, 3.0F}},
    });
}

SparseVectorView View(const SparseVector &v) { return SparseVectorView{v.indices, v.values}; }

void AddAll(FlatSparseIndex &index, RowId n) {
    for (RowId id = 0; id < n; ++id) {
        index.Add(id);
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

TEST(FlatSparseIndexTest, ScoresOnlyOverlappingRows) {
    const FakeSparseAccessor accessor = MakeThreeRows();
    FlatSparseIndex index(&accessor);
    AddAll(index, 3);

    const SparseVector query{{1}, {2.0F}};
    const auto hits = index.Search(View(query), 5, RowFilter::AllowAll(3));
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].row_id, 0U);
    EXPECT_FLOAT_EQ(hits[0].distance, -2.0F);
    EXPECT_EQ(hits[1].row_id, 2U);
    EXPECT_FLOAT_EQ(hits[1].distance, -1.0F);
}

TEST(FlatSparseIndexTest, RespectsRowFilterAndTopK) {
    const FakeSparseAccessor accessor = MakeThreeRows();
    FlatSparseIndex index(&accessor);
    AddAll(index, 3);
    ConcurrentBitmap tombstones(16);
    tombstones.Set(0);
    const RowFilter filter(3, &tombstones, nullptr);

    const SparseVector query{{1}, {2.0F}};
    const auto hits = index.Search(View(query), 1, filter);
    ASSERT_EQ(hits.size(), 1U);
    EXPECT_EQ(hits[0].row_id, 2U);
    EXPECT_FLOAT_EQ(hits[0].distance, -1.0F);
    EXPECT_EQ(accessor.get_count(0), 0);
    EXPECT_EQ(RowIds(index.Search(View(query), 5, RowFilter::AllowAll(2))), (std::vector<RowId>{0}));
}

TEST(FlatSparseIndexTest, NoncontiguousRowsKeepOriginalIds) {
    const FakeSparseAccessor accessor(std::vector<SparseVector>(8, SparseVector{{1}, {1}}));
    FlatSparseIndex index(&accessor);
    const SparseVector query{{1}, {1}};
    EXPECT_TRUE(index.Search(View(query), 1, RowFilter::AllowAll(8)).empty());
    index.Add(7);
    index.Add(3);
    index.Add(1);
    EXPECT_EQ(index.Size(), 3U);
    ConcurrentBitmap tombstones(8);
    tombstones.Set(3);
    EXPECT_EQ(RowIds(index.Search(View(query), 3, RowFilter(8, &tombstones, nullptr))), (std::vector<RowId>{1, 7}));
}

TEST(FlatSparseIndexTest, NanScoreRanksLast) {
    // 同 FlatIndexTest.NanDistanceRanksLast：NaN 分数按 +inf 距离处理，排在最后。
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const FakeSparseAccessor accessor({
        SparseVector{{1}, {nan}},
        SparseVector{{1}, {1.0F}},
    });
    FlatSparseIndex index(&accessor);
    AddAll(index, 2);

    const SparseVector query{{1}, {1.0F}};
    const auto hits = index.Search(View(query), 5, RowFilter::AllowAll(2));
    ASSERT_EQ(RowIds(hits), (std::vector<RowId>{1, 0}));
    EXPECT_EQ(hits[1].distance, std::numeric_limits<float>::infinity());
}

} // namespace
} // namespace hector
