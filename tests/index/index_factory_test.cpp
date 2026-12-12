#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status.h"
#include "fake_accessors.h"

import hector.common;
import hector.index;

namespace hector {
namespace {

using ::hector::testing::FakeDenseAccessor;
using ::hector::testing::FakeSparseAccessor;

TEST(IndexFactoryTest, CreatesHnswAndSearches) {
    const FakeDenseAccessor dense(2, {{0, 0}, {2, 0}, {3, 0}});
    auto index = MakeVectorIndex(DenseIndexConfig{2, MetricType::kL2, DenseIndexKind::kHnsw, {16, 200}}, &dense);
    ASSERT_TRUE(index.ok()) << index.status();
    ASSERT_NE(dynamic_cast<HnswIndex *>(index->get()), nullptr);
    for (RowId i = 0; i < dense.size(); ++i) {
        (*index)->Add(i);
    }
    EXPECT_EQ((*index)->Size(), 3U);
    const auto hits = (*index)->Search(dense.Get(1), 2, {}, RowFilter::AllowAll(dense.size()));
    ASSERT_EQ(hits.size(), 2U);
    EXPECT_EQ(hits[0].row_id, 1U);
    EXPECT_EQ(hits[1].row_id, 2U);
    EXPECT_FLOAT_EQ(hits[1].distance, 1.0F);
}

TEST(IndexFactoryTest, BuildsQuantizedAndInvertedIndexes) {
    const FakeDenseAccessor dense(2, {{1, 0}, {2, 0}});
    for (const auto kind : {DenseIndexKind::kFlat, DenseIndexKind::kHnsw}) {
        auto index = MakeVectorIndex(DenseIndexConfig{2, MetricType::kL2, kind, {16, 200}, true}, &dense);
        ASSERT_TRUE(index.ok()) << index.status();
        (*index)->Add(0);
        (*index)->Add(1);
        const auto hits = (*index)->Search(dense.Get(1), 1, {}, RowFilter::AllowAll(2));
        ASSERT_EQ(hits.size(), 1U);
        EXPECT_EQ(hits[0].row_id, 1U);
    }
    const FakeSparseAccessor sparse({SparseVector{{1}, {2}}});
    const auto inverted = MakeSparseIndex(SparseIndexKind::kInverted, &sparse);
    ASSERT_TRUE(inverted.ok()) << inverted.status();
    ASSERT_NE(dynamic_cast<InvertedIndex *>(inverted->get()), nullptr);
    (*inverted)->Add(0);
    const auto hits = (*inverted)->Search(sparse.Get(0), 1, RowFilter::AllowAll(1));
    ASSERT_EQ(hits.size(), 1U);
    EXPECT_EQ(hits[0].distance, -4);
}

TEST(IndexFactoryTest, EmptyFlatIndexesUseLittleMemory) {
    const FakeDenseAccessor dense(4, {});
    const FakeSparseAccessor sparse({});
    const auto flat = MakeVectorIndex(DenseIndexConfig{4, MetricType::kCosine, DenseIndexKind::kFlat, {}}, &dense);
    ASSERT_TRUE(flat.ok()) << flat.status();
    ASSERT_NE(*flat, nullptr);
    EXPECT_LT((*flat)->MemoryBytes(), 1024U);

    const auto flat_sparse = MakeSparseIndex(SparseIndexKind::kFlat, &sparse);
    ASSERT_TRUE(flat_sparse.ok()) << flat_sparse.status();
    ASSERT_NE(*flat_sparse, nullptr);
    EXPECT_LT((*flat_sparse)->MemoryBytes(), 1024U);
}

} // namespace
} // namespace hector
