#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "fake_accessors.h"

import hector.common;
import hector.index;

namespace hector {
namespace {

using ::hector::testing::FakeDenseAccessor;
using ::hector::testing::FakeSparseAccessor;
using ::testing::HasSubstr;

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

TEST(IndexFactoryTest, UnimplementedKindsAreRejected) {
    const FakeDenseAccessor dense(4, {});
    const FakeSparseAccessor sparse({});

    const auto hnsw = MakeVectorIndex(DenseIndexConfig{4, MetricType::kL2, DenseIndexKind::kHnsw, {16, 200}, true}, &dense);
    EXPECT_EQ(hnsw.status().code(), absl::StatusCode::kUnimplemented);
    EXPECT_THAT(std::string(hnsw.status().message()), HasSubstr("c6"));

    const auto inverted = MakeSparseIndex(SparseIndexKind::kInverted, &sparse);
    EXPECT_EQ(inverted.status().code(), absl::StatusCode::kUnimplemented);
    EXPECT_THAT(std::string(inverted.status().message()), HasSubstr("c7"));

    const auto int8 = MakeVectorIndex(DenseIndexConfig{4, MetricType::kL2, DenseIndexKind::kFlat, {}, true}, &dense);
    EXPECT_EQ(int8.status().code(), absl::StatusCode::kUnimplemented);
    EXPECT_THAT(std::string(int8.status().message()), HasSubstr("c6"));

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
