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

TEST(IndexFactoryTest, UnimplementedKindsAreRejected) {
    const FakeDenseAccessor dense(4, {});
    const FakeSparseAccessor sparse({});

    const auto hnsw = MakeVectorIndex(DenseIndexConfig{4, MetricType::kL2, DenseIndexKind::kHnsw, {}}, &dense);
    EXPECT_EQ(hnsw.status().code(), absl::StatusCode::kUnimplemented);
    EXPECT_THAT(std::string(hnsw.status().message()), HasSubstr("c2"));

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
