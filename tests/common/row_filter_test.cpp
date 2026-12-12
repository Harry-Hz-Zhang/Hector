#include <gtest/gtest.h>

#include <optional>
#include <vector>

import hector.common;

namespace hector {
namespace {

TEST(RowFilterTest, CombinesTombstoneAndAllow) {
    ConcurrentBitmap tombstones(16);
    tombstones.Set(1);
    Bitmap allow(4);
    allow.Set(1);
    allow.Set(2);

    RowFilter filter(4, &tombstones, &allow);
    EXPECT_EQ(filter.row_count(), 4U);
    EXPECT_FALSE(filter.Allows(0));
    EXPECT_FALSE(filter.Allows(1));
    EXPECT_TRUE(filter.Allows(2));
    EXPECT_FALSE(filter.Allows(3));
    EXPECT_FALSE(filter.Allows(4));
    EXPECT_EQ(filter.AllowedCountHint(), std::optional<size_t>(2));

    // 只有墓碑、没有 allow 时：未打墓碑且在 row_count 内的行都可见。
    RowFilter tombstone_only(4, &tombstones, nullptr);
    EXPECT_TRUE(tombstone_only.Allows(0));
    EXPECT_FALSE(tombstone_only.Allows(1));
    EXPECT_TRUE(tombstone_only.Allows(3));
    EXPECT_EQ(tombstone_only.AllowedCountHint(), std::nullopt);
}

TEST(RowFilterTest, AllowAllHasNoHint) {
    const RowFilter filter = RowFilter::AllowAll(3);
    EXPECT_EQ(filter.row_count(), 3U);
    EXPECT_TRUE(filter.Allows(0));
    EXPECT_TRUE(filter.Allows(1));
    EXPECT_TRUE(filter.Allows(2));
    EXPECT_FALSE(filter.Allows(3));
    EXPECT_EQ(filter.AllowedCountHint(), std::nullopt);
}

TEST(RowFilterTest, VisibleBelowStopsAtLimit) {
    Bitmap allow(130);
    for (RowId id : {0U, 63U, 64U, 90U, 129U}) {
        allow.Set(id);
    }
    ConcurrentBitmap deleted(130);
    deleted.Set(63);
    const RowFilter filter(90, &deleted, &allow);
    EXPECT_FALSE(filter.VisibleBelow(2));
    const auto rows = filter.VisibleBelow(3);
    ASSERT_TRUE(rows);
    EXPECT_EQ(*rows, (std::vector<RowId>{0, 64}));
    EXPECT_EQ(filter.AllowedCountHint(), 5U);
    EXPECT_FALSE(RowFilter::AllowAll(3).VisibleBelow(8));
    EXPECT_EQ(RowFilter(0, &deleted, &allow).VisibleBelow(3), std::vector<RowId>{});
}

} // namespace
} // namespace hector
