#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

import hector.eval_io;

namespace hector {
namespace {

class VecsIoTest : public ::testing::Test {
  protected:
    const FloatMatrix floats{4, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}};
    const std::vector<std::vector<int32_t>> integers{{1, 2, 3, -4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
    const std::string path = std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()) + ".vecs";
    void TearDown() override { std::filesystem::remove(path); }
};

TEST_F(VecsIoTest, RoundTrip) {
    ASSERT_TRUE(WriteFvecs(path, floats).ok());
    auto read = ReadFvecs(path);
    ASSERT_TRUE(read.ok()) << read.status();
    EXPECT_EQ(read->dim, floats.dim);
    EXPECT_EQ(read->data, floats.data);
    ASSERT_TRUE(WriteIvecs(path, integers).ok());
    auto ids = ReadIvecs(path);
    ASSERT_TRUE(ids.ok()) << ids.status();
    EXPECT_EQ(*ids, integers);
}

TEST_F(VecsIoTest, ReadsPrefixRows) {
    ASSERT_TRUE(WriteFvecs(path, floats).ok());
    auto read = ReadFvecs(path, 2);
    ASSERT_TRUE(read.ok());
    EXPECT_EQ(read->rows(), 2U);
    EXPECT_EQ(read->data.back(), 8);
    ASSERT_TRUE(WriteIvecs(path, integers).ok());
    auto ids = ReadIvecs(path, 2);
    ASSERT_TRUE(ids.ok());
    ASSERT_EQ(ids->size(), 2U);
    EXPECT_EQ(ids->back(), integers[1]);
}

TEST_F(VecsIoTest, RejectsTruncatedFile) {
    ASSERT_TRUE(WriteFvecs(path, floats).ok());
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 3);
    EXPECT_TRUE(absl::IsDataLoss(ReadFvecs(path).status()));
    EXPECT_TRUE(absl::IsDataLoss(ReadIvecs(path, 1).status()));
}

TEST_F(VecsIoTest, RejectsInconsistentDim) {
    ASSERT_TRUE(WriteIvecs(path, integers).ok());
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        const int32_t wrong = 5;
        file.seekp(5 * sizeof(int32_t));
        file.write(reinterpret_cast<const char *>(&wrong), sizeof(wrong));
    }
    EXPECT_TRUE(absl::IsDataLoss(ReadIvecs(path).status()));
    EXPECT_TRUE(absl::IsNotFound(ReadFvecs(path + ".missing").status()));
}

} // namespace
} // namespace hector
