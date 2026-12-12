module;

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

export module hector.storage:byte_io;
import hector.common;

export namespace hector {

// 写入内存字符串。
class StringByteWriter final : public ByteWriter {
  public:
    absl::Status WriteBytes(std::span<const std::byte> data) override;
    const std::string &data() const;

  private:
    std::string data_;
};

// 从内存读取。不持有数据：调用方保证 data 在 reader 存活期间有效。
class StringByteReader final : public ByteReader {
  public:
    explicit StringByteReader(std::string_view data);

    absl::Status ReadBytes(std::span<std::byte> out) override;
    size_t remaining() const;

  private:
    std::string_view data_;
    size_t pos_ = 0;
};

} // namespace hector
