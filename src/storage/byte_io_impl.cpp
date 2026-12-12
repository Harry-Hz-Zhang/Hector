module;

#include "absl/status/status.h"
#include <cstring>
#include <span>
#include <string>
#include <string_view>

module hector.storage;
import hector.common;

namespace hector {
absl::Status StringByteWriter::WriteBytes(std::span<const std::byte> data) {
  data_.append(reinterpret_cast<const char*>(data.data()), data.size());
  return absl::OkStatus();
}

const std::string& StringByteWriter::data() const { return data_; }

StringByteReader::StringByteReader(std::string_view data) : data_(data) {}

absl::Status StringByteReader::ReadBytes(std::span<std::byte> out) {
  if (out.size() > remaining()) {
    return absl::OutOfRangeError("need " + std::to_string(out.size()) +
                                 " bytes, only " + std::to_string(remaining()) +
                                 " remaining");
  }
  if (!out.empty()) {
    std::memcpy(out.data(), data_.data() + pos_, out.size());
  }
  pos_ += out.size();
  return absl::OkStatus();
}

size_t StringByteReader::remaining() const { return data_.size() - pos_; }

}  // namespace hector
