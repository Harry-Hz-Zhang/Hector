module;

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

module hector.eval_io;

namespace hector {
namespace {

// 两种格式每行都有一个 int32 维度，后面紧跟 dim 个四字节值。
// 直接读入最终容器，避免为百万行数据再分配一份完整临时缓冲。
template <class Allocate> absl::Status ReadRows(const std::string &path, size_t max_rows, Allocate allocate) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return absl::NotFoundError(path);
    }
    const auto length = static_cast<size_t>(file.tellg());
    file.seekg(0);
    int32_t dim = 0;
    if (!file.read(reinterpret_cast<char *>(&dim), sizeof(dim)) || dim <= 0) {
        return absl::DataLossError("invalid first dimension in " + path);
    }
    const size_t bytes = sizeof(int32_t) * dim;
    const size_t stride = sizeof(dim) + bytes;
    if (length % stride != 0) {
        return absl::DataLossError("truncated record in " + path);
    }
    const size_t n = std::min(max_rows, length / stride);
    auto row = allocate(n, dim);
    file.seekg(0);
    for (size_t i = 0; i < n; ++i) {
        int32_t width = 0;
        if (!file.read(reinterpret_cast<char *>(&width), sizeof(width)) || width != dim ||
            !file.read(reinterpret_cast<char *>(row(i)), static_cast<std::streamsize>(bytes))) {
            return absl::DataLossError("invalid record " + std::to_string(i) + " in " + path);
        }
    }
    return absl::OkStatus();
}

template <class Row> absl::Status WriteRows(const std::string &path, size_t n, int32_t dim, Row row) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return absl::NotFoundError(path);
    }
    for (size_t i = 0; i < n; ++i) {
        file.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
        file.write(reinterpret_cast<const char *>(row(i)), static_cast<std::streamsize>(sizeof(int32_t) * dim));
    }
    file.close();
    return file ? absl::OkStatus() : absl::DataLossError("write failed: " + path);
}

} // namespace

absl::StatusOr<FloatMatrix> ReadFvecs(const std::string &path, size_t max_rows) {
    FloatMatrix out;
    auto status = ReadRows(path, max_rows, [&](size_t rows, uint32_t dim) {
        out.dim = dim;
        out.data.resize(rows * dim);
        return [&](size_t i) { return out.data.data() + i * out.dim; };
    });
    if (!status.ok()) {
        return status;
    }
    return out;
}

absl::StatusOr<std::vector<std::vector<int32_t>>> ReadIvecs(const std::string &path, size_t max_rows) {
    std::vector<std::vector<int32_t>> out;
    auto status = ReadRows(path, max_rows, [&](size_t rows, uint32_t dim) {
        out.resize(rows, std::vector<int32_t>(dim));
        return [&](size_t i) { return out[i].data(); };
    });
    if (!status.ok()) {
        return status;
    }
    return out;
}

absl::Status WriteFvecs(const std::string &path, const FloatMatrix &matrix) {
    if (matrix.dim == 0 || matrix.data.size() % matrix.dim != 0) {
        return absl::InvalidArgumentError("invalid matrix dimensions");
    }
    return WriteRows(path, matrix.rows(), static_cast<int32_t>(matrix.dim), [&](size_t i) { return matrix.data.data() + i * matrix.dim; });
}

absl::Status WriteIvecs(const std::string &path, const std::vector<std::vector<int32_t>> &rows) {
    if (rows.empty() || rows.front().empty() ||
        std::any_of(rows.begin(), rows.end(), [&](const auto &row) { return row.size() != rows.front().size(); })) {
        return absl::InvalidArgumentError("invalid neighbor dimensions");
    }
    return WriteRows(path, rows.size(), static_cast<int32_t>(rows.front().size()), [&](size_t i) { return rows[i].data(); });
}

} // namespace hector
