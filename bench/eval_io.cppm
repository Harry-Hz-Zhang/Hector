module;

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

export module hector.eval_io;

export namespace hector {

struct FloatMatrix {
    uint32_t dim = 0;
    std::vector<float> data;
    size_t rows() const { return dim == 0 ? 0 : data.size() / dim; }
};

absl::StatusOr<FloatMatrix> ReadFvecs(const std::string &path, size_t max_rows = SIZE_MAX);
absl::StatusOr<std::vector<std::vector<int32_t>>> ReadIvecs(const std::string &path, size_t max_rows = SIZE_MAX);
absl::Status WriteFvecs(const std::string &path, const FloatMatrix &matrix);
absl::Status WriteIvecs(const std::string &path, const std::vector<std::vector<int32_t>> &rows);

} // namespace hector
