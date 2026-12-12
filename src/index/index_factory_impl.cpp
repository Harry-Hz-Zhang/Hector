module;

#include <memory>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

module hector.index;
import hector.common;

namespace hector {

absl::StatusOr<std::unique_ptr<VectorIndex>> MakeVectorIndex(const DenseIndexConfig &config, const DenseVectorAccessor *accessor) {
    if (config.int8_quantization) {
        return absl::UnimplementedError("int8 quantization is not implemented yet (planned for c6)");
    }
    if (config.kind == DenseIndexKind::kHnsw) {
        return std::make_unique<HnswIndex>(config.dim, config.metric, config.hnsw, accessor);
    }
    return std::make_unique<FlatIndex>(config.dim, config.metric, accessor);
}

absl::StatusOr<std::unique_ptr<SparseIndex>> MakeSparseIndex(SparseIndexKind kind, const SparseVectorAccessor *accessor) {
    if (kind == SparseIndexKind::kInverted) {
        return absl::UnimplementedError("inverted sparse index is not implemented yet (planned for c7)");
    }
    return std::make_unique<FlatSparseIndex>(accessor);
}

} // namespace hector
