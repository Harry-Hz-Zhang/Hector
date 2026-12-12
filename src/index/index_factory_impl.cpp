module;

#include <memory>

#include "absl/status/statusor.h"

module hector.index;
import hector.common;
import hector.distance;

namespace hector {

absl::StatusOr<std::unique_ptr<VectorIndex>> MakeVectorIndex(const DenseIndexConfig &config, const DenseVectorAccessor *accessor) {
    if (config.kind == DenseIndexKind::kHnsw) {
        return std::make_unique<HnswIndex>(config.dim, config.metric, config.hnsw, accessor, DistanceKernel::kNeon, config.int8_quantization);
    }
    return std::make_unique<FlatIndex>(config.dim, config.metric, accessor, DistanceKernel::kNeon, config.int8_quantization);
}

absl::StatusOr<std::unique_ptr<SparseIndex>> MakeSparseIndex(SparseIndexKind kind, const SparseVectorAccessor *accessor) {
    if (kind == SparseIndexKind::kInverted) {
        return std::make_unique<InvertedIndex>(accessor);
    }
    return std::make_unique<FlatSparseIndex>(accessor);
}

} // namespace hector
