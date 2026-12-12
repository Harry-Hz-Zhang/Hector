module;

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import hector.distance;
import :top_k;
import :int8;

namespace hector {
FlatIndex::FlatIndex(uint32_t dim, MetricType metric, const DenseVectorAccessor *accessor, DistanceKernel kernel, bool int8_quantization)
    : dim_(dim), distance_(GetDistanceFn(metric, kernel)), accessor_(accessor),
      codes_(int8_quantization ? std::make_unique<Int8Codes>(dim, metric, kernel) : nullptr) {}

FlatIndex::~FlatIndex() = default;

Hit FlatIndex::Score(std::span<const float> query, RowId id) const {
    const std::span<const float> row = accessor_->Get(id);
    return Hit{id, SanitizeDistance(distance_(query.data(), row.data(), dim_))};
}

void FlatIndex::Add(RowId row_id) {
    std::unique_lock lock(mu_);
    if (codes_) {
        codes_->Add(row_id, accessor_->Get(row_id));
    }
    row_ids_.push_back(row_id);
}

std::vector<Hit> FlatIndex::Search(std::span<const float> query, uint32_t top_k, const SearchParams &params, const RowFilter &filter) const {
    std::shared_lock lock(mu_);
    const auto scan = [&](uint32_t limit, const auto &score) {
        TopK top(limit, row_ids_.size());
        for (RowId id : row_ids_) {
            if (filter.Allows(id)) {
                top.Push(score(id));
            }
        }
        return std::move(top).Take();
    };
    const auto exact = [&](RowId id) { return Score(query, id); };
    if (!codes_) {
        return scan(top_k, exact);
    }
    return Rerank(scan(RerankCount(top_k, params.rerank_candidates), codes_->Scorer(query)), top_k, exact);
}

size_t FlatIndex::Size() const {
    std::shared_lock lock(mu_);
    return row_ids_.size();
}

size_t FlatIndex::MemoryBytes() const {
    std::shared_lock lock(mu_);
    return row_ids_.capacity() * sizeof(RowId) + (codes_ ? codes_->MemoryBytes() : 0);
}

} // namespace hector
