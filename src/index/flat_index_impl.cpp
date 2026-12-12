module;

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import hector.distance;
import :top_k;

namespace hector {
FlatIndex::FlatIndex(uint32_t dim, MetricType metric, const DenseVectorAccessor *accessor, DistanceKernel kernel)
    : dim_(dim), distance_(GetDistanceFn(metric, kernel)), accessor_(accessor) {}

Hit FlatIndex::Score(std::span<const float> query, RowId id) const {
    const std::span<const float> row = accessor_->Get(id);
    return Hit{id, SanitizeDistance(distance_(query.data(), row.data(), dim_))};
}

void FlatIndex::Add(RowId row_id) {
    std::unique_lock lock(mu_);
    row_ids_.push_back(row_id);
}

std::vector<Hit> FlatIndex::Search(std::span<const float> query, uint32_t top_k, const SearchParams & /*params*/, const RowFilter &filter) const {
    std::shared_lock lock(mu_);
    TopK top(top_k, row_ids_.size());
    for (const RowId id : row_ids_) {
        // 先判断可见性再读向量：被排除的行（含未发布的行）不访问访问器。
        if (filter.Allows(id)) {
            top.Push(Score(query, id));
        }
    }
    return std::move(top).Take();
}

size_t FlatIndex::Size() const {
    std::shared_lock lock(mu_);
    return row_ids_.size();
}

size_t FlatIndex::MemoryBytes() const {
    std::shared_lock lock(mu_);
    return row_ids_.capacity() * sizeof(RowId);
}

} // namespace hector
