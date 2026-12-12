module;

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import :top_k;

namespace hector {
namespace {

// 两个 indices 严格升序的稀疏向量做归并。没有共享位置时返回 nullopt，
// 否则返回内积。
std::optional<float> OverlapDot(SparseVectorView a, SparseVectorView b) {
    size_t i = 0;
    size_t j = 0;
    bool overlap = false;
    float dot = 0;
    while (i < a.indices.size() && j < b.indices.size()) {
        if (a.indices[i] < b.indices[j]) {
            ++i;
        } else if (b.indices[j] < a.indices[i]) {
            ++j;
        } else {
            overlap = true;
            dot += a.values[i] * b.values[j];
            ++i;
            ++j;
        }
    }
    if (!overlap) {
        return std::nullopt;
    }
    return dot;
}

} // namespace

FlatSparseIndex::FlatSparseIndex(const SparseVectorAccessor *accessor) : accessor_(accessor) {}

void FlatSparseIndex::Add(RowId row_id) {
    std::unique_lock lock(mu_);
    row_ids_.push_back(row_id);
}

std::vector<Hit> FlatSparseIndex::Search(SparseVectorView query, uint32_t top_k, const RowFilter &filter, SparseAlgorithm) const {
    std::shared_lock lock(mu_);
    TopK top(top_k, row_ids_.size());
    for (const RowId id : row_ids_) {
        // 先判断可见性再读向量：被排除的行（含未发布的行）不访问访问器。
        if (!filter.Allows(id)) {
            continue;
        }
        if (const std::optional<float> dot = OverlapDot(query, accessor_->Get(id)); dot.has_value()) {
            top.Push(Hit{id, SanitizeDistance(-*dot)});
        }
    }
    return std::move(top).Take();
}

size_t FlatSparseIndex::Size() const {
    std::shared_lock lock(mu_);
    return row_ids_.size();
}

size_t FlatSparseIndex::MemoryBytes() const {
    std::shared_lock lock(mu_);
    return row_ids_.capacity() * sizeof(RowId);
}

} // namespace hector
