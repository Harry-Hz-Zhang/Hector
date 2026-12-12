module;

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>
#include <vector>

module hector.index;
import hector.common;

namespace hector {
namespace {

// 同 FlatIndex：NaN 不满足 HitLess 的严格弱序，按 +inf 处理，排在最后。
float SanitizeDistance(float d) { return std::isnan(d) ? std::numeric_limits<float>::infinity() : d; }

// 保留按 HitLess 最好的 k 条；堆顶是当前保留的最差一条。
class TopK {
  public:
    TopK(uint32_t k, size_t candidates) : k_(k) { heap_.reserve(std::min<size_t>(k, candidates)); }

    void Push(const Hit &hit) {
        if (heap_.size() < k_) {
            heap_.push_back(hit);
            std::push_heap(heap_.begin(), heap_.end(), HitLess);
        } else if (HitLess(hit, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), HitLess);
            heap_.back() = hit;
            std::push_heap(heap_.begin(), heap_.end(), HitLess);
        }
    }

    // 按 HitLess 升序返回。
    std::vector<Hit> Take() && {
        std::sort_heap(heap_.begin(), heap_.end(), HitLess);
        return std::move(heap_);
    }

  private:
    size_t k_;
    std::vector<Hit> heap_;
};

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

std::vector<Hit> FlatSparseIndex::Search(SparseVectorView query, uint32_t top_k, const RowFilter &filter) const {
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
