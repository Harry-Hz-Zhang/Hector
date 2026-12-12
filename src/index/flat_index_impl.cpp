module;

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import hector.distance;

namespace hector {
namespace {

// 有限向量的距离也可能溢出成 NaN（例如 inf + (-inf)）。NaN 不满足 HitLess
// 的严格弱序，交给堆或排序是未定义行为，因此按 +inf 处理，排在最后。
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

} // namespace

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
