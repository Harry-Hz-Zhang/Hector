module;

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

module hector.index:top_k;
import hector.common;

namespace hector {
// 有限向量的距离也可能溢出成 NaN（例如 inf + (-inf)）。NaN 不满足 HitLess
// 的严格弱序，交给堆或排序是未定义行为，因此按 +inf 处理，排在最后。
float SanitizeDistance(float d) { return std::isnan(d) ? std::numeric_limits<float>::infinity() : d; }

// 保留按 HitLess 最好的 k 条；堆顶是当前保留的最差一条。
class TopK {
  public:
    TopK(uint32_t k, size_t candidates) : k_(k) { heap_.reserve(std::min<size_t>(k, candidates)); }

    bool Admits(float distance) const { return heap_.size() < k_ || distance <= heap_.front().distance; }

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

} // namespace hector
