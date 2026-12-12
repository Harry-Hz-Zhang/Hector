module;

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

module hector.index:int8;
import hector.common;
import hector.distance;

namespace hector {

// 与邻接表一样用原行号寻址。写入由所属索引的写锁串行保护。
class Int8Codes {
  public:
    Int8Codes(uint32_t dim, MetricType metric, DistanceKernel kernel)
        : dim_(dim), metric_(metric), dot_(kernel == DistanceKernel::kScalar ? Int8DotScalar : Int8DotNeon) {}

    void Add(RowId id, std::span<const float> row) {
        if (id >= params_.size()) {
            params_.resize(static_cast<size_t>(id) + 1);
            codes_.resize(params_.size() * dim_);
        }
        params_[id] = QuantizeInt8(row, std::span(codes_).subspan(id * dim_, dim_));
    }

    size_t MemoryBytes() const { return codes_.capacity() + params_.capacity() * sizeof(Int8Params); }

    // 查询只量化一次，后续打分不读取原始列。
    auto Scorer(std::span<const float> query) const {
        std::vector<int8_t> code(dim_);
        const auto params = QuantizeInt8(query, code);
        return [this, code = std::move(code), params](RowId id) {
            const auto dot = dot_(code.data(), codes_.data() + id * dim_, dim_);
            return Hit{id, Int8Distance(metric_, params, params_[id], dot)};
        };
    }

  private:
    size_t dim_;
    MetricType metric_;
    decltype(&Int8DotNeon) dot_;
    std::vector<int8_t> codes_;
    std::vector<Int8Params> params_;
};

uint32_t RerankCount(uint32_t top_k, uint32_t requested) { return requested == 0 ? 2 * top_k : std::max(requested, top_k); }

template <class ScoreFn> std::vector<Hit> Rerank(std::vector<Hit> hits, uint32_t top_k, const ScoreFn &exact) {
    for (auto &hit : hits) {
        hit = exact(hit.row_id);
    }
    const auto keep = std::min<size_t>(hits.size(), top_k);
    std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(keep), hits.end(), HitLess);
    hits.resize(keep);
    return hits;
}
} // namespace hector
