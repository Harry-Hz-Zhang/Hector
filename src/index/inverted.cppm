module;

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

export module hector.index:inverted;
import :api;
import hector.common;

export namespace hector {

// 倒排表按原始行号排序。默认使用 WAND，逐词累加可作为精确对照。
class InvertedIndex final : public SparseIndex {
  public:
    explicit InvertedIndex(const SparseVectorAccessor *accessor);
    void Add(RowId row_id) override;
    std::vector<Hit> Search(SparseVectorView query, uint32_t top_k, const RowFilter &filter,
                            SparseAlgorithm algorithm = SparseAlgorithm::kAuto) const override;
    size_t Size() const override;
    size_t MemoryBytes() const override;

  private:
    struct Posting {
        RowId id;
        float weight;
    };
    struct PostingList {
        std::vector<Posting> items;
        // 不含该词的行贡献为零，最小值和最大值都从零开始。
        float minimum = 0;
        float maximum = 0;
    };

    std::vector<Hit> TermAtATime(SparseVectorView query, uint32_t top_k, const RowFilter &filter) const;
    std::vector<Hit> Wand(SparseVectorView query, uint32_t top_k, const RowFilter &filter) const;

    const SparseVectorAccessor *accessor_;
    mutable std::shared_mutex mu_;
    std::unordered_map<uint32_t, PostingList> lists_;
    size_t count_ = 0;
};

} // namespace hector
