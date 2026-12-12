module;

#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

export module hector.index;
export import :api;
export import :hnsw;
export import :inverted;
import hector.common;
import hector.distance;

namespace hector {
class Int8Codes;
}

export namespace hector {

// 逐行扫描稠密索引。原向量通过访问器读取，开启量化后另存逐行码。
// 读写由 std::shared_mutex 保护：Search 持读锁，Add 持写锁。
class FlatIndex final : public VectorIndex {
  public:
    // 调用方保证 accessor 比索引活得久。
    // kernel 供测试与基准选择距离写法，生产调用使用默认的 NEON。
    FlatIndex(uint32_t dim, MetricType metric, const DenseVectorAccessor *accessor, DistanceKernel kernel = DistanceKernel::kNeon,
              bool int8_quantization = false);
    ~FlatIndex() override;

    void Add(RowId row_id) override;
    // 默认精确检索，量化时按候选数精排。NaN 距离按 +inf 处理。
    std::vector<Hit> Search(std::span<const float> query, uint32_t top_k, const SearchParams &params, const RowFilter &filter) const override;
    size_t Size() const override;
    size_t MemoryBytes() const override;

  private:
    // 前置条件：id 已加入索引。
    Hit Score(std::span<const float> query, RowId id) const;

    uint32_t dim_;
    DistanceFn distance_;
    const DenseVectorAccessor *accessor_;

    std::unique_ptr<Int8Codes> codes_;
    mutable std::shared_mutex mu_;
    std::vector<RowId> row_ids_; // 加入顺序
};

// 暴力检索的稀疏索引：只保存已加入的 row id，向量通过访问器读取。
// 要求访问器返回的每行 indices 严格升序（由 core 写入时保证）。
// 读写由 std::shared_mutex 保护：Search 持读锁，Add 持写锁。
class FlatSparseIndex final : public SparseIndex {
  public:
    // accessor 不归索引所有，调用方保证它比索引活得久。
    explicit FlatSparseIndex(const SparseVectorAccessor *accessor);

    void Add(RowId row_id) override;
    std::vector<Hit> Search(SparseVectorView query, uint32_t top_k, const RowFilter &filter,
                            SparseAlgorithm algorithm = SparseAlgorithm::kAuto) const override;
    size_t Size() const override;
    size_t MemoryBytes() const override;

  private:
    const SparseVectorAccessor *accessor_;

    mutable std::shared_mutex mu_;
    std::vector<RowId> row_ids_; // 加入顺序
};

} // namespace hector
