module;
#include <cstddef>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

export module hector.index:hnsw;
import :api;
import hector.common;
import hector.distance;

namespace hector {
class Int8Codes;
}

export namespace hector {

struct GraphStats {
    size_t nodes = 0;
    std::vector<size_t> nodes_per_level;
    std::vector<uint32_t> max_degree;
    std::vector<double> mean_degree;
    size_t level0_reachable = 0;
};

// 行号直接定位邻接表，向量仍由列持有。配置由 Schema 解析。
class HnswIndex final : public VectorIndex {
  public:
    HnswIndex(uint32_t dim, MetricType metric, const HnswConfig &config, const DenseVectorAccessor *accessor,
              DistanceKernel kernel = DistanceKernel::kNeon, bool int8_quantization = false);
    ~HnswIndex() override;
    // 仅对空图调用。行号互异且已写入列，threads 为正数。
    void Build(std::span<const RowId> ids, uint32_t threads);
    void Add(RowId id) override;
    std::vector<Hit> Search(std::span<const float> query, uint32_t top_k, const SearchParams &params, const RowFilter &filter) const override;
    size_t Size() const override;
    size_t MemoryBytes() const override;
    GraphStats Stats() const;
    size_t DeletedNodes(const ConcurrentBitmap &tombstones) const;
    // 调用方串行安排写入，旧图及原始列仍供已开始的查询使用。
    std::unique_ptr<HnswIndex> RebuildLive(RowId published, const ConcurrentBitmap &tombstones, uint32_t threads) const;
    int LevelOf(RowId id) const;

  private:
    struct VisitedList {
        void Begin(size_t rows);
        bool Mark(RowId id);
        std::vector<uint16_t> marks;
        uint16_t epoch = 0;
    };

    struct BuildLocks;
    void Allocate(size_t rows);
    void Prepare(RowId id);
    void Connect(RowId id, VisitedList &visited, BuildLocks *locks);
    std::span<const RowId> ReadNeighbors(RowId id, int layer, BuildLocks *locks, std::vector<RowId> &snapshot) const;
    int SampleLevel(RowId id) const;
    uint32_t Limit(int layer) const;
    std::span<RowId> Slots(RowId id, int layer);
    std::span<const RowId> Neighbors(RowId id, int layer) const;
    Hit Score(std::span<const float> query, RowId id) const;
    template <class ScoreFn>
    std::vector<Hit> SearchLayer(const ScoreFn &score, std::span<const Hit> entries, int layer, uint32_t ef, const RowFilter &filter,
                                 VisitedList &visited, BuildLocks *locks = nullptr) const;
    std::vector<RowId> Select(std::span<const Hit> sorted, uint32_t limit) const;
    void LinkBack(RowId from, RowId to, int layer);

    uint32_t dim_;
    HnswConfig config_;
    const DenseVectorAccessor *accessor_;
    MetricType metric_;
    DistanceKernel kernel_;
    DistanceFn distance_;
    uint64_t mixed_seed_;
    double level_scale_;
    std::unique_ptr<Int8Codes> codes_;
    mutable std::shared_mutex mu_;
    std::vector<int8_t> level_;
    std::vector<RowId> links0_;
    std::vector<std::vector<RowId>> upper_;
    RowId entry_ = 0;
    int max_level_ = -1;
    size_t count_ = 0;
    VisitedList insert_visited_;
};
} // namespace hector
