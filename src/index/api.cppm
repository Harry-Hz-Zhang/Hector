module;

#include "absl/status/statusor.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

export module hector.index:api;
import hector.common;

export namespace hector {

struct SearchParams {
  // HNSW 使用；Table 只负责把请求中的 0 换成 64，由索引自己取
  // max(ef_search, top_k)。
  uint32_t ef_search = 64;
};

// 稠密向量索引。实现必须线程安全：Search 可以与 Search、Add 并发。
class VectorIndex {
 public:
  virtual ~VectorIndex() = default;

  // 调用方先写列，再依次加入本批的新行号。
  virtual void Add(RowId row_id) = 0;
  // 返回 filter 允许的行中最好的 top_k 条，按 HitLess 排序。
  virtual std::vector<Hit> Search(std::span<const float> query, uint32_t top_k,
                                  const SearchParams& params,
                                  const RowFilter& filter) const = 0;
  virtual size_t Size() const = 0;
  // 派生结构的字节数，不含原始向量。
  virtual size_t MemoryBytes() const = 0;
};

class SparseIndex {
 public:
  virtual ~SparseIndex() = default;

  virtual void Add(RowId row_id) = 0;
  // 按内积打分，distance 为 -内积；只返回与查询至少共享一个位置的行。
  virtual std::vector<Hit> Search(SparseVectorView query, uint32_t top_k,
                                  const RowFilter& filter) const = 0;
  virtual size_t Size() const = 0;
  virtual size_t MemoryBytes() const = 0;
};

// core 把 ColumnDef 翻译成这里的配置，index 不认识 core 的类型。
struct DenseIndexConfig {
  uint32_t dim;
  MetricType metric;
  DenseIndexKind kind;
  HnswConfig hnsw;
  bool int8_quantization = false;
};

// 访问器不归索引所有：调用方保证它比索引活得久。
// c0：kHnsw、int8_quantization=true 返回 Unimplemented，消息分别含 c2、c6。
absl::StatusOr<std::unique_ptr<VectorIndex>> MakeVectorIndex(
    const DenseIndexConfig& config, const DenseVectorAccessor* accessor);
// c0：kInverted 返回 Unimplemented，消息含 c7。
absl::StatusOr<std::unique_ptr<SparseIndex>> MakeSparseIndex(
    SparseIndexKind kind, const SparseVectorAccessor* accessor);

}  // namespace hector
