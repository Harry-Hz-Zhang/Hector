module;

#include <cstdint>
#include <span>
#include <vector>

export module hector.common:types;

export namespace hector {

// 表内连续编号，从 0 开始。
using RowId = uint32_t;
// 日志序号，从 1 开始；0 表示「无」。
using Lsn = uint64_t;

// 单表行数上限：16,777,216 行（c0 设计默认）。
inline constexpr RowId kMaxRowsPerTable = 1U << 24U;

enum class MetricType { kL2, kInnerProduct, kCosine };
enum class DenseIndexKind { kFlat, kHnsw };
enum class SparseIndexKind { kFlat, kInverted };
enum class SparseAlgorithm { kAuto, kTermAtATime, kWand };

// Schema 解析 m 和 ef_construction 的 0 值。seed 允许显式指定为 0。
struct HnswConfig {
    uint32_t m = 0;
    uint32_t ef_construction = 0;
    uint64_t seed = 42;
};

// 一条检索命中。distance 越小越好：L2 为平方距离，IP/COSINE/稀疏为 -内积。
struct Hit {
    RowId row_id;
    float distance;
};

// distance 升序；distance 相同时按 row_id 升序。
bool HitLess(const Hit &a, const Hit &b);

// 稀疏向量的只读视图：indices 与 values 等长。
struct SparseVectorView {
    std::span<const uint32_t> indices;
    std::span<const float> values;
};

// 持有数据的稀疏向量：indices 与 values 等长。
struct SparseVector {
    std::vector<uint32_t> indices;
    std::vector<float> values;
};

// 原始稠密向量只存一份，索引通过它读取。
class DenseVectorAccessor {
  public:
    virtual ~DenseVectorAccessor() = default;

    virtual uint32_t dim() const = 0;
    // 写者已写入的行数（可能大于已发布行数）；实现用 atomic acquire
    // 读取，任何线程可调用。 读者判断可见性必须用 RowFilter::row_count()，不得用
    // size()。
    virtual RowId size() const = 0;
    // 前置条件 id < size()；视图在表存活期间永远有效、内容不变。
    virtual std::span<const float> Get(RowId id) const = 0;
};

// 原始稀疏向量只存一份，索引通过它读取。
class SparseVectorAccessor {
  public:
    virtual ~SparseVectorAccessor() = default;

    // 线程语义同 DenseVectorAccessor::size()：atomic acquire，可见性以
    // RowFilter::row_count() 为准。
    virtual RowId size() const = 0;
    // 前置条件与视图有效期同 DenseVectorAccessor::Get()。
    virtual SparseVectorView Get(RowId id) const = 0;
};

} // namespace hector
