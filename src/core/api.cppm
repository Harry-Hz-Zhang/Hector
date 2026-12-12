module;

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

export module hector.core:api;
import hector.common;

export namespace hector {

// 一个字段的值：普通列的 int64 / float / string，或稠密、稀疏向量。
using Value = std::variant<int64_t, float, std::string, std::vector<float>, SparseVector>;
// 普通列的值。
using ScalarValue = std::variant<int64_t, float, std::string>;

// 写入的一行：必须给出 Schema 中的全部列，不多不少。
struct RowInput {
    std::string primary_key;
    absl::flat_hash_map<std::string, Value> fields;
};

// 读出的一行：fields 按 Schema 列顺序排列。
struct RowOutput {
    std::string primary_key;
    std::vector<std::pair<std::string, Value>> fields;
};

enum class ScalarType { kInt64, kFloat, kString };

struct DenseColumnSpec {
    uint32_t dim;
    MetricType metric;
    DenseIndexKind index;
    // m、ef_construction 为 0 时取 16、200。seed 缺省取 42，显式 0 保留。
    HnswConfig hnsw;
    bool int8_quantization = false;
};

// 相似度固定为内积。
struct SparseColumnSpec {
    uint32_t max_dim;
    SparseIndexKind index;
};

struct ColumnDef {
    std::string name;
    std::variant<DenseColumnSpec, SparseColumnSpec, ScalarType> spec;
};

// 表结构：创建后不可变，可以在线程间共享只读访问。
class Schema {
  public:
    // 校验见 design.md 第 5 节：表名与列名匹配 ^[A-Za-z_][A-Za-z0-9_]{0,63}$；
    // 1 到 256 列、至少 1 个向量列、列名不重复；稠密 dim 在 1 到 4096；
    // HNSW 参数先把 0 换成默认值（m=16、ef_construction=200），再校验 m 在
    // 2 到 128、ef_construction 在 m 到 4096；稀疏 max_dim 至少为 1。
    // 失败返回 InvalidArgument，消息含出错的表名、列名或字段名。
    // HNSW、INVERTED、int8 在这里合法，由 Table::Create 的索引工厂拒绝。
    static absl::StatusOr<Schema> Create(std::string table_name, std::vector<ColumnDef> columns);

    const std::string &table_name() const;
    const std::vector<ColumnDef> &columns() const;
    std::optional<size_t> FindColumn(std::string_view name) const;

    // WAL 与快照共用。编码：u32 版本=1、表名、u32 列数，每列为列名、u8 类别
    // （0 稠密、1 稀疏、2 普通）与该类别的字段，枚举以 u8 保存。
    absl::Status Save(ByteWriter &out) const;
    // 数据截断、版本不符或解码出的 Schema 不合法时返回 DataLoss。
    static absl::StatusOr<Schema> Load(ByteReader &in);

  private:
    Schema(std::string table_name, std::vector<ColumnDef> columns);

    std::string table_name_;
    std::vector<ColumnDef> columns_;
    absl::flat_hash_map<std::string, size_t> column_index_;
};

enum class CompareOp { kEq, kNe, kLt, kLe, kGt, kGe, kIn };

// 一个筛选条件：column op values。非 IN 恰好 1 个值，IN 至少 1 个值。
struct Condition {
    std::string column;
    CompareOp op;
    std::vector<ScalarValue> values;
};

// 条件之间只有「并且」；空表示不过滤。
struct Filter {
    std::vector<Condition> conditions;
};

struct FusionParams {
    // 0 表示默认 60。
    uint32_t rrf_k = 0;
};

enum class SparseAlgorithm { kAuto, kTermAtATime, kWand };

// 一路检索：在 column 上用 query 检索。查询类型必须与列类型一致。
struct SearchRoute {
    std::string column;
    std::variant<std::vector<float>, SparseVector> query;
    // 0 表示 max(100, top_k)；非 0 时不小于 top_k、不超过 10000。
    // 单路检索时同样校验，但不使用。
    uint32_t candidate_limit = 0;
    // 稠密路；0 表示 64，不超过 10000。
    uint32_t ef_search = 0;
    // 稠密路且开启 int8 时生效；0 表示自动，不超过 10000。
    uint32_t rerank_candidates = 0;
    // 稀疏路；kAuto 表示由索引自行选择。
    SparseAlgorithm sparse_algorithm = SparseAlgorithm::kAuto;
};

struct SearchRequest {
    // 1 到 1024。
    uint32_t top_k = 10;
    // 1 到 8 路；同一列可以出现在多路中。
    std::vector<SearchRoute> routes;
    Filter filter;
    // 多路检索时使用。
    FusionParams fusion;
    // 只能是普通列；为空时只返回主键与分数。
    std::vector<std::string> output_columns;
};

// 单路稠密 L2 为 kL2Distance（升序）；单路稠密 IP/COSINE 与单路稀疏为
// kInnerProduct（降序）；多路为 kRrf（降序）。
enum class ScoreKind { kL2Distance, kInnerProduct, kRrf };

struct SearchResultRow {
    std::string primary_key;
    float score;
    // 请求的普通列，按 Schema 列顺序。
    std::vector<std::pair<std::string, Value>> fields;
};

struct SearchResult {
    ScoreKind score_kind;
    std::vector<SearchResultRow> rows;
};

struct ColumnStatsRow {
    std::string name;
    // 普通列为 monostate。
    std::variant<std::monostate, DenseIndexKind, SparseIndexKind> index;
    uint64_t indexed_rows;
    // 原始数据加索引派生结构的估算字节数。
    uint64_t memory_bytes;
};

struct TableStats {
    uint64_t live_rows;
    uint64_t deleted_rows;
    // 按 Schema 列顺序。
    std::vector<ColumnStatsRow> columns;
};

} // namespace hector

namespace hector {
// 数据库、表和列使用同一条命名规则。
absl::Status ValidateName(std::string_view kind, std::string_view name);
} // namespace hector
