module;

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

module hector.core;
import hector.common;

namespace hector {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// 列顺序：emb（稠密 dim=2）、sp（稀疏 max_dim=10）、year（int64）、
// category（string）。
Schema SearchSchema(MetricType metric, DenseIndexKind index = DenseIndexKind::kFlat) {
    auto schema =
        Schema::Create("docs", {ColumnDef{"emb", DenseColumnSpec{.dim = 2, .metric = metric, .index = index, .hnsw = {}, .int8_quantization = false}},
                                ColumnDef{"sp", SparseColumnSpec{.max_dim = 10, .index = SparseIndexKind::kFlat}},
                                ColumnDef{"year", ScalarType::kInt64}, ColumnDef{"category", ScalarType::kString}});
    EXPECT_TRUE(schema.ok()) << schema.status();
    return *std::move(schema);
}

RowInput Row(std::string pk, std::vector<float> emb, SparseVector sp = {}, int64_t year = 2020, std::string category = "a") {
    RowInput row;
    row.primary_key = std::move(pk);
    row.fields.emplace("emb", Value{std::move(emb)});
    row.fields.emplace("sp", Value{std::move(sp)});
    row.fields.emplace("year", Value{year});
    row.fields.emplace("category", Value{std::move(category)});
    return row;
}

SearchRoute DenseRoute(std::vector<float> query, std::string column = "emb") {
    SearchRoute route;
    route.column = std::move(column);
    route.query = std::move(query);
    return route;
}

SearchRoute SparseRoute(SparseVector query, std::string column = "sp") {
    SearchRoute route;
    route.column = std::move(column);
    route.query = std::move(query);
    return route;
}

SearchRequest Request(uint32_t top_k, std::vector<SearchRoute> routes) {
    SearchRequest request;
    request.top_k = top_k;
    request.routes = std::move(routes);
    return request;
}

std::vector<std::string> Keys(const SearchResult &result) {
    std::vector<std::string> keys;
    keys.reserve(result.rows.size());
    for (const SearchResultRow &row : result.rows) {
        keys.push_back(row.primary_key);
    }
    return keys;
}

std::vector<std::string> FieldNames(const SearchResultRow &row) {
    std::vector<std::string> names;
    names.reserve(row.fields.size());
    for (const auto &[name, value] : row.fields) {
        names.push_back(name);
    }
    return names;
}

class TableSearchTest : public ::testing::Test {
  protected:
    std::unique_ptr<Table> MakeTable(MetricType metric) {
        auto table = Table::Create(SearchSchema(metric));
        EXPECT_TRUE(table.ok()) << table.status();
        return table.ok() ? *std::move(table) : nullptr;
    }

    // 依次 Prepare（kOnline）、Apply、Publish。
    absl::Status Write(Table &table, std::vector<RowInput> rows) {
        auto batch = table.PrepareInsert(std::move(rows), false, PrepareMode::kOnline);
        if (!batch.ok()) {
            return batch.status();
        }
        table.ApplyInsert(batch->rows);
        table.Publish(static_cast<RowId>(batch->rows.size()), batch->tombstoned_row_ids);
        return absl::OkStatus();
    }

    absl::Status Delete(Table &table, std::vector<std::string> pks) {
        auto ids = table.PrepareDelete(pks);
        if (!ids.ok()) {
            return ids.status();
        }
        table.ApplyDelete(*ids);
        table.Publish(0, *ids);
        return absl::OkStatus();
    }
};

TEST_F(TableSearchTest, SingleDenseRouteScoresAndKind) {
    std::unique_ptr<Table> l2 = MakeTable(MetricType::kL2);
    ASSERT_NE(l2, nullptr);
    ASSERT_TRUE(Write(*l2, {Row("p0", {0.0F, 0.0F}), Row("p1", {1.0F, 0.0F}), Row("p2", {3.0F, 0.0F})}).ok());

    const std::vector<float> query = {0.9F, 0.0F};
    auto result = l2->Search(Request(2, {DenseRoute(query)}));
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->score_kind, ScoreKind::kL2Distance);
    EXPECT_THAT(Keys(*result), ElementsAre("p1", "p0"));
    ASSERT_EQ(result->rows.size(), 2U);
    EXPECT_NEAR(result->rows[0].score, 0.01, 1e-6);
    EXPECT_NEAR(result->rows[1].score, 0.81, 1e-6);
    // 行数少于 top_k 时返回全部行。
    auto all = l2->Search(Request(10, {DenseRoute(query)}));
    ASSERT_TRUE(all.ok()) << all.status();
    EXPECT_THAT(Keys(*all), ElementsAre("p1", "p0", "p2"));

    std::unique_ptr<Table> cosine = MakeTable(MetricType::kCosine);
    ASSERT_NE(cosine, nullptr);
    ASSERT_TRUE(Write(*cosine, {Row("c0", {0.0F, 2.0F}, SparseVector{{1}, {1.0F}}), Row("c1", {4.0F, 3.0F}, SparseVector{{2}, {1.0F}}),
                                Row("c2", {5.0F, 0.0F}, SparseVector{{1, 3}, {0.5F, 9.0F}})})
                    .ok());
    // 查询 (3,0) 先归一化为 (1,0)：内积依次为 c2=1、c1=0.8、c0=0。
    auto cos_result = cosine->Search(Request(3, {DenseRoute({3.0F, 0.0F})}));
    ASSERT_TRUE(cos_result.ok()) << cos_result.status();
    EXPECT_EQ(cos_result->score_kind, ScoreKind::kInnerProduct);
    EXPECT_THAT(Keys(*cos_result), ElementsAre("c2", "c1", "c0"));
    ASSERT_EQ(cos_result->rows.size(), 3U);
    EXPECT_NEAR(cos_result->rows[0].score, 1.0, 1e-6);
    EXPECT_NEAR(cos_result->rows[1].score, 0.8, 1e-6);
    EXPECT_NEAR(cos_result->rows[2].score, 0.0, 1e-6);
    EXPECT_GE(cos_result->rows[0].score, cos_result->rows[1].score);
    EXPECT_GE(cos_result->rows[1].score, cos_result->rows[2].score);

    // 单路稀疏检索：分数为内积、降序，只返回与查询共享位置的行。
    auto sparse = cosine->Search(Request(5, {SparseRoute({{1}, {2.0F}})}));
    ASSERT_TRUE(sparse.ok()) << sparse.status();
    EXPECT_EQ(sparse->score_kind, ScoreKind::kInnerProduct);
    EXPECT_THAT(Keys(*sparse), ElementsAre("c0", "c2"));
    ASSERT_EQ(sparse->rows.size(), 2U);
    EXPECT_FLOAT_EQ(sparse->rows[0].score, 2.0F);
    EXPECT_FLOAT_EQ(sparse->rows[1].score, 1.0F);
}

TEST_F(TableSearchTest, HnswRouteHonorsFilterAndTombstones) {
    auto table = Table::Create(SearchSchema(MetricType::kL2, DenseIndexKind::kHnsw));
    ASSERT_TRUE(table.ok()) << table.status();
    std::vector<RowInput> rows;
    rows.reserve(50);
    for (int i = 0; i < 50; ++i) {
        rows.push_back(Row("p" + std::to_string(i), {static_cast<float>(i), 0}, {}, 2020 + i % 2));
    }
    ASSERT_TRUE(Write(**table, std::move(rows)).ok());
    ASSERT_TRUE(Delete(**table, {"p1"}).ok());
    SearchRequest request = Request(5, {DenseRoute({0, 0})});
    request.filter = Filter{{Condition{.column = "year", .op = CompareOp::kGe, .values = {int64_t{2021}}}}};
    auto result = (*table)->Search(request);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_THAT(Keys(*result), ElementsAre("p3", "p5", "p7", "p9", "p11"));
}

TEST_F(TableSearchTest, FilterAndTombstoneExcluded) {
    std::unique_ptr<Table> table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    const SparseVector sp{{1}, {1.0F}};
    // y 满足筛选条件，只因墓碑被排除；u 只因 category 被排除。
    ASSERT_TRUE(Write(*table, {Row("x", {0.0F, 0.0F}, sp, 2020, "a"), Row("y", {0.1F, 0.0F}, sp, 2023, "a"), Row("z", {0.2F, 0.0F}, sp, 2024, "a"),
                               Row("u", {0.3F, 0.0F}, sp, 2022, "b")})
                    .ok());
    ASSERT_TRUE(Delete(*table, {"y"}).ok());
    // v 满足筛选条件，但只 Apply、未 Publish，对检索不可见。
    auto pending = table->PrepareInsert({Row("v", {0.0F, 0.0F}, sp, 2025, "a")}, false, PrepareMode::kOnline);
    ASSERT_TRUE(pending.ok()) << pending.status();
    table->ApplyInsert(pending->rows);

    Filter filter;
    filter.conditions = {Condition{.column = "year", .op = CompareOp::kGe, .values = {int64_t{2021}}},
                         Condition{.column = "category", .op = CompareOp::kIn, .values = {std::string("a")}}};

    SearchRequest dense = Request(10, {DenseRoute({0.0F, 0.0F})});
    dense.filter = filter;
    auto dense_result = table->Search(dense);
    ASSERT_TRUE(dense_result.ok()) << dense_result.status();
    EXPECT_THAT(Keys(*dense_result), ElementsAre("z"));

    SearchRequest hybrid = Request(10, {DenseRoute({0.0F, 0.0F}), SparseRoute(sp)});
    hybrid.filter = filter;
    auto hybrid_result = table->Search(hybrid);
    ASSERT_TRUE(hybrid_result.ok()) << hybrid_result.status();
    EXPECT_THAT(Keys(*hybrid_result), ElementsAre("z"));

    // 不筛选时仍排除墓碑行 y 与未发布行 v。
    auto unfiltered = table->Search(Request(10, {DenseRoute({0.0F, 0.0F})}));
    ASSERT_TRUE(unfiltered.ok()) << unfiltered.status();
    EXPECT_THAT(Keys(*unfiltered), ElementsAre("x", "z", "u"));

    table->Publish(1, {});
    auto visible = table->Search(hybrid);
    ASSERT_TRUE(visible.ok()) << visible.status();
    EXPECT_THAT(Keys(*visible), ElementsAre("z", "v"));
}

TEST_F(TableSearchTest, UpsertSearchChangesOnlyAfterPublish) {
    auto table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    ASSERT_TRUE(Write(*table, {Row("a", {4, 0})}).ok());
    auto batch = table->PrepareInsert({Row("a", {1, 0})}, true, PrepareMode::kOnline);
    ASSERT_TRUE(batch.ok()) << batch.status();
    table->ApplyInsert(batch->rows);

    const auto request = Request(2, {DenseRoute({0, 0})});
    auto before = table->Search(request);
    ASSERT_TRUE(before.ok()) << before.status();
    ASSERT_THAT(Keys(*before), ElementsAre("a"));
    EXPECT_FLOAT_EQ(before->rows[0].score, 16.0F);
    EXPECT_EQ(table->Stats().deleted_rows, 0U);

    table->Publish(1, batch->tombstoned_row_ids);
    auto after = table->Search(request);
    ASSERT_TRUE(after.ok()) << after.status();
    ASSERT_THAT(Keys(*after), ElementsAre("a"));
    EXPECT_FLOAT_EQ(after->rows[0].score, 1.0F);
    EXPECT_EQ(table->Stats().deleted_rows, 1U);
}

TEST_F(TableSearchTest, HybridSearchUsesCandidateLimitPerRoute) {
    std::unique_ptr<Table> table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    // 稠密排序 a、b、c，稀疏排序 c、b、a。只多取一路的第三名就会改变第一名。
    ASSERT_TRUE(Write(*table, {Row("a", {0, 0}, {{1}, {1}}), Row("b", {1, 0}, {{1}, {2}}), Row("c", {2, 0}, {{1}, {3}})}).ok());
    SearchRoute dense = DenseRoute({0, 0});
    SearchRoute sparse = SparseRoute({{1}, {1}});
    const auto check = [&](uint32_t dense_limit, uint32_t sparse_limit, const std::string &first, const std::string &second, double first_score,
                           double second_score) {
        dense.candidate_limit = dense_limit;
        sparse.candidate_limit = sparse_limit;
        auto result = table->Search(Request(2, {dense, sparse}));
        ASSERT_TRUE(result.ok()) << result.status();
        EXPECT_EQ(result->score_kind, ScoreKind::kRrf);
        ASSERT_THAT(Keys(*result), ElementsAre(first, second));
        EXPECT_NEAR(result->rows[0].score, first_score, 1e-7);
        EXPECT_NEAR(result->rows[1].score, second_score, 1e-7);
    };
    check(2, 2, "b", "a", 2.0 / 62, 1.0 / 61);
    check(2, 3, "a", "b", 1.0 / 61 + 1.0 / 63, 2.0 / 62);
    check(3, 2, "c", "b", 1.0 / 61 + 1.0 / 63, 2.0 / 62);
}

TEST_F(TableSearchTest, DefaultsAppliedWhenZero) {
    auto table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    std::vector<RowInput> rows;
    for (int i = 0; i < 120; ++i) {
        const float value = static_cast<float>(i);
        rows.push_back(Row("r" + std::to_string(i), {value, 0}, {{1}, {value + 1}}));
    }
    ASSERT_TRUE(Write(*table, std::move(rows)).ok());

    // 默认每路取 100 条，只有 r20 到 r99 同时命中。两端得分相同，行号小者在前。
    auto dense = DenseRoute({0, 0});
    auto sparse = SparseRoute({{1}, {1}});
    SearchRequest request = Request(2, {dense, sparse});
    request.fusion.rrf_k = 0;
    auto fused = table->Search(request);
    ASSERT_TRUE(fused.ok()) << fused.status();
    ASSERT_THAT(Keys(*fused), ElementsAre("r20", "r99"));
    EXPECT_NEAR(fused->rows[0].score, 1.0 / 81 + 1.0 / 160, 1e-7);

    // top_k 超过 100 时每路均扩到 top_k。
    request.top_k = 120;
    auto all = table->Search(request);
    ASSERT_TRUE(all.ok()) << all.status();
    ASSERT_EQ(all->rows.size(), 120U);
    EXPECT_EQ(all->rows[0].primary_key, "r0");
    EXPECT_EQ(all->rows[1].primary_key, "r119");
    EXPECT_NEAR(all->rows[0].score, 1.0 / 61 + 1.0 / 180, 1e-7);

    dense.candidate_limit = 20;
    auto single = table->Search(Request(2, {dense}));
    ASSERT_TRUE(single.ok()) << single.status();
    EXPECT_THAT(Keys(*single), ElementsAre("r0", "r1"));
}

TEST_F(TableSearchTest, RejectsInvalidRequests) {
    std::unique_ptr<Table> table = MakeTable(MetricType::kCosine);
    ASSERT_NE(table, nullptr);
    ASSERT_TRUE(Write(*table, {Row("a", {1.0F, 0.0F}, SparseVector{{1}, {1.0F}})}).ok());

    // 合法的两路请求；每个用例只破坏一处。
    const auto base = [] { return Request(5, {DenseRoute({1.0F, 0.0F}), SparseRoute({{1}, {1.0F}})}); };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<std::pair<std::string, std::function<void(SearchRequest &)>>> cases = {
        {"top_k=0", [](SearchRequest &r) { r.top_k = 0; }},
        {"top_k=1025", [](SearchRequest &r) { r.top_k = 1025; }},
        {"candidate_limit<top_k", [](SearchRequest &r) { r.routes[0].candidate_limit = 4; }},
        {"candidate_limit=10001", [](SearchRequest &r) { r.routes[1].candidate_limit = 10001; }},
        {"single route candidate_limit<top_k",
         [](SearchRequest &r) {
             r.routes.pop_back();
             r.routes[0].candidate_limit = 4;
         }},
        {"ef_search=10001", [](SearchRequest &r) { r.routes[0].ef_search = 10001; }},
        {"rerank_candidates=10001", [](SearchRequest &r) { r.routes[0].rerank_candidates = 10001; }},
        {"0 routes", [](SearchRequest &r) { r.routes.clear(); }},
        {"9 routes",
         [](SearchRequest &r) {
             while (r.routes.size() < 9) {
                 r.routes.push_back(r.routes[0]);
             }
         }},
        {"unknown column", [](SearchRequest &r) { r.routes[1].column = "nope"; }},
        {"scalar column", [](SearchRequest &r) { r.routes[1].column = "year"; }},
        {"sparse query on dense column", [](SearchRequest &r) { r.routes[0].query = SparseVector{{1}, {1.0F}}; }},
        {"dense query on sparse column", [](SearchRequest &r) { r.routes[1].query = std::vector<float>{1.0F, 0.0F}; }},
        {"zero COSINE query", [](SearchRequest &r) { r.routes[0].query = std::vector<float>{0.0F, 0.0F}; }},
        {"dense dim mismatch", [](SearchRequest &r) { r.routes[0].query = std::vector<float>{1.0F}; }},
        {"dense NaN", [nan](SearchRequest &r) { r.routes[0].query = std::vector<float>{nan, 1.0F}; }},
        {"sparse index >= max_dim", [](SearchRequest &r) { r.routes[1].query = SparseVector{{10}, {1.0F}}; }},
        {"sparse duplicate index", [](SearchRequest &r) { r.routes[1].query = SparseVector{{2, 2}, {1.0F, 1.0F}}; }},
        {"sparse length mismatch", [](SearchRequest &r) { r.routes[1].query = SparseVector{{1, 2}, {1.0F}}; }},
        {"output vector column", [](SearchRequest &r) { r.output_columns = {"emb"}; }},
        {"output unknown column", [](SearchRequest &r) { r.output_columns = {"category", "nope"}; }},
        {"invalid filter",
         [](SearchRequest &r) { r.filter.conditions = {Condition{.column = "year", .op = CompareOp::kEq, .values = {std::string("2020")}}}; }},
    };
    for (const auto &[name, mutate] : cases) {
        SearchRequest request = base();
        mutate(request);
        EXPECT_EQ(table->Search(request).status().code(), absl::StatusCode::kInvalidArgument) << name;
    }
    auto valid = table->Search(base());
    ASSERT_TRUE(valid.ok()) << valid.status();
    ASSERT_THAT(Keys(*valid), ElementsAre("a"));
    EXPECT_NEAR(valid->rows[0].score, 2.0 / 61, 1e-6);
}

TEST_F(TableSearchTest, OutputColumnsAndSameColumnTwice) {
    std::unique_ptr<Table> table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    ASSERT_TRUE(Write(*table, {Row("a", {0.0F, 0.0F}, {}, 2021, "news"), Row("b", {1.0F, 0.0F}, {}, 2022, "blog")}).ok());

    auto bare = table->Search(Request(2, {DenseRoute({0.0F, 0.0F})}));
    ASSERT_TRUE(bare.ok()) << bare.status();
    ASSERT_EQ(bare->rows.size(), 2U);
    for (const SearchResultRow &row : bare->rows) {
        EXPECT_THAT(row.fields, IsEmpty());
    }

    SearchRequest with_category = Request(2, {DenseRoute({0.0F, 0.0F})});
    with_category.output_columns = {"category"};
    auto projected = table->Search(with_category);
    ASSERT_TRUE(projected.ok()) << projected.status();
    ASSERT_EQ(projected->rows.size(), 2U);
    EXPECT_THAT(FieldNames(projected->rows[0]), ElementsAre("category"));
    EXPECT_EQ(std::get<std::string>(projected->rows[0].fields[0].second), "news");
    EXPECT_EQ(std::get<std::string>(projected->rows[1].fields[0].second), "blog");

    // 返回的列按 Schema 顺序排列。
    SearchRequest two_columns = Request(1, {DenseRoute({0.0F, 0.0F})});
    two_columns.output_columns = {"category", "year"};
    auto both = table->Search(two_columns);
    ASSERT_TRUE(both.ok()) << both.status();
    ASSERT_EQ(both->rows.size(), 1U);
    EXPECT_THAT(FieldNames(both->rows[0]), ElementsAre("year", "category"));
    EXPECT_EQ(std::get<int64_t>(both->rows[0].fields[0].second), 2021);

    // 同一稠密列出现在两路中是合法的，结果按 RRF 融合。
    auto twice = table->Search(Request(2, {DenseRoute({0.0F, 0.0F}), DenseRoute({1.0F, 0.0F})}));
    ASSERT_TRUE(twice.ok()) << twice.status();
    EXPECT_EQ(twice->score_kind, ScoreKind::kRrf);
    // a、b 各在一路排第 1、另一路排第 2，分数相同，按 row id 升序。
    EXPECT_THAT(Keys(*twice), ElementsAre("a", "b"));
}

TEST_F(TableSearchTest, ConcurrentSearchDuringInsert) {
    std::unique_ptr<Table> table = MakeTable(MetricType::kL2);
    ASSERT_NE(table, nullptr);
    const auto make_row = [](int i) {
        return Row("r" + std::to_string(i), {static_cast<float>(i % 17), static_cast<float>(i % 5)},
                   SparseVector{{static_cast<uint32_t>(i % 10)}, {1.0F}}, 2000 + (i % 30), i % 2 == 0 ? "a" : "b");
    };
    constexpr int kInitialRows = 50;
    constexpr int kInsertedRows = 500;
    std::vector<RowInput> initial;
    initial.reserve(kInitialRows);
    for (int i = 0; i < kInitialRows; ++i) {
        initial.push_back(make_row(i));
    }
    ASSERT_TRUE(Write(*table, std::move(initial)).ok());

    std::atomic<bool> done{false};
    std::atomic<int> searches{0};
    std::atomic<int> failures{0};
    const auto reader = [&](int seed) {
        int iteration = 0;
        while (!done.load(std::memory_order_acquire) || iteration == 0) {
            const float q = static_cast<float>((seed + iteration) % 17);
            SearchRequest request = iteration % 2 == 0 ? Request(10, {DenseRoute({q, 0.0F})})
                                                       : Request(10, {DenseRoute({q, 1.0F}), SparseRoute({{static_cast<uint32_t>(seed)}, {1.0F}})});
            if (iteration % 3 == 0) {
                request.filter.conditions = {
                    Condition{.column = "category", .op = CompareOp::kEq, .values = {std::string(seed % 2 == 0 ? "a" : "b")}}};
                request.output_columns = {"year"};
            }
            auto result = table->Search(request);
            if (!result.ok()) {
                failures.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::vector<std::string> keys = Keys(*result);
                if (!keys.empty()) {
                    std::vector<std::string> missing;
                    auto rows = table->Get(keys, {}, &missing);
                    if (!rows.ok() || !missing.empty() || rows->size() != keys.size()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            searches.fetch_add(1, std::memory_order_relaxed);
            ++iteration;
        }
    };

    std::vector<std::thread> readers;
    readers.reserve(4);
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back(reader, t);
    }
    std::thread writer([&] {
        for (int i = kInitialRows; i < kInitialRows + kInsertedRows; ++i) {
            auto batch = table->PrepareInsert({make_row(i)}, false, PrepareMode::kOnline);
            if (!batch.ok()) {
                failures.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            table->ApplyInsert(batch->rows);
            table->Publish(1, {});
        }
        done.store(true, std::memory_order_release);
    });
    writer.join();
    for (std::thread &t : readers) {
        t.join();
    }

    EXPECT_EQ(failures.load(), 0);
    EXPECT_GE(searches.load(), 4);
    EXPECT_EQ(table->Stats().live_rows, static_cast<uint64_t>(kInitialRows + kInsertedRows));
}

} // namespace
} // namespace hector
