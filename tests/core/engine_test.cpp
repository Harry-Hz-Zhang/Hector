module;

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "fake_wal.h"

module hector.core;
import hector.common;
import hector.storage;

namespace hector {
namespace {

using ::hector::test_support::FakeWal;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr uint16_t kTypeCreateDatabase = 1;
constexpr uint16_t kTypeCreateTable = 3;
constexpr uint16_t kTypeInsert = 5;
constexpr uint16_t kTypeUpsert = 6;
constexpr uint16_t kTypeDelete = 7;

// 列：emb（稠密 dim=2 COSINE）、year（int64）。
Schema DocsSchema(std::string name = "docs", DenseIndexKind index = DenseIndexKind::kFlat, bool int8 = false) {
    auto schema = Schema::Create(
        std::move(name),
        {ColumnDef{"emb", DenseColumnSpec{.dim = 2, .metric = MetricType::kCosine, .index = index, .hnsw = {}, .int8_quantization = int8}},
         ColumnDef{"year", ScalarType::kInt64}});
    EXPECT_TRUE(schema.ok()) << schema.status();
    return *std::move(schema);
}

RowInput Row(std::string pk, int64_t year = 2020, std::vector<float> emb = {1.0F, 0.0F}) {
    RowInput row;
    row.primary_key = std::move(pk);
    row.fields.emplace("emb", Value{std::move(emb)});
    row.fields.emplace("year", Value{year});
    return row;
}

std::vector<RowInput> Rows(std::vector<RowInput> rows) { return rows; }

SearchRequest DenseQuery(std::vector<float> query, uint32_t top_k = 10) {
    SearchRequest request;
    request.top_k = top_k;
    SearchRoute route;
    route.column = "emb";
    route.query = std::move(query);
    request.routes.push_back(std::move(route));
    return request;
}

class EngineTest : public ::testing::Test {
  protected:
    void SetUp() override {
        auto wal = std::make_unique<FakeWal>();
        wal_ = wal.get();
        auto engine = Engine::OpenWith(std::move(wal));
        ASSERT_TRUE(engine.ok()) << engine.status();
        engine_ = *std::move(engine);
    }

    // 建库 db 与表 docs，返回表。
    std::shared_ptr<const Table> CreateDocs() {
        EXPECT_TRUE(engine_->CreateDatabase("db").ok());
        EXPECT_TRUE(engine_->CreateTable("db", DocsSchema()).ok());
        auto table = engine_->GetTable("db", "docs");
        EXPECT_TRUE(table.ok()) << table.status();
        return table.ok() ? *table : nullptr;
    }

    FakeWal *wal_ = nullptr;
    std::unique_ptr<Engine> engine_;
};

TEST_F(EngineTest, CreatesHnswTable) {
    ASSERT_TRUE(engine_->CreateDatabase("db").ok());
    ASSERT_TRUE(engine_->CreateTable("db", DocsSchema("docs", DenseIndexKind::kHnsw)).ok());
    auto tables = engine_->ListTables("db");
    ASSERT_TRUE(tables.ok()) << tables.status();
    EXPECT_THAT(*tables, ElementsAre("docs"));
    auto table = engine_->GetTable("db", "docs");
    ASSERT_TRUE(table.ok()) << table.status();
    const auto &dense = std::get<DenseColumnSpec>((*table)->schema().columns().front().spec);
    EXPECT_EQ(dense.index, DenseIndexKind::kHnsw);
    EXPECT_EQ(dense.hnsw.m, 16U);
    EXPECT_EQ(dense.hnsw.ef_construction, 200U);
    EXPECT_EQ(dense.hnsw.seed, 42U);
}

TEST_F(EngineTest, CatalogLifecycle) {
    ASSERT_TRUE(engine_->CreateDatabase("b").ok());
    ASSERT_TRUE(engine_->CreateDatabase("a").ok());
    EXPECT_THAT(engine_->ListDatabases(), ElementsAre("a", "b"));
    EXPECT_EQ(engine_->CreateDatabase("a").code(), absl::StatusCode::kAlreadyExists);
    EXPECT_EQ(engine_->CreateDatabase("1bad").code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(engine_->CreateDatabase(std::string(65, 'x')).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(engine_->CreateDatabase(std::string(64, 'x')).ok());
    EXPECT_EQ(engine_->CreateTable("nope", DocsSchema()).code(), absl::StatusCode::kNotFound);

    ASSERT_TRUE(engine_->CreateTable("a", DocsSchema("zeta")).ok());
    ASSERT_TRUE(engine_->CreateTable("a", DocsSchema("alpha")).ok());
    EXPECT_EQ(engine_->CreateTable("a", DocsSchema("alpha")).code(), absl::StatusCode::kAlreadyExists);
    auto tables = engine_->ListTables("a");
    ASSERT_TRUE(tables.ok()) << tables.status();
    EXPECT_THAT(*tables, ElementsAre("alpha", "zeta"));
    EXPECT_EQ(engine_->ListTables("nope").status().code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->GetTable("a", "nope").status().code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->DropTable("a", "nope").code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->DropDatabase("nope").code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->Insert("a", "nope", Rows({Row("k")})).status().code(), absl::StatusCode::kNotFound);

    // DropTable 期间持有 shared_ptr<const Table> 的检索仍然返回 OK。
    ASSERT_TRUE(engine_->Insert("a", "zeta", Rows({Row("k")})).ok());
    auto held = engine_->GetTable("a", "zeta");
    ASSERT_TRUE(held.ok()) << held.status();
    ASSERT_TRUE(engine_->DropTable("a", "zeta").ok());
    EXPECT_EQ(engine_->GetTable("a", "zeta").status().code(), absl::StatusCode::kNotFound);
    auto result = (*held)->Search(DenseQuery({1.0F, 0.0F}));
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_EQ(result->rows.size(), 1U);
    EXPECT_EQ(result->rows[0].primary_key, "k");

    // 删库连带删表。
    ASSERT_TRUE(engine_->DropDatabase("a").ok());
    EXPECT_THAT(engine_->ListDatabases(), ElementsAre("b", std::string(64, 'x')));
    EXPECT_EQ(engine_->GetTable("a", "alpha").status().code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->ListTables("a").status().code(), absl::StatusCode::kNotFound);
    // 同名库重建后是空库。
    ASSERT_TRUE(engine_->CreateDatabase("a").ok());
    auto empty = engine_->ListTables("a");
    ASSERT_TRUE(empty.ok());
    EXPECT_THAT(*empty, IsEmpty());
}

TEST_F(EngineTest, WriteOrderIsAppendSyncApplyPublish) {
    ASSERT_TRUE(engine_->CreateDatabase("db").ok());
    EXPECT_EQ(wal_->append_calls(), 1);
    EXPECT_EQ(wal_->sync_calls(), 1);
    ASSERT_TRUE(engine_->CreateTable("db", DocsSchema()).ok());
    EXPECT_EQ(wal_->append_calls(), 2);
    EXPECT_EQ(wal_->sync_calls(), 2);
    auto table = engine_->GetTable("db", "docs");
    ASSERT_TRUE(table.ok());

    // 记录 Append 和 SyncUpTo 时可见行数与索引已写入的行数。
    std::vector<uint64_t> seen_in_append;
    std::vector<uint64_t> seen_in_sync;
    std::vector<uint64_t> indexed_in_sync;
    const auto &t = *table;
    wal_->set_on_append([&](uint16_t) { seen_in_append.push_back(t->Stats().live_rows); });
    wal_->set_on_sync([&](Lsn) {
        const auto stats = t->Stats();
        seen_in_sync.push_back(stats.live_rows);
        indexed_in_sync.push_back(stats.columns[0].indexed_rows);
    });

    auto inserted = engine_->Insert("db", "docs", Rows({Row("a", 2020, {3, 4})}));
    ASSERT_TRUE(inserted.ok()) << inserted.status();
    EXPECT_EQ(inserted->affected, 1U);
    EXPECT_EQ(t->Stats().live_rows, 1U);
    EXPECT_EQ(wal_->append_calls(), 3);
    EXPECT_EQ(wal_->sync_calls(), 3);

    auto upserted = engine_->Upsert("db", "docs", Rows({Row("a", 2024), Row("b")}));
    ASSERT_TRUE(upserted.ok()) << upserted.status();
    EXPECT_EQ(upserted->affected, 2U);
    EXPECT_EQ(t->Stats().live_rows, 2U);
    EXPECT_EQ(t->Stats().deleted_rows, 1U);
    EXPECT_EQ(wal_->append_calls(), 4);
    EXPECT_EQ(wal_->sync_calls(), 4);

    auto deleted = engine_->Delete("db", "docs", {"b", "zzz"});
    ASSERT_TRUE(deleted.ok()) << deleted.status();
    EXPECT_EQ(deleted->affected, 1U);
    EXPECT_EQ(t->Stats().live_rows, 1U);
    EXPECT_EQ(wal_->append_calls(), 5);
    EXPECT_EQ(wal_->sync_calls(), 5);

    // Append 与 SyncUpTo 时内存尚未修改：读到的都是写入前的值。
    EXPECT_THAT(seen_in_append, ElementsAre(0U, 1U, 2U));
    EXPECT_THAT(seen_in_sync, ElementsAre(0U, 1U, 2U));
    EXPECT_THAT(indexed_in_sync, ElementsAre(0U, 1U, 3U));

    const auto appends = wal_->records();
    ASSERT_EQ(appends.size(), 5U);
    EXPECT_EQ(appends[0].type, kTypeCreateDatabase);
    EXPECT_EQ(appends[1].type, kTypeCreateTable);
    EXPECT_EQ(appends[2].type, kTypeInsert);
    EXPECT_EQ(appends[3].type, kTypeUpsert);
    EXPECT_EQ(appends[4].type, kTypeDelete);
    EXPECT_EQ(inserted->lsn, appends[2].lsn);
    EXPECT_EQ(upserted->lsn, appends[3].lsn);
    EXPECT_EQ(deleted->lsn, appends[4].lsn);
    // 每次 SyncUpTo 的参数是刚分配的 LSN，且紧跟在对应的 Append 之后。
    EXPECT_THAT(wal_->synced_lsns(), ElementsAre(1U, 2U, 3U, 4U, 5U));
    EXPECT_THAT(wal_->events(), ElementsAre("Replay(0)", "Append(1)", "SyncUpTo(1)", "Append(3)", "SyncUpTo(2)", "Append(5)", "SyncUpTo(3)",
                                            "Append(6)", "SyncUpTo(4)", "Append(7)", "SyncUpTo(5)"));
    EXPECT_EQ(engine_->last_lsn(), 5U);

    // 记录内容可以解码回写入的数据（Insert 保存归一化之后的行）。
    auto decoded = DecodeRows(appends[2].payload, /*expect_upsert=*/false);
    ASSERT_TRUE(decoded.ok()) << decoded.status();
    EXPECT_EQ(decoded->database, "db");
    EXPECT_EQ(decoded->table, "docs");
    ASSERT_EQ(decoded->rows.size(), 1U);
    EXPECT_EQ(decoded->rows[0].primary_key, "a");
    EXPECT_THAT(std::get<std::vector<float>>(decoded->rows[0].fields.at("emb")), ElementsAre(0.6F, 0.8F));

    // 钩子引用了本函数的局部变量；析构时 Engine 还会调用 SyncUpTo。
    wal_->set_on_append(nullptr);
    wal_->set_on_sync(nullptr);
}

TEST_F(EngineTest, FailedValidationAppendsNothing) {
    std::shared_ptr<const Table> table = CreateDocs();
    ASSERT_NE(table, nullptr);
    const int appends_before = wal_->append_calls();
    const int syncs_before = wal_->sync_calls();

    // 第 2 行 dim 不符。
    auto bad = engine_->Insert("db", "docs", Rows({Row("a"), Row("b", 2020, {1.0F})}));
    EXPECT_EQ(bad.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(bad.status().message(), HasSubstr("rows[1]"));
    EXPECT_EQ(engine_->Insert("db", "docs", Rows({Row("a", 2020, {0, 0})})).status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(engine_->CreateDatabase("db").code(), absl::StatusCode::kAlreadyExists);
    EXPECT_EQ(engine_->CreateTable("db", DocsSchema()).code(), absl::StatusCode::kAlreadyExists);
    EXPECT_EQ(engine_->DropTable("db", "missing").code(), absl::StatusCode::kNotFound);
    EXPECT_EQ(engine_->DropDatabase("missing").code(), absl::StatusCode::kNotFound);
    // 0 行。
    EXPECT_EQ(engine_->Insert("db", "docs", {}).status().code(), absl::StatusCode::kInvalidArgument);
    // 空主键列表。
    EXPECT_EQ(engine_->Delete("db", "docs", {}).status().code(), absl::StatusCode::kInvalidArgument);
    // 全部不存在的主键：不写 WAL，返回 affected=0、lsn=0。
    auto none = engine_->Delete("db", "docs", {"x", "y"});
    ASSERT_TRUE(none.ok()) << none.status();
    EXPECT_EQ(none->affected, 0U);
    EXPECT_EQ(none->lsn, 0U);
    EXPECT_EQ(engine_->CreateTable("db", DocsSchema("docs", DenseIndexKind::kHnsw, true)).code(), absl::StatusCode::kAlreadyExists);
    auto tables = engine_->ListTables("db");
    ASSERT_TRUE(tables.ok());
    EXPECT_THAT(*tables, ElementsAre("docs"));

    EXPECT_EQ(wal_->append_calls(), appends_before);
    EXPECT_EQ(wal_->sync_calls(), syncs_before);
    EXPECT_EQ(table->Stats().live_rows, 0U);
    EXPECT_EQ(table->Stats().columns[0].indexed_rows, 0U);
}

TEST_F(EngineTest, WalFailureLeavesMemoryUnchanged) {
    std::shared_ptr<const Table> table = CreateDocs();
    ASSERT_NE(table, nullptr);

    // Append 失败：返回该错误、内存不变、Engine 不进入失败态。
    wal_->FailNextAppend(absl::InternalError("append boom"));
    auto r1 = engine_->Insert("db", "docs", Rows({Row("a")}));
    EXPECT_EQ(r1.status().code(), absl::StatusCode::kInternal);
    EXPECT_EQ(table->Stats().live_rows, 0U);
    EXPECT_EQ(wal_->sync_calls(), 2); // 只有建库与建表的两次
    auto r2 = engine_->Insert("db", "docs", Rows({Row("a")}));
    ASSERT_TRUE(r2.ok()) << r2.status();
    EXPECT_EQ(table->Stats().live_rows, 1U);

    // SyncUpTo 失败：返回该错误、内存不变、Engine 进入失败态。
    wal_->FailNextSync(absl::InternalError("sync boom"));
    auto r3 = engine_->Insert("db", "docs", Rows({Row("b")}));
    EXPECT_EQ(r3.status().code(), absl::StatusCode::kInternal);
    EXPECT_EQ(table->Stats().live_rows, 1U);
    const int appends_after_failure = wal_->append_calls();

    auto r4 = engine_->Insert("db", "docs", Rows({Row("c")}));
    EXPECT_EQ(r4.status().code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_THAT(r4.status().message(), HasSubstr("engine is in failed state"));
    EXPECT_EQ(engine_->CreateDatabase("other").code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_EQ(engine_->Delete("db", "docs", {"a"}).status().code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_EQ(wal_->append_calls(), appends_after_failure);
    // 同步失败的 b 未写入索引，a 仍可检索。
    EXPECT_EQ(table->Stats().columns[0].indexed_rows, 1U);
    auto visible = table->Search(DenseQuery({1, 0}));
    ASSERT_TRUE(visible.ok()) << visible.status();
    ASSERT_EQ(visible->rows.size(), 1U);
    EXPECT_EQ(visible->rows.front().primary_key, "a");
    EXPECT_EQ(table->Stats().live_rows, 1U);
    EXPECT_THAT(engine_->ListDatabases(), ElementsAre("db"));
}

TEST_F(EngineTest, CatalogChangesOnlyAfterSync) {
    ASSERT_TRUE(engine_->CreateDatabase("db").ok());
    std::vector<bool> exists;
    wal_->set_on_sync([&](Lsn) { exists.push_back(engine_->GetTable("db", "docs").ok()); });
    EXPECT_TRUE(engine_->CreateTable("db", DocsSchema()).ok());
    wal_->FailNextSync(absl::InternalError("sync boom"));
    EXPECT_EQ(engine_->DropTable("db", "docs").code(), absl::StatusCode::kInternal);
    wal_->set_on_sync(nullptr);
    EXPECT_THAT(exists, ElementsAre(false, true));
    EXPECT_TRUE(engine_->GetTable("db", "docs").ok());
}

TEST_F(EngineTest, ConcurrentSearchDuringSnapshotRebuild) {
    ASSERT_TRUE(engine_->CreateDatabase("db").ok());
    ASSERT_TRUE(engine_->CreateTable("db", DocsSchema("docs", DenseIndexKind::kHnsw, true)).ok());
    std::vector<RowInput> rows;
    std::vector<std::string> deleted;
    rows.reserve(128);
    for (int i = 0; i < 128; ++i) {
        rows.push_back(Row(std::to_string(i)));
        if (i < 40) {
            deleted.push_back(rows.back().primary_key);
        }
    }
    ASSERT_TRUE(engine_->Insert("db", "docs", std::move(rows)).ok());
    ASSERT_TRUE(engine_->Delete("db", "docs", std::move(deleted)).ok());
    const auto table = *engine_->GetTable("db", "docs");
    auto request = DenseQuery({1, 0}, 4);
    request.routes.push_back(request.routes.front());
    std::promise<void> reading;
    std::atomic<bool> done{false};
    std::thread reader([&] {
        reading.set_value();
        do {
            const auto result = table->Search(request);
            ASSERT_TRUE(result.ok()) << result.status();
            ASSERT_EQ(result->rows.size(), 4U);
            const auto indexed = table->Stats().columns[0].indexed_rows;
            EXPECT_TRUE(indexed == 128 || indexed == 88);
        } while (!done.load());
    });
    reading.get_future().wait();
    const auto saved = engine_->CreateSnapshot();
    done.store(true);
    reader.join();
    ASSERT_TRUE(saved.ok()) << saved.status();
    EXPECT_EQ(table->Stats().columns[0].indexed_rows, 88U);
}

TEST_F(EngineTest, ConcurrentSnapshotAllowsReadsAndSerializesWrites) {
    const auto table = CreateDocs();
    ASSERT_TRUE(engine_->Insert("db", "docs", {Row("first")}).ok());
    const auto base = engine_->last_lsn();
    std::promise<void> saving;
    std::promise<void> resume;
    wal_->set_on_snapshot([&](Lsn) {
        saving.set_value();
        resume.get_future().wait();
    });
    auto snapshot = std::async(std::launch::async, [&] { return engine_->CreateSnapshot(); });
    saving.get_future().wait();
    std::promise<void> started;
    auto write = std::async(std::launch::async, [&] {
        started.set_value();
        return engine_->Insert("db", "docs", {Row("second")});
    });
    started.get_future().wait();
    EXPECT_EQ(write.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
    EXPECT_TRUE(engine_->GetTable("db", "docs").ok());
    EXPECT_EQ(table->Stats().live_rows, 1U);
    resume.set_value();
    auto saved = snapshot.get();
    ASSERT_TRUE(saved.ok()) << saved.status();
    EXPECT_EQ(*saved, base);
    auto written = write.get();
    ASSERT_TRUE(written.ok()) << written.status();
    EXPECT_EQ(written->lsn, base + 1);
    EXPECT_EQ(table->Stats().live_rows, 2U);
}

TEST_F(EngineTest, ConcurrentWritersAreSerialized) {
    std::shared_ptr<const Table> table = CreateDocs();
    ASSERT_NE(table, nullptr);
    // 在 Append 内让出时间片，放大并发写者交错的窗口。
    wal_->set_on_append([](uint16_t) { std::this_thread::yield(); });

    constexpr int kThreads = 4;
    constexpr int kRowsPerThread = 100;
    std::vector<std::vector<absl::StatusOr<WriteResult>>> results(kThreads);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([this, t, &results] {
            for (int i = 0; i < kRowsPerThread; ++i) {
                results[t].push_back(engine_->Insert("db", "docs", Rows({Row(absl::StrCat("t", t, "_", i))})));
            }
        });
    }
    for (std::thread &th : threads) {
        th.join();
    }

    std::vector<Lsn> result_lsns;
    for (const auto &per_thread : results) {
        for (const auto &r : per_thread) {
            ASSERT_TRUE(r.ok()) << r.status();
            EXPECT_EQ(r->affected, 1U);
            result_lsns.push_back(r->lsn);
        }
    }
    std::sort(result_lsns.begin(), result_lsns.end());

    // 前 2 条是建库与建表；之后 400 条 LSN 连续无重复。
    const auto appends = wal_->records();
    constexpr size_t kTotal = 2 + (kThreads * kRowsPerThread);
    ASSERT_EQ(appends.size(), kTotal);
    for (size_t i = 0; i < appends.size(); ++i) {
        EXPECT_EQ(appends[i].lsn, i + 1);
    }
    ASSERT_EQ(result_lsns.size(), static_cast<size_t>(kThreads * kRowsPerThread));
    for (size_t i = 0; i < result_lsns.size(); ++i) {
        EXPECT_EQ(result_lsns[i], i + 3);
    }
    // 串行：打开时的 Replay(0) 之后，每次 Append 紧跟同一 LSN 的 SyncUpTo，
    // 没有交错。
    const std::vector<std::string> events = wal_->events();
    ASSERT_EQ(events.size(), 1 + (2 * kTotal));
    EXPECT_EQ(events[0], "Replay(0)");
    for (size_t i = 0; i < kTotal; ++i) {
        EXPECT_THAT(events[1 + (2 * i)], HasSubstr("Append("));
        EXPECT_EQ(events[2 + (2 * i)], absl::StrCat("SyncUpTo(", i + 1, ")"));
    }
    EXPECT_EQ(table->Stats().live_rows, static_cast<uint64_t>(kThreads * kRowsPerThread));
}

} // namespace
} // namespace hector
