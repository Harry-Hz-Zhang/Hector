module;

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "../common/status.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "spdlog/spdlog.h"

module hector.core;
import hector.common;
import hector.storage;

namespace hector {
namespace {

constexpr std::string_view kLockFileName = "LOCK";
constexpr std::string_view kWalDirName = "wal";

absl::Status DatabaseNotFound(std::string_view name) {
  return absl::NotFoundError(absl::StrCat("database \"", name, "\" not found"));
}

absl::Status TableNotFound(std::string_view database, std::string_view table) {
  return absl::NotFoundError(absl::StrCat(
      "table \"", table, "\" not found in database \"", database, "\""));
}

uint16_t TypeOf(WalRecordType type) { return static_cast<uint16_t>(type); }

}  // namespace

Engine::Engine(std::unique_ptr<Wal> wal, int lock_fd)
    : wal_(std::move(wal)), lock_fd_(lock_fd) {}

// 只有内存耗尽时 absl::Status::ToString 与 spdlog 格式化才会抛 bad_alloc；
// 核心代码本身不抛异常，此时终止进程可以接受。
// NOLINTNEXTLINE(bugprone-exception-escape)
Engine::~Engine() {
  if (!failed_) {
    if (absl::Status s = wal_->SyncUpTo(wal_->last_lsn()); !s.ok()) {
      spdlog::warn("engine shutdown: wal sync failed: {}", s.ToString());
    }
  }
  // 先关闭 Wal，再释放锁：另一个进程拿到锁时本进程已不再写段文件。
  wal_.reset();
  if (lock_fd_ >= 0) {
    ::flock(lock_fd_, LOCK_UN);
    ::close(lock_fd_);
  }
}

absl::StatusOr<std::unique_ptr<Engine>> Engine::Open(
    const EngineOptions& options) {
  const std::filesystem::path& dir = options.data_dir;
  if (dir.empty()) {
    return absl::InvalidArgumentError("data_dir must not be empty");
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    return absl::ErrnoToStatus(
        ec.value(), absl::StrCat("cannot create data_dir ", dir.string()));
  }
  const std::filesystem::path lock_path = dir / kLockFileName;
  const int fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0) {
    return absl::ErrnoToStatus(
        errno, absl::StrCat("cannot open lock file ", lock_path.string()));
  }
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    const int err = errno;
    ::close(fd);
    if (err == EWOULDBLOCK) {
      return absl::FailedPreconditionError(absl::StrCat(
          "data_dir is locked by another process: ", dir.string()));
    }
    return absl::ErrnoToStatus(
        err, absl::StrCat("cannot lock ", lock_path.string()));
  }
  absl::StatusOr<std::unique_ptr<Wal>> wal = OpenFileWal(dir / kWalDirName);
  if (!wal.ok()) {
    ::flock(fd, LOCK_UN);
    ::close(fd);
    return wal.status();
  }
  return Start(*std::move(wal), fd);
}

absl::StatusOr<std::unique_ptr<Engine>> Engine::OpenWith(
    std::unique_ptr<Wal> wal) {
  return Start(std::move(wal), -1);
}

absl::StatusOr<std::unique_ptr<Engine>> Engine::Start(std::unique_ptr<Wal> wal,
                                                      int lock_fd) {
  std::unique_ptr<Engine> engine(new Engine(std::move(wal), lock_fd));
  HECTOR_RETURN_IF_ERROR(engine->Recover());
  return engine;
}

absl::Status Engine::Recover() {
  std::lock_guard<std::mutex> lock(write_mu_);
  return wal_->Replay(0, [this](const WalRecord& record) {
    if (absl::Status s = ReplayRecord(record); !s.ok()) {
      return absl::DataLossError(absl::StrCat("wal record at lsn ", record.lsn,
                                              " (type ", record.type,
                                              "): ", s.message()));
    }
    ++replayed_records_;
    return absl::OkStatus();
  });
}

absl::Status Engine::ReplayRecord(const WalRecord& record) {
  if (record.lsn == 0) {
    return absl::DataLossError("lsn 0 is reserved");
  }
  switch (static_cast<WalRecordType>(record.type)) {
    case WalRecordType::kCreateDatabase: {
      HECTOR_ASSIGN_OR_RETURN(std::string database,
                              DecodeDatabaseName(record.payload));
      return DoCreateDatabase(database, record.lsn);
    }
    case WalRecordType::kDropDatabase: {
      HECTOR_ASSIGN_OR_RETURN(std::string database,
                              DecodeDatabaseName(record.payload));
      return DoDropDatabase(database, record.lsn);
    }
    case WalRecordType::kCreateTable: {
      HECTOR_ASSIGN_OR_RETURN(CreateTableRecord r,
                              DecodeCreateTable(record.payload));
      return DoCreateTable(r.database, std::move(r.schema), record.lsn);
    }
    case WalRecordType::kDropTable: {
      HECTOR_ASSIGN_OR_RETURN(DropTableRecord r,
                              DecodeDropTable(record.payload));
      return DoDropTable(r.database, r.table, record.lsn);
    }
    case WalRecordType::kInsert:
    case WalRecordType::kUpsert: {
      const bool upsert = record.type == TypeOf(WalRecordType::kUpsert);
      HECTOR_ASSIGN_OR_RETURN(WriteRowsRecord r,
                              DecodeRows(record.payload, upsert));
      return DoWriteRows(r.database, r.table, std::move(r.rows), upsert,
                         record.lsn)
          .status();
    }
    case WalRecordType::kDelete: {
      HECTOR_ASSIGN_OR_RETURN(DeleteRecord r, DecodeDelete(record.payload));
      return DoDelete(r.database, r.table, r.primary_keys, record.lsn).status();
    }
  }
  return absl::DataLossError(absl::StrCat("unknown record type ", record.type));
}

absl::Status Engine::CheckWritable() const {
  if (failed_) {
    return absl::FailedPreconditionError(
        "engine is in failed state: writes are rejected until restart");
  }
  return absl::OkStatus();
}

absl::StatusOr<Lsn> Engine::LogOnline(uint16_t type, std::string_view payload) {
  // Append 失败：记录没有写入，内存不变，Engine 不进入失败态。
  HECTOR_ASSIGN_OR_RETURN(const Lsn lsn, wal_->Append(type, payload));
  if (absl::Status s = wal_->SyncUpTo(lsn); !s.ok()) {
    // 记录可能已部分落盘、重启后会被回放，内存不再与 WAL 一致。
    failed_ = true;
    spdlog::error("engine entered failed state: {}", s.ToString());
    return s;
  }
  return lsn;
}

absl::StatusOr<std::shared_ptr<Table>> Engine::FindTable(
    std::string_view database, std::string_view table) const {
  std::shared_lock<std::shared_mutex> lock(catalog_mu_);
  auto it = databases_.find(database);
  if (it == databases_.end()) {
    return DatabaseNotFound(database);
  }
  const auto& tables = it->second.tables;
  auto found = tables.find(table);
  if (found == tables.end()) {
    return TableNotFound(database, table);
  }
  return found->second;
}

absl::Status Engine::DoCreateDatabase(std::string_view name, Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", name));
  // 全程持有 write_mu_，其余线程只读目录。同步期间不持目录锁，读者仍能查询。
  const auto position = databases_.lower_bound(name);
  if (position != databases_.end() && position->first == name) {
    return absl::AlreadyExistsError(
        absl::StrCat("database \"", name, "\" already exists"));
  }
  std::string key(name);
  Database created;
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeDatabaseName(name));
    HECTOR_RETURN_IF_ERROR(
        LogOnline(TypeOf(WalRecordType::kCreateDatabase), payload).status());
  }
  std::unique_lock lock(catalog_mu_);
  databases_.emplace_hint(position, std::move(key), std::move(created));
  return absl::OkStatus();
}

absl::Status Engine::DoDropDatabase(std::string_view name, Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", name));
  const auto found = databases_.find(name);
  if (found == databases_.end()) {
    return DatabaseNotFound(name);
  }
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeDatabaseName(name));
    HECTOR_RETURN_IF_ERROR(
        LogOnline(TypeOf(WalRecordType::kDropDatabase), payload).status());
  }
  std::unique_lock lock(catalog_mu_);
  databases_.erase(found);
  return absl::OkStatus();
}

absl::Status Engine::DoCreateTable(std::string_view database, Schema schema,
                                   Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  auto db = databases_.find(database);
  if (db == databases_.end()) {
    return DatabaseNotFound(database);
  }
  auto& tables = db->second.tables;
  const auto position = tables.lower_bound(schema.table_name());
  if (position != tables.end() && position->first == schema.table_name()) {
    return absl::AlreadyExistsError(
        absl::StrCat("table \"", schema.table_name(),
                     "\" already exists in database \"", database, "\""));
  }
  // HNSW、INVERTED、int8 在这里由索引工厂拒绝，不写 WAL。
  HECTOR_ASSIGN_OR_RETURN(std::shared_ptr<Table> created,
                          Table::Create(std::move(schema)));
  std::string name = created->schema().table_name();
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeCreateTable(database, created->schema()));
    HECTOR_RETURN_IF_ERROR(
        LogOnline(TypeOf(WalRecordType::kCreateTable), payload).status());
  }
  std::unique_lock lock(catalog_mu_);
  tables.emplace_hint(position, std::move(name), std::move(created));
  return absl::OkStatus();
}

absl::Status Engine::DoDropTable(std::string_view database,
                                 std::string_view table, Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  HECTOR_RETURN_IF_ERROR(ValidateName("table", table));
  auto db = databases_.find(database);
  if (db == databases_.end()) {
    return DatabaseNotFound(database);
  }
  auto& tables = db->second.tables;
  const auto found = tables.find(table);
  if (found == tables.end()) {
    return TableNotFound(database, table);
  }
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeDropTable(database, table));
    HECTOR_RETURN_IF_ERROR(
        LogOnline(TypeOf(WalRecordType::kDropTable), payload).status());
  }
  std::unique_lock lock(catalog_mu_);
  tables.erase(found);
  return absl::OkStatus();
}

absl::StatusOr<WriteResult> Engine::DoWriteRows(std::string_view database,
                                                std::string_view table,
                                                std::vector<RowInput> rows,
                                                bool upsert, Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  HECTOR_RETURN_IF_ERROR(ValidateName("table", table));
  HECTOR_ASSIGN_OR_RETURN(const std::shared_ptr<Table> target,
                          FindTable(database, table));
  const PrepareMode mode =
      replay_lsn == 0 ? PrepareMode::kOnline : PrepareMode::kReplay;
  HECTOR_ASSIGN_OR_RETURN(PreparedBatch batch,
                          target->PrepareInsert(std::move(rows), upsert, mode));
  Lsn lsn = replay_lsn;
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeRows(database, table, upsert, batch.rows));
    const WalRecordType type =
        upsert ? WalRecordType::kUpsert : WalRecordType::kInsert;
    HECTOR_ASSIGN_OR_RETURN(lsn, LogOnline(TypeOf(type), payload));
  }
  const auto affected = static_cast<RowId>(batch.rows.size());
  target->ApplyInsert(batch.rows);
  target->Publish(affected, batch.tombstoned_row_ids);
  return WriteResult{.affected = affected, .lsn = lsn};
}

absl::StatusOr<WriteResult> Engine::DoDelete(
    std::string_view database, std::string_view table,
    std::span<const std::string> primary_keys, Lsn replay_lsn) {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  HECTOR_RETURN_IF_ERROR(ValidateName("table", table));
  HECTOR_ASSIGN_OR_RETURN(const std::shared_ptr<Table> target,
                          FindTable(database, table));
  HECTOR_ASSIGN_OR_RETURN(const std::vector<RowId> row_ids,
                          target->PrepareDelete(primary_keys));
  if (row_ids.empty()) {
    if (replay_lsn != 0) {
      // 在线写入只为删到行的 Delete 写 WAL；回放时一行都没删到，说明 WAL 与
      // 内存不一致（外层包装为含该 LSN 的 DataLoss）。
      return absl::FailedPreconditionError(
          absl::StrCat("delete record matches no live row in table \"", table,
                       "\" of database \"", database, "\""));
    }
    // 一行都没删：不写 WAL，返回 lsn=0。
    return WriteResult{.affected = 0, .lsn = 0};
  }
  Lsn lsn = replay_lsn;
  if (replay_lsn == 0) {
    HECTOR_ASSIGN_OR_RETURN(const std::string payload,
                            EncodeDelete(database, table, primary_keys));
    HECTOR_ASSIGN_OR_RETURN(lsn,
                            LogOnline(TypeOf(WalRecordType::kDelete), payload));
  }
  target->ApplyDelete(row_ids);
  target->Publish(0, row_ids);
  return WriteResult{.affected = row_ids.size(), .lsn = lsn};
}

absl::Status Engine::CreateDatabase(std::string_view name) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoCreateDatabase(name, 0);
}

absl::Status Engine::DropDatabase(std::string_view name) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoDropDatabase(name, 0);
}

std::vector<std::string> Engine::ListDatabases() const {
  std::shared_lock<std::shared_mutex> lock(catalog_mu_);
  std::vector<std::string> names;
  names.reserve(databases_.size());
  for (const auto& [name, database] : databases_) {
    names.push_back(name);
  }
  return names;
}

absl::Status Engine::CreateTable(std::string_view database, Schema schema) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoCreateTable(database, std::move(schema), 0);
}

absl::Status Engine::DropTable(std::string_view database,
                               std::string_view table) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoDropTable(database, table, 0);
}

absl::StatusOr<std::vector<std::string>> Engine::ListTables(
    std::string_view database) const {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  std::shared_lock<std::shared_mutex> lock(catalog_mu_);
  auto it = databases_.find(database);
  if (it == databases_.end()) {
    return DatabaseNotFound(database);
  }
  return it->second.TableNames();
}

absl::StatusOr<std::shared_ptr<const Table>> Engine::GetTable(
    std::string_view database, std::string_view table) const {
  HECTOR_RETURN_IF_ERROR(ValidateName("database", database));
  HECTOR_RETURN_IF_ERROR(ValidateName("table", table));
  HECTOR_ASSIGN_OR_RETURN(std::shared_ptr<Table> found,
                          FindTable(database, table));
  return std::shared_ptr<const Table>(std::move(found));
}

absl::StatusOr<WriteResult> Engine::Insert(std::string_view database,
                                           std::string_view table,
                                           std::vector<RowInput> rows) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoWriteRows(database, table, std::move(rows), /*upsert=*/false, 0);
}

absl::StatusOr<WriteResult> Engine::Upsert(std::string_view database,
                                           std::string_view table,
                                           std::vector<RowInput> rows) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoWriteRows(database, table, std::move(rows), /*upsert=*/true, 0);
}

absl::StatusOr<WriteResult> Engine::Delete(
    std::string_view database, std::string_view table,
    std::vector<std::string> primary_keys) {
  std::lock_guard<std::mutex> lock(write_mu_);
  HECTOR_RETURN_IF_ERROR(CheckWritable());
  return DoDelete(database, table, primary_keys, 0);
}

absl::StatusOr<Lsn> Engine::CreateSnapshot() {
  return absl::UnimplementedError("CreateSnapshot is not implemented in c0");
}

Lsn Engine::last_lsn() const { return wal_->last_lsn(); }

uint64_t Engine::replayed_records() const { return replayed_records_; }

}  // namespace hector
