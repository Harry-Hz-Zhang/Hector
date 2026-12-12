module;

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "../common/status.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"

module hector.core;
import hector.common;
import hector.index;
import hector.storage;

namespace hector {

absl::StatusOr<Lsn> Engine::CreateSnapshot() {
    std::lock_guard lock(write_mu_);
    HECTOR_RETURN_IF_ERROR(CheckWritable());
    const Lsn lsn = wal_->last_lsn();
    HECTOR_RETURN_IF_ERROR(wal_->SaveSnapshot(lsn, [this](ByteWriter &out) { return SaveCatalog(out); }));
    for (auto &[name, db] : databases_) {
        for (auto &[key, table] : db.tables) {
            table->RebuildDeleted();
        }
    }
    return lsn;
}

absl::Status Engine::SaveCatalog(ByteWriter &out) const {
    HECTOR_RETURN_IF_ERROR(out.WriteU32(databases_.size()));
    for (const auto &[name, db] : databases_) {
        HECTOR_RETURN_IF_ERROR(out.WriteString(name));
        HECTOR_RETURN_IF_ERROR(out.WriteU32(db.tables.size()));
        for (const auto &[key, table] : db.tables) {
            HECTOR_RETURN_IF_ERROR(table->Save(out));
        }
    }
    return absl::OkStatus();
}

absl::Status Engine::LoadCatalog(ByteReader &in) {
    HECTOR_ASSIGN_OR_RETURN(const auto databases, in.ReadU32());
    for (uint32_t i = 0; i < databases; ++i) {
        HECTOR_ASSIGN_OR_RETURN(auto name, in.ReadString());
        auto &db = databases_[std::move(name)];
        HECTOR_ASSIGN_OR_RETURN(const auto tables, in.ReadU32());
        for (uint32_t j = 0; j < tables; ++j) {
            HECTOR_ASSIGN_OR_RETURN(auto table, Table::Load(in));
            db.tables.emplace(table->schema().table_name(), std::move(table));
        }
    }
    return absl::OkStatus();
}

// 原列按行号保留，包括墓碑行。主键列长度即下一次分配的行号。
absl::Status Table::Save(ByteWriter &out) const {
    HECTOR_RETURN_IF_ERROR(schema_.Save(out));
    HECTOR_RETURN_IF_ERROR(out.WriteU32(max_rows_));
    HECTOR_RETURN_IF_ERROR(primary_keys_.Save(out));
    HECTOR_RETURN_IF_ERROR(tombstones_.Save(out));
    for (const auto &slot : columns_) {
        if (slot.dense) {
            HECTOR_RETURN_IF_ERROR(slot.dense->Save(out));
        } else if (slot.sparse) {
            HECTOR_RETURN_IF_ERROR(slot.sparse->Save(out));
        } else {
            HECTOR_RETURN_IF_ERROR(slot.scalar->Save(out));
        }
    }
    return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Table>> Table::Load(ByteReader &in) {
    HECTOR_ASSIGN_OR_RETURN(auto schema, Schema::Load(in));
    HECTOR_ASSIGN_OR_RETURN(const auto max_rows, in.ReadU32());
    HECTOR_ASSIGN_OR_RETURN(auto table, Create(std::move(schema), {.max_rows = max_rows}));
    HECTOR_RETURN_IF_ERROR(table->primary_keys_.Load(in));
    HECTOR_RETURN_IF_ERROR(table->tombstones_.Load(in));
    for (auto &slot : table->columns_) {
        if (slot.dense) {
            HECTOR_RETURN_IF_ERROR(slot.dense->Load(in));
        } else if (slot.sparse) {
            HECTOR_RETURN_IF_ERROR(slot.sparse->Load(in));
        } else {
            HECTOR_RETURN_IF_ERROR(slot.scalar->Load(in));
        }
    }
    const auto rows = table->written_rows();
    for (RowId id = 0; id < rows; ++id) {
        if (!table->tombstones_.Test(id)) {
            table->pk_to_row_.emplace(std::get<std::string>(table->primary_keys_.Get(id)), id);
            table->IndexRow(id);
        }
    }
    table->Publish(rows, {});
    return table;
}

void Table::RebuildDeleted() {
    std::vector<std::pair<ColumnSlot *, std::shared_ptr<VectorIndex>>> replacements;
    for (auto &slot : columns_) {
        const auto *graph = dynamic_cast<const HnswIndex *>(slot.dense_index.get());
        // D19 只统计当前图内的墓碑，超过 20% 才重建。
        if (graph && graph->DeletedNodes(tombstones_) * 5 > graph->Size()) {
            replacements.emplace_back(&slot, graph->RebuildLive(written_rows(), tombstones_, 1));
        }
    }
    std::unique_lock lock(index_mu_);
    for (auto &[slot, fresh] : replacements) {
        slot->dense_index.swap(fresh);
    }
}

} // namespace hector
