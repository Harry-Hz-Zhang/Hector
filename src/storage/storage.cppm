module;

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

export module hector.storage;
export import :byte_io;
import hector.common;

export namespace hector {

// 一条 WAL 记录。type 与 payload 的含义由上层（Engine）定义。
struct WalRecord {
    Lsn lsn;
    uint16_t type;
    std::string payload;
};

// 回放访问者：返回非 OK 时回放立即停止，并把该状态原样返回。
using WalVisitor = std::function<absl::Status(const WalRecord &)>;

// 写前日志。LSN 从 1 开始逐条加 1。
class Wal {
  public:
    virtual ~Wal() = default;

    // 写入缓冲并分配下一个 LSN，不保证持久化。调用方必须串行调用 Append。
    virtual absl::StatusOr<Lsn> Append(uint16_t type, std::string_view payload) = 0;
    // 返回时所有 LSN <= lsn 的记录都已持久化。相同范围的并发调用共享一次刷盘。
    virtual absl::Status SyncUpTo(Lsn lsn) = 0;
    // 按 LSN 升序回放 lsn > after 的记录。
    virtual absl::Status Replay(Lsn after, const WalVisitor &visit) = 0;
    // 关闭当前段，开新段；当前段没有记录时不做任何事。
    virtual absl::Status Rotate() = 0;
    // 引擎在写锁内保存当前 last_lsn() 对应的状态。回放只保留快照之后的日志。
    virtual absl::Status SaveSnapshot(Lsn lsn, const std::function<absl::Status(ByteWriter &)> &save) = 0;
    // 尚无快照时返回 0，不调用 load。
    virtual absl::StatusOr<Lsn> LoadSnapshot(const std::function<absl::Status(ByteReader &)> &load) = 0;
    // 最后一条已分配的 LSN，没有记录时为 0。任意线程可调用。
    virtual Lsn last_lsn() const = 0;
};

struct FileWalOptions {
    // 测试注入点：非空时替代真实的文件写入（即替代 fwrite 这一步），
    // 返回非 OK 即模拟写失败。段头写入与每次 Append 写记录都经过它，
    // 因此「该次 Append 返回错误」可观察；SyncUpTo 的 fflush 不经过它。
    std::function<absl::Status(std::span<const std::byte>)> write_override;
    // 单条记录不会跨段。超出目标大小的单条记录独占一段。
    size_t segment_bytes = size_t{64} * 1024 * 1024;
};

// 打开 dir 下的分段 WAL（Engine 传入 <data_dir>/wal）。dir 不存在时创建；
// 没有快照和段文件时创建首个段 wal-00000000000000000001.log。
// 段头或 LSN 校验失败、中间段不完整时返回 DataLoss，消息含段文件名；
// 最后一个段末尾的不完整记录被截断并打 warn 日志。
absl::StatusOr<std::unique_ptr<Wal>> OpenFileWal(const std::filesystem::path &dir, const FileWalOptions &options = {});

} // namespace hector
