module;

#include "absl/crc/crc32c.h"
#include <fcntl.h>
#include <functional>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "../common/status.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"

module hector.storage;
import hector.common;

namespace hector {
namespace {

namespace fs = std::filesystem;

// v1 只读，v2 的记录头末尾分别保存前 14 字节与 payload 的 CRC32C。
// 长度必须先通过头部校验，避免长度字段损坏被误判为尾部写入中断。
constexpr std::string_view kLegacyHeader("HWAL\1\0", 6);
constexpr std::string_view kSegmentHeader("\x48\x57\x41\x4C\x02\x00", 6);
constexpr size_t kMagicSize = 4;
// 记录头：u32 payload 长度、u64 lsn、u16 type。
constexpr size_t kLegacyRecordHeaderSize = 4 + 8 + 2;
constexpr size_t kRecordHeaderSize = kLegacyRecordHeaderSize + 4 + 4;
constexpr std::string_view kSnapshotHeader("HSNP\1\0", 6);
constexpr std::string_view kSnapshot = "snapshot.bin";
constexpr std::string_view kPendingSnapshot = "snapshot.tmp";
uint32_t Crc(std::string_view bytes) { return static_cast<uint32_t>(absl::ComputeCrc32c(bytes)); }
constexpr std::string_view kSegmentPrefix = "wal-";
constexpr std::string_view kSegmentSuffix = ".log";
constexpr size_t kLsnDigits = 20;

struct Segment {
    Lsn first_lsn;
    fs::path path;
};

std::string SegmentFileName(Lsn first_lsn) {
    const std::string digits = std::to_string(first_lsn);
    return absl::StrCat(kSegmentPrefix, std::string(kLsnDigits - digits.size(), '0'), digits, kSegmentSuffix);
}

// 文件名形如 wal-<20 位十进制>.log 时返回 true，并在 digits 中给出数字部分。
bool MatchSegmentName(std::string_view name, std::string_view &digits) {
    if (name.size() != kSegmentPrefix.size() + kLsnDigits + kSegmentSuffix.size() || !name.starts_with(kSegmentPrefix) ||
        !name.ends_with(kSegmentSuffix)) {
        return false;
    }
    digits = name.substr(kSegmentPrefix.size(), kLsnDigits);
    return std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// 列出 dir 下的段文件，按首条 LSN 升序。不符合命名的文件被忽略。
absl::StatusOr<std::vector<Segment>> ListSegments(const fs::path &dir) {
    std::vector<Segment> segments;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        return absl::InternalError(absl::StrCat("cannot list wal dir ", dir.string(), ": ", ec.message()));
    }
    for (const fs::directory_entry &entry : it) {
        const std::string name = entry.path().filename().string();
        std::string_view digits;
        if (!entry.is_regular_file() || !MatchSegmentName(name, digits)) {
            continue;
        }
        Lsn first_lsn = 0;
        // 20 位十进制可能超出 u64，SimpleAtoi 溢出时返回 false。
        if (!absl::SimpleAtoi(digits, &first_lsn) || first_lsn == 0) {
            return absl::DataLossError(absl::StrCat("wal segment ", name, ": invalid first lsn in name"));
        }
        segments.push_back(Segment{first_lsn, entry.path()});
    }
    std::sort(segments.begin(), segments.end(), [](const Segment &a, const Segment &b) { return a.first_lsn < b.first_lsn; });
    return segments;
}

absl::StatusOr<std::string> ReadWholeFile(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return absl::InternalError(absl::StrCat("cannot open wal segment ", path.string()));
    }
    std::string data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (in.bad()) {
        return absl::InternalError(absl::StrCat("cannot read wal segment ", path.string()));
    }
    return data;
}

// 解析一个段。next_lsn 输入该段首条记录应有的 LSN，输出下一条应有的 LSN。
// 完整记录逐条交给 on_record，它返回非 OK 时立即停止并返回该状态。
// valid_end 输出最后一条完整记录的结尾偏移；段头不完整时为 0。
// allow_torn_tail 为 false 时任何不完整的数据都是 DataLoss；为 true
// 时不完整的尾部（含只写了一部分的段头）不算错误，由调用方决定如何处理。
absl::Status ParseSegment(std::string_view name, std::string_view data, bool allow_torn_tail, Lsn &next_lsn, size_t &valid_end,
                          const WalVisitor &on_record) {
    valid_end = 0;
    if (data.size() < kSegmentHeader.size()) {
        if (allow_torn_tail && (kSegmentHeader.starts_with(data) || kLegacyHeader.starts_with(data))) {
            return absl::OkStatus();
        }
        return absl::DataLossError(absl::StrCat("wal segment ", name, ": incomplete segment header"));
    }
    if (data.substr(0, kMagicSize) != kSegmentHeader.substr(0, kMagicSize)) {
        return absl::DataLossError(absl::StrCat("wal segment ", name, ": bad magic"));
    }
    const bool legacy = data.starts_with(kLegacyHeader);
    if (!legacy && !data.starts_with(kSegmentHeader)) {
        return absl::DataLossError(absl::StrCat("wal segment ", name, ": unsupported version"));
    }

    const size_t header_size = legacy ? kLegacyRecordHeaderSize : kRecordHeaderSize;
    size_t pos = kSegmentHeader.size();
    valid_end = pos;
    while (pos < data.size()) {
        const size_t remaining = data.size() - pos;
        bool complete = remaining >= header_size;
        uint32_t payload_crc = 0;
        uint32_t length = 0;
        Lsn lsn = 0;
        uint16_t type = 0;
        if (complete) {
            StringByteReader reader(data.substr(pos, header_size));
            HECTOR_ASSIGN_OR_RETURN(length, reader.ReadU32());
            HECTOR_ASSIGN_OR_RETURN(lsn, reader.ReadU64());
            HECTOR_ASSIGN_OR_RETURN(type, reader.ReadU16());
            if (!legacy) {
                HECTOR_ASSIGN_OR_RETURN(const auto header_crc, reader.ReadU32());
                HECTOR_ASSIGN_OR_RETURN(payload_crc, reader.ReadU32());
                if (header_crc != Crc(data.substr(pos, kLegacyRecordHeaderSize))) {
                    return absl::DataLossError(absl::StrCat("wal segment ", name, ": bad record header checksum at offset ", pos));
                }
            }
            complete = remaining - header_size >= length;
        }
        if (!complete) {
            if (allow_torn_tail) {
                return absl::OkStatus();
            }
            return absl::DataLossError(absl::StrCat("wal segment ", name, ": incomplete record at offset ", pos));
        }
        if (lsn != next_lsn) {
            return absl::DataLossError(absl::StrCat("wal segment ", name, ": lsn gap, expected ", next_lsn, " but found ", lsn));
        }
        const auto payload = data.substr(pos + header_size, length);
        if (!legacy && payload_crc != Crc(payload)) {
            return absl::DataLossError(absl::StrCat("wal segment ", name, ": bad payload checksum at lsn ", lsn));
        }
        const WalRecord record{lsn, type, std::string(payload)};
        pos += header_size + length;
        valid_end = pos;
        ++next_lsn;
        HECTOR_RETURN_IF_ERROR(on_record(record));
    }
    return absl::OkStatus();
}

// 扫描结果：next_lsn 为最后一条完整记录的 LSN + 1；last_valid_end 与
// last_file_size 描述最后一个段，前者小于后者说明最后一段有不完整的尾部。
struct ScanResult {
    Lsn next_lsn = 1;
    size_t last_valid_end = 0;
    size_t last_file_size = 0;
    bool last_legacy = false;
};

// 依次读取并解析所有段（segments 非空）：每段的首条 LSN 必须紧接前一段，
// 只有最后一段允许不完整的尾部。
absl::StatusOr<ScanResult> ScanSegments(const std::vector<Segment> &segments, Lsn first, const WalVisitor &on_record) {
    ScanResult result{.next_lsn = first};
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment &segment = segments[i];
        const std::string name = segment.path.filename().string();
        if (segment.first_lsn != result.next_lsn) {
            return absl::DataLossError(
                absl::StrCat("wal segment ", name, ": lsn gap, expected first lsn ", result.next_lsn, " but found ", segment.first_lsn));
        }
        HECTOR_ASSIGN_OR_RETURN(const std::string data, ReadWholeFile(segment.path));
        const bool is_last = i + 1 == segments.size();
        size_t valid_end = 0;
        HECTOR_RETURN_IF_ERROR(ParseSegment(name, data, is_last, result.next_lsn, valid_end, on_record));
        if (is_last) {
            result.last_valid_end = valid_end;
            result.last_file_size = data.size();
            result.last_legacy = data.starts_with(kLegacyHeader);
        }
    }
    return result;
}

// 把 errno 转成状态。errno 为 0 时 ErrnoToStatus 会返回 OK，而调用方已判定
// 失败，因此这种情况返回 Internal，保证结果总是非 OK。
absl::Status ErrnoStatus(int error, std::string_view what, const fs::path &path) {
    const std::string message = absl::StrCat(what, " ", path.string());
    if (error == 0) {
        return absl::InternalError(absl::StrCat(message, ": unknown error (errno=0)"));
    }
    return absl::ErrnoToStatus(error, message);
}

absl::Status SyncDirectory(const fs::path &dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) {
        return ErrnoStatus(errno, "cannot open directory", dir);
    }
    const int error = ::fsync(fd) == 0 ? 0 : errno;
    ::close(fd);
    return error ? ErrnoStatus(error, "cannot sync directory", dir) : absl::OkStatus();
}

absl::Status FullSync(std::FILE *file, const fs::path &path) {
    if (std::fflush(file) != 0 || ::fcntl(::fileno(file), F_FULLFSYNC) != 0) {
        return ErrnoStatus(errno, "cannot persist", path);
    }
    return absl::OkStatus();
}

// 快照按列流式写入，CRC32C 覆盖版本、LSN 及所有负载，不额外复制整库。
class SnapshotWriter final : public ByteWriter {
  public:
    explicit SnapshotWriter(std::FILE *file) : file_(file) {}
    absl::Status WriteBytes(std::span<const std::byte> bytes) override {
        if (!bytes.empty()) {
            if (std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size()) {
                return ErrnoStatus(errno, "cannot write", kPendingSnapshot);
            }
            crc_ = absl::ExtendCrc32c(crc_, {reinterpret_cast<const char *>(bytes.data()), bytes.size()});
        }
        return absl::OkStatus();
    }
    uint32_t checksum() const { return static_cast<uint32_t>(crc_); }

  private:
    std::FILE *file_;
    absl::crc32c_t crc_{0};
};

using FileHandle = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

absl::Status WriteSnapshot(const fs::path &path, Lsn lsn, const std::function<absl::Status(ByteWriter &)> &save) {
    FileHandle file(std::fopen(path.c_str(), "wb"), &std::fclose);
    if (!file) {
        return ErrnoStatus(errno, "cannot create", path);
    }
    SnapshotWriter writer(file.get());
    HECTOR_RETURN_IF_ERROR(writer.WriteBytes(std::as_bytes(std::span(kSnapshotHeader))));
    HECTOR_RETURN_IF_ERROR(writer.WriteU64(lsn));
    HECTOR_RETURN_IF_ERROR(save(writer));
    HECTOR_RETURN_IF_ERROR(writer.WriteU32(writer.checksum()));
    HECTOR_RETURN_IF_ERROR(FullSync(file.get(), path));
    if (std::fclose(file.release()) != 0) {
        return ErrnoStatus(errno, "cannot close", path);
    }
    return absl::OkStatus();
}

// 映射只在校验与重建期间有效。通过校验后才将快照内容交给引擎。
absl::StatusOr<Lsn> ReadSnapshot(const fs::path &path, const std::function<absl::Status(ByteReader &)> &load) {
    FileHandle file(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!file) {
        if (errno == ENOENT) {
            return 0;
        }
        return ErrnoStatus(errno, "cannot open", path);
    }
    struct stat info{};
    const int fd = ::fileno(file.get());
    if (::fstat(fd, &info) != 0) {
        return ErrnoStatus(errno, "cannot stat", path);
    }
    if (info.st_size < static_cast<off_t>(kSnapshotHeader.size()) + 8 + 4) {
        return absl::DataLossError("truncated snapshot");
    }
    const size_t size = static_cast<size_t>(info.st_size);
    void *ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        return ErrnoStatus(errno, "cannot map", path);
    }
    const auto unmap = [size](void *data) { ::munmap(data, size); };
    const std::unique_ptr<void, decltype(unmap)> mapping(ptr, unmap);
    const std::string_view data(static_cast<const char *>(ptr), size);
    StringByteReader footer(data.substr(size - 4));
    HECTOR_ASSIGN_OR_RETURN(const uint32_t crc, footer.ReadU32());
    const auto body = data.substr(0, size - 4);
    if (!body.starts_with(kSnapshotHeader) || Crc(body) != crc) {
        return absl::DataLossError("snapshot header or checksum mismatch");
    }
    StringByteReader reader(body.substr(kSnapshotHeader.size()));
    HECTOR_ASSIGN_OR_RETURN(const Lsn lsn, reader.ReadU64());
    if (load) {
        HECTOR_RETURN_IF_ERROR(load(reader));
        if (reader.remaining() != 0) {
            return absl::DataLossError("unexpected trailing bytes in snapshot");
        }
    }
    return lsn;
}

class FileWal final : public Wal {
  public:
    FileWal(fs::path dir, FileWalOptions options) : dir_(std::move(dir)), options_(std::move(options)) {}

    // 关闭当前段（fclose 会把缓冲里的记录交给操作系统）；析构时无法上报错误。
    ~FileWal() override {
        if (file_ != nullptr) {
            static_cast<void>(std::fclose(file_));
        }
    }

    FileWal(const FileWal &) = delete;
    FileWal &operator=(const FileWal &) = delete;

    // 校验已有段、截断最后一段的不完整尾部并打开当前段；只在发布前调用一次。
    absl::Status Init();

    absl::StatusOr<Lsn> Append(uint16_t type, std::string_view payload) override;
    absl::Status SyncUpTo(Lsn lsn) override;
    absl::Status Replay(Lsn after, const WalVisitor &visit) override;
    absl::Status Rotate() override;
    absl::Status SaveSnapshot(Lsn lsn, const std::function<absl::Status(ByteWriter &)> &save) override;
    absl::StatusOr<Lsn> LoadSnapshot(const std::function<absl::Status(ByteReader &)> &load) override { return ReadSnapshot(dir_ / kSnapshot, load); }
    Lsn last_lsn() const override { return last_lsn_.load(std::memory_order_acquire); }

  private:
    // 以下 *Locked 函数要求调用方持有 mu_（Init 期间对象尚未发布，可不加锁）。
    // 写入当前段：经 write_override 或 fwrite；失败时进入失败态。
    absl::Status WriteLocked(std::span<const std::byte> data);
    // 新建段文件（已存在则失败）并写入段头，成为当前段。
    absl::Status CreateSegmentLocked(Lsn first_lsn);
    absl::Status RotateLocked();
    absl::Status SyncLocked(Lsn lsn);
    absl::Status SyncCurrentLocked();
    absl::Status FailedStateError() const { return absl::FailedPreconditionError(absl::StrCat("wal ", dir_.string(), " is in failed state")); }

    const fs::path dir_;
    const FileWalOptions options_;

    std::mutex mu_;
    std::FILE *file_ = nullptr;     // 当前段，即 segments_.back()。
    std::vector<Segment> segments_; // 按首条 LSN 升序。
    bool failed_ = false;
    Lsn synced_lsn_ = 0; // 已持久化的最大 LSN。
    size_t segment_bytes_ = 0;
    // 写入只在持有 mu_ 时发生；last_lsn() 不加锁读取。
    std::atomic<Lsn> last_lsn_{0};
};

absl::Status FileWal::Init() {
    std::error_code ec;
    const bool created = fs::create_directories(dir_, ec);
    if (ec) {
        return absl::InternalError(absl::StrCat("cannot create wal dir ", dir_.string(), ": ", ec.message()));
    }
    if (created) {
        HECTOR_RETURN_IF_ERROR(SyncDirectory(dir_.has_parent_path() ? dir_.parent_path() : fs::path(".")));
    }
    HECTOR_ASSIGN_OR_RETURN(const Lsn snapshot_lsn, ReadSnapshot(dir_ / kSnapshot, {}));
    HECTOR_ASSIGN_OR_RETURN(segments_, ListSegments(dir_));
    // 发布快照前已切至 L+1，崩溃时尚未删除的前缀可忽略。首个增量段必须存在。
    std::erase_if(segments_, [snapshot_lsn](const Segment &segment) { return segment.first_lsn <= snapshot_lsn; });
    if (segments_.empty()) {
        if (snapshot_lsn != 0) {
            return absl::DataLossError(absl::StrCat("missing wal segment ", SegmentFileName(snapshot_lsn + 1)));
        }
        return CreateSegmentLocked(1);
    }

    HECTOR_ASSIGN_OR_RETURN(const ScanResult scan, ScanSegments(segments_, snapshot_lsn + 1, [](const WalRecord &) { return absl::OkStatus(); }));
    const Segment &last = segments_.back();
    if (scan.last_valid_end < scan.last_file_size) {
        fs::resize_file(last.path, scan.last_valid_end, ec);
        if (ec) {
            return absl::InternalError(absl::StrCat("cannot truncate wal segment ", last.path.string(), ": ", ec.message()));
        }
        spdlog::warn("wal segment {}: torn tail, truncated {} bytes", last.path.filename().string(), scan.last_file_size - scan.last_valid_end);
    }
    last_lsn_.store(scan.next_lsn - 1, std::memory_order_release);
    synced_lsn_ = scan.next_lsn - 1;

    // v1 段已有内容时另开新段。旧空段和不完整的尾段改写为 v2 段头。
    if (scan.last_legacy && scan.next_lsn > last.first_lsn) {
        return CreateSegmentLocked(scan.next_lsn);
    }
    const bool rewrite_header = scan.last_valid_end == 0 || scan.last_legacy;
    segment_bytes_ = rewrite_header ? 0 : scan.last_valid_end;
    file_ = std::fopen(last.path.c_str(), rewrite_header ? "wb" : "ab");
    if (file_ == nullptr) {
        return ErrnoStatus(errno, "cannot open wal segment", last.path);
    }
    if (rewrite_header) {
        return WriteLocked(std::as_bytes(std::span(kSegmentHeader)));
    }
    return absl::OkStatus();
}

absl::Status FileWal::WriteLocked(std::span<const std::byte> data) {
    absl::Status status;
    if (options_.write_override) {
        status = options_.write_override(data);
    } else if (std::fwrite(data.data(), 1, data.size(), file_) != data.size()) {
        status = ErrnoStatus(errno, "cannot write wal segment", segments_.back().path);
    }
    if (!status.ok()) {
        failed_ = true;
    } else {
        segment_bytes_ += data.size();
    }
    return status;
}

absl::Status FileWal::CreateSegmentLocked(Lsn first_lsn) {
    fs::path path = dir_ / SegmentFileName(first_lsn);
    file_ = std::fopen(path.c_str(), "wbx");
    if (file_ == nullptr) {
        failed_ = true;
        return ErrnoStatus(errno, "cannot create wal segment", path);
    }
    segments_.push_back(Segment{first_lsn, std::move(path)});
    segment_bytes_ = 0;
    HECTOR_RETURN_IF_ERROR(WriteLocked(std::as_bytes(std::span(kSegmentHeader))));
    auto status = SyncDirectory(dir_);
    failed_ = !status.ok();
    return status;
}

absl::StatusOr<Lsn> FileWal::Append(uint16_t type, std::string_view payload) {
    if (payload.size() > std::numeric_limits<uint32_t>::max()) {
        return absl::InvalidArgumentError(absl::StrCat("wal payload too large: ", payload.size(), " bytes"));
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (failed_) {
        return FailedStateError();
    }
    const Lsn lsn = last_lsn_.load(std::memory_order_relaxed) + 1;
    if (lsn > segments_.back().first_lsn && segment_bytes_ + kRecordHeaderSize + payload.size() > options_.segment_bytes) {
        HECTOR_RETURN_IF_ERROR(RotateLocked());
    }
    // 整条记录先编码到内存，再一次写入，失败时不会只写出记录头。
    StringByteWriter record;
    HECTOR_RETURN_IF_ERROR(record.WriteU32(static_cast<uint32_t>(payload.size())));
    HECTOR_RETURN_IF_ERROR(record.WriteU64(lsn));
    HECTOR_RETURN_IF_ERROR(record.WriteU16(type));
    HECTOR_RETURN_IF_ERROR(record.WriteU32(Crc(record.data())));
    HECTOR_RETURN_IF_ERROR(record.WriteU32(Crc(payload)));
    HECTOR_RETURN_IF_ERROR(record.WriteBytes(std::as_bytes(std::span(payload))));
    HECTOR_RETURN_IF_ERROR(WriteLocked(std::as_bytes(std::span(record.data()))));
    last_lsn_.store(lsn, std::memory_order_release);
    return lsn;
}

absl::Status FileWal::SyncUpTo(Lsn lsn) {
    std::lock_guard<std::mutex> lock(mu_);
    if (failed_) {
        return FailedStateError();
    }
    return SyncLocked(lsn);
}

absl::Status FileWal::SyncLocked(Lsn lsn) {
    // 已被之前的刷盘（可能来自其他线程）覆盖；lsn == 0 也走这里。
    if (lsn <= synced_lsn_) {
        return absl::OkStatus();
    }
    return SyncCurrentLocked();
}

absl::Status FileWal::SyncCurrentLocked() {
    if (auto status = FullSync(file_, segments_.back().path); !status.ok()) {
        failed_ = true;
        return status;
    }
    synced_lsn_ = last_lsn_.load(std::memory_order_relaxed);
    return absl::OkStatus();
}

absl::Status FileWal::Replay(Lsn after, const WalVisitor &visit) {
    std::vector<Segment> segments;
    Lsn upto = 0;
    {
        // 先把缓冲里的记录交给操作系统，回放才能读到全部已追加的记录。
        // 回调期间不持锁，访问者可以调用本对象的其他方法。
        std::lock_guard<std::mutex> lock(mu_);
        if (!failed_) {
            if (std::fflush(file_) != 0) {
                failed_ = true;
                return ErrnoStatus(errno, "cannot flush wal segment", segments_.back().path);
            }
        }
        segments = segments_;
        upto = last_lsn_.load(std::memory_order_relaxed);
    }
    return ScanSegments(segments, segments.front().first_lsn,
                        [after, upto, &visit](const WalRecord &record) {
                            if (record.lsn <= after || record.lsn > upto) {
                                return absl::OkStatus();
                            }
                            return visit(record);
                        })
        .status();
}

absl::Status FileWal::Rotate() {
    std::lock_guard<std::mutex> lock(mu_);
    if (failed_) {
        return FailedStateError();
    }
    return RotateLocked();
}

absl::Status FileWal::RotateLocked() {
    const Lsn next_lsn = last_lsn_.load(std::memory_order_relaxed) + 1;
    if (segments_.back().first_lsn == next_lsn) {
        return absl::OkStatus(); // 当前段没有记录。
    }
    HECTOR_RETURN_IF_ERROR(SyncLocked(next_lsn - 1));
    const int rc = std::fclose(file_);
    file_ = nullptr;
    if (rc != 0) {
        failed_ = true;
        return ErrnoStatus(errno, "cannot close wal segment", segments_.back().path);
    }
    return CreateSegmentLocked(next_lsn);
}

absl::Status FileWal::SaveSnapshot(Lsn lsn, const std::function<absl::Status(ByteWriter &)> &save) {
    std::lock_guard lock(mu_);
    if (failed_) {
        return FailedStateError();
    }
    if (lsn != last_lsn()) {
        return absl::FailedPreconditionError("snapshot lsn must match wal tail");
    }
    const auto pending = dir_ / kPendingSnapshot;
    if (auto status = WriteSnapshot(pending, lsn, save); !status.ok()) {
        std::remove(pending.c_str());
        return status;
    }
    // 先持久化起始于 L+1 的空段。改名之前仍可以单凭旧快照和原日志恢复。
    HECTOR_RETURN_IF_ERROR(RotateLocked());
    HECTOR_RETURN_IF_ERROR(SyncCurrentLocked());
    if (std::rename(pending.c_str(), (dir_ / kSnapshot).c_str()) != 0) {
        return ErrnoStatus(errno, "cannot publish snapshot", pending);
    }
    HECTOR_RETURN_IF_ERROR(SyncDirectory(dir_));
    // 只在目录落盘后回收。回收中断不影响已发布快照的读取。
    segments_.erase(segments_.begin(), segments_.end() - 1);
    // 重新枚举，以便一并回收上次在发布与删除之间中断的旧段。
    HECTOR_ASSIGN_OR_RETURN(const auto files, ListSegments(dir_));
    for (const auto &segment : files) {
        if (segment.first_lsn <= lsn && ::unlink(segment.path.c_str()) != 0) {
            spdlog::warn("cannot reclaim covered wal segment {}: errno {}", segment.path.string(), errno);
        }
    }
    return SyncDirectory(dir_);
}

} // namespace

absl::StatusOr<std::unique_ptr<Wal>> OpenFileWal(const fs::path &dir, const FileWalOptions &options) {
    auto wal = std::make_unique<FileWal>(dir, options);
    HECTOR_RETURN_IF_ERROR(wal->Init());
    return wal;
}

} // namespace hector
