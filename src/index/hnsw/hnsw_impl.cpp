module;
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import hector.distance;
import :top_k;
import :int8;

namespace hector {
namespace {
uint64_t SplitMix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}
} // namespace

HnswIndex::HnswIndex(uint32_t dim, MetricType metric, const HnswConfig &config, const DenseVectorAccessor *accessor, DistanceKernel kernel,
                     bool int8_quantization)
    : dim_(dim), config_(config), accessor_(accessor), metric_(metric), kernel_(kernel), distance_(GetDistanceFn(metric, kernel)),
      mixed_seed_(SplitMix64(config.seed)), level_scale_(1.0 / std::log(config.m)),
      codes_(int8_quantization ? std::make_unique<Int8Codes>(dim, metric, kernel) : nullptr) {}

HnswIndex::~HnswIndex() = default;

int HnswIndex::SampleLevel(RowId id) const {
    const auto bits = SplitMix64(mixed_seed_ ^ id) >> 11U;
    const double u = static_cast<double>(std::max<uint64_t>(1, bits)) * 0x1p-53;
    return std::min(16, static_cast<int>(-std::log(u) * level_scale_));
}

void HnswIndex::VisitedList::Begin(size_t rows) {
    if (marks.size() < rows) {
        marks.resize(rows);
    }
    if (++epoch == 0) {
        std::fill(marks.begin(), marks.end(), 0);
        epoch = 1;
    }
}

bool HnswIndex::VisitedList::Mark(RowId id) { return std::exchange(marks[id], epoch) != epoch; }

uint32_t HnswIndex::Limit(int layer) const { return layer == 0 ? 2 * config_.m : config_.m; }

// 每段第一个槽是度数。底层连续存放，较高层只为升层的节点分配。
std::span<RowId> HnswIndex::Slots(RowId id, int layer) {
    const size_t stride = 1 + Limit(layer);
    return layer == 0 ? std::span(links0_).subspan(id * stride, stride) : std::span(upper_[id]).subspan((layer - 1) * stride, stride);
}

std::span<const RowId> HnswIndex::Neighbors(RowId id, int layer) const {
    const size_t stride = 1 + Limit(layer);
    const auto slots = layer == 0 ? std::span(links0_).subspan(id * stride, stride) : std::span(upper_[id]).subspan((layer - 1) * stride, stride);
    return slots.subspan(1, slots[0]);
}

// 仅离线建图使用。按行号分组，同一时刻只锁住一组，锁外做搜索。
struct HnswIndex::BuildLocks {
    std::mutex entry;
    std::vector<std::mutex> stripes = std::vector<std::mutex>(1024);
    std::mutex &For(RowId id) { return stripes[id % stripes.size()]; }
};

std::span<const RowId> HnswIndex::ReadNeighbors(RowId id, int layer, BuildLocks *locks, std::vector<RowId> &snapshot) const {
    if (!locks) {
        return Neighbors(id, layer);
    }
    std::lock_guard guard(locks->For(id));
    const auto links = Neighbors(id, layer);
    snapshot.assign(links.begin(), links.end());
    return snapshot;
}

Hit HnswIndex::Score(std::span<const float> query, RowId id) const {
    return {id, SanitizeDistance(distance_(query.data(), accessor_->Get(id).data(), dim_))};
}

template <class ScoreFn>
std::vector<Hit> HnswIndex::SearchLayer(const ScoreFn &score, std::span<const Hit> entries, int layer, uint32_t ef, const RowFilter &filter,
                                        VisitedList &visited, BuildLocks *locks) const {
    visited.Begin(level_.size());
    auto farther = [](const Hit &a, const Hit &b) { return HitLess(b, a); };
    std::priority_queue<Hit, std::vector<Hit>, decltype(farther)> candidates;
    TopK best(ef, level_.size());
    // 导航保留等距点和不可见的桥接点，只有结果堆限制可见性。
    auto offer = [&](Hit hit) {
        if (best.Admits(hit.distance)) {
            candidates.push(hit);
            if (filter.Allows(hit.row_id)) {
                best.Push(hit);
            }
        }
    };
    for (const auto &entry : entries) {
        visited.Mark(entry.row_id);
        offer(entry);
    }
    std::vector<RowId> snapshot;
    while (!candidates.empty() && best.Admits(candidates.top().distance)) {
        const RowId current = candidates.top().row_id;
        candidates.pop();
        for (RowId neighbor : ReadNeighbors(current, layer, locks, snapshot)) {
            if (visited.Mark(neighbor)) {
                offer(score(neighbor));
            }
        }
    }
    return std::move(best).Take();
}

// Algorithm 4：只保留比任何已选邻居更靠近目标的候选。
std::vector<RowId> HnswIndex::Select(std::span<const Hit> sorted, uint32_t limit) const {
    std::vector<RowId> selected;
    selected.reserve(limit);
    for (const auto &candidate : sorted) {
        const auto row = accessor_->Get(candidate.row_id);
        if (std::all_of(selected.begin(), selected.end(), [&](RowId other) { return candidate.distance < Score(row, other).distance; })) {
            selected.push_back(candidate.row_id);
            if (selected.size() == limit) {
                break;
            }
        }
    }
    return selected;
}

void HnswIndex::LinkBack(RowId from, RowId to, int layer) {
    auto slots = Slots(from, layer);
    if (slots[0] < Limit(layer)) {
        ++slots[0];
        slots[slots[0]] = to;
        return;
    }
    const auto row = accessor_->Get(from);
    std::vector<Hit> choices;
    choices.reserve(slots.size());
    for (const RowId id : slots.subspan(1)) {
        choices.push_back(Score(row, id));
    }
    choices.push_back(Score(row, to));
    std::sort(choices.begin(), choices.end(), HitLess);
    const auto kept = Select(choices, Limit(layer));
    slots[0] = static_cast<uint32_t>(kept.size());
    std::copy(kept.begin(), kept.end(), slots.begin() + 1);
}

void HnswIndex::Allocate(size_t rows) {
    level_.resize(rows, -1);
    links0_.resize(rows * (1 + Limit(0)));
    upper_.resize(rows);
}

void HnswIndex::Prepare(RowId id) {
    if (codes_) {
        codes_->Add(id, accessor_->Get(id));
    }
    const int height = SampleLevel(id);
    level_[id] = static_cast<int8_t>(height);
    upper_[id].resize(static_cast<size_t>(height) * (1 + Limit(1)));
    ++count_;
}

void HnswIndex::Add(RowId id) {
    std::unique_lock lock(mu_);
    if (level_.size() <= id) {
        Allocate(static_cast<size_t>(id) + 1);
    }
    Prepare(id);
    Connect(id, insert_visited_, nullptr);
}

void HnswIndex::Build(std::span<const RowId> ids, uint32_t threads) {
    std::unique_lock lock(mu_);
    if (ids.empty()) {
        return;
    }
    Allocate(static_cast<size_t>(*std::max_element(ids.begin(), ids.end())) + 1);
    for (RowId id : ids) {
        Prepare(id);
    }
    entry_ = ids.front();
    max_level_ = static_cast<uint8_t>(level_[entry_]);
    const auto worker_count = std::min<size_t>(threads, ids.size() - 1);
    if (worker_count <= 1) {
        for (RowId id : ids.subspan(1)) {
            Connect(id, insert_visited_, nullptr);
        }
        return;
    }
    BuildLocks locks;
    std::atomic<size_t> next{1};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (size_t t = 0; t < worker_count; ++t) {
        workers.emplace_back([&] {
            VisitedList visited;
            for (;;) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= ids.size()) {
                    break;
                }
                Connect(ids[i], visited, &locks);
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
}

void HnswIndex::Connect(RowId id, VisitedList &visited, BuildLocks *locks) {
    const int height = static_cast<uint8_t>(level_[id]);
    RowId entry;
    int highest;
    {
        auto guard = locks ? std::unique_lock(locks->entry) : std::unique_lock<std::mutex>();
        entry = entry_;
        highest = max_level_;
    }
    if (highest >= 0) {
        const auto query = accessor_->Get(id);
        const auto all = RowFilter::AllowAll(accessor_->size());
        const auto score = [&](RowId other) { return Score(query, other); };
        std::vector<Hit> entries{score(entry)};
        const int top = std::min(height, highest);
        std::vector<std::vector<RowId>> forward;
        if (locks) {
            forward.resize(top + 1);
        }
        // 先写好所有层，再允许其他线程从任意一条回边发现新行。
        for (int layer = highest; layer >= 0; --layer) {
            const bool connect = layer <= height;
            entries = SearchLayer(score, entries, layer, connect ? config_.ef_construction : 1, all, visited, locks);
            if (connect) {
                auto selected = Select(entries, config_.m);
                auto slots = Slots(id, layer);
                slots[0] = static_cast<uint32_t>(selected.size());
                std::copy(selected.begin(), selected.end(), slots.begin() + 1);
                if (locks) {
                    forward[layer] = std::move(selected);
                }
            }
        }
        // 首条回边发布后其他线程就能向本行连边。只回写原始选择，避免重复。
        for (int layer = top; layer >= 0; --layer) {
            const auto neighbors = locks ? std::span<const RowId>(forward[layer]) : Neighbors(id, layer);
            for (RowId neighbor : neighbors) {
                auto guard = locks ? std::unique_lock(locks->For(neighbor)) : std::unique_lock<std::mutex>();
                LinkBack(neighbor, id, layer);
            }
        }
    }
    auto guard = locks ? std::unique_lock(locks->entry) : std::unique_lock<std::mutex>();
    if (height > max_level_) {
        entry_ = id;
        max_level_ = height;
    }
}

std::vector<Hit> HnswIndex::Search(std::span<const float> query, uint32_t top_k, const SearchParams &params, const RowFilter &filter) const {
    std::shared_lock lock(mu_);
    if (max_level_ < 0) {
        return {};
    }
    const auto candidates = codes_ ? RerankCount(top_k, params.rerank_candidates) : top_k;
    const auto ef = std::max(candidates, params.ef_search);
    // 可见行不足 ef 时图搜索无法填满堆，直接对这些行精确打分。
    if (const auto visible = filter.VisibleBelow(ef)) {
        TopK best(top_k, visible->size());
        for (RowId id : *visible) {
            if (id < level_.size() && level_[id] >= 0) {
                best.Push(Score(query, id));
            }
        }
        return std::move(best).Take();
    }
    thread_local VisitedList visited;
    const auto search = [&](const auto &score) {
        const auto all = RowFilter::AllowAll(accessor_->size());
        std::vector<Hit> entries{score(entry_)};
        for (int layer = max_level_; layer > 0; --layer) {
            entries = SearchLayer(score, entries, layer, 1, all, visited);
        }
        auto hits = SearchLayer(score, entries, 0, ef, filter, visited);
        hits.resize(std::min<size_t>(hits.size(), candidates));
        return hits;
    };
    const auto exact = [&](RowId id) { return Score(query, id); };
    if (!codes_) {
        return search(exact);
    }
    return Rerank(search(codes_->Scorer(query)), top_k, exact);
}

size_t HnswIndex::Size() const {
    std::shared_lock lock(mu_);
    return count_;
}

int HnswIndex::LevelOf(RowId id) const {
    std::shared_lock lock(mu_);
    return level_[id];
}

size_t HnswIndex::MemoryBytes() const {
    std::shared_lock lock(mu_);
    size_t bytes = level_.capacity() * sizeof(int8_t) + links0_.capacity() * sizeof(RowId) + upper_.capacity() * sizeof(std::vector<RowId>);
    for (const auto &links : upper_) {
        bytes += links.capacity() * sizeof(RowId);
    }
    return bytes + (codes_ ? codes_->MemoryBytes() : 0);
}

size_t HnswIndex::DeletedNodes(const ConcurrentBitmap &tombstones) const {
    std::shared_lock lock(mu_);
    size_t deleted = 0;
    for (RowId id = 0; id < level_.size(); ++id) {
        if (level_[id] >= 0 && tombstones.Test(id)) {
            ++deleted;
        }
    }
    return deleted;
}

std::unique_ptr<HnswIndex> HnswIndex::RebuildLive(RowId published, const ConcurrentBitmap &tombstones, uint32_t threads) const {
    std::vector<RowId> live;
    {
        std::shared_lock lock(mu_);
        live.reserve(count_);
        for (RowId id = 0; id < level_.size() && id < published; ++id) {
            if (level_[id] >= 0 && !tombstones.Test(id)) {
                live.push_back(id);
            }
        }
    }
    auto fresh = std::make_unique<HnswIndex>(dim_, metric_, config_, accessor_, kernel_, codes_ != nullptr);
    fresh->Build(live, threads);
    return fresh;
}

GraphStats HnswIndex::Stats() const {
    std::shared_lock lock(mu_);
    GraphStats result;
    result.nodes = count_;
    if (max_level_ < 0) {
        return result;
    }
    result.nodes_per_level.resize(max_level_ + 1);
    result.mean_degree.resize(max_level_ + 1);
    result.max_degree.resize(max_level_ + 1);
    for (RowId id = 0; id < level_.size(); ++id) {
        for (int layer = 0; layer <= level_[id]; ++layer) {
            ++result.nodes_per_level[layer];
            const auto degree = static_cast<uint32_t>(Neighbors(id, layer).size());
            result.mean_degree[layer] += degree;
            result.max_degree[layer] = std::max(result.max_degree[layer], degree);
        }
    }
    for (int layer = 0; layer <= max_level_; ++layer) {
        result.mean_degree[layer] /= static_cast<double>(result.nodes_per_level[layer]);
    }
    std::vector<RowId> queue{entry_};
    std::vector<bool> seen(level_.size());
    seen[entry_] = true;
    for (size_t i = 0; i < queue.size(); ++i) {
        for (RowId id : Neighbors(queue[i], 0)) {
            if (!seen[id]) {
                queue.push_back(id);
                seen[id] = true;
            }
        }
    }
    result.level0_reachable = queue.size();
    return result;
}
} // namespace hector
