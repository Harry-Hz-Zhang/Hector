module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

module hector.index;
import hector.common;
import hector.distance;
import :top_k;

namespace hector {
namespace {
uint64_t SplitMix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}
} // namespace

HnswIndex::HnswIndex(uint32_t dim, MetricType metric, const HnswConfig &config, const DenseVectorAccessor *accessor, DistanceKernel kernel)
    : dim_(dim), config_(config), accessor_(accessor), distance_(GetDistanceFn(metric, kernel)), mixed_seed_(SplitMix64(config.seed)),
      level_scale_(1.0 / std::log(config.m)) {}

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

Hit HnswIndex::Score(std::span<const float> query, RowId id) const {
    return {id, SanitizeDistance(distance_(query.data(), accessor_->Get(id).data(), dim_))};
}

std::vector<Hit> HnswIndex::SearchLayer(std::span<const float> query, std::span<const Hit> entries, int layer, uint32_t ef, const RowFilter &filter,
                                        VisitedList &visited) const {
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
    while (!candidates.empty() && best.Admits(candidates.top().distance)) {
        const RowId current = candidates.top().row_id;
        candidates.pop();
        for (RowId neighbor : Neighbors(current, layer)) {
            if (visited.Mark(neighbor)) {
                offer(Score(query, neighbor));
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

void HnswIndex::Add(RowId id) {
    std::unique_lock lock(mu_);
    const int height = SampleLevel(id);
    if (level_.size() <= id) {
        const size_t rows = static_cast<size_t>(id) + 1;
        level_.resize(rows, -1);
        links0_.resize(rows * (1 + Limit(0)));
        upper_.resize(rows);
    }
    level_[id] = static_cast<int8_t>(height);
    upper_[id].resize(static_cast<size_t>(height) * (1 + Limit(1)));
    ++count_;
    if (max_level_ >= 0) {
        const auto query = accessor_->Get(id);
        const auto all = RowFilter::AllowAll(accessor_->size());
        std::vector<Hit> entries{Score(query, entry_)};
        for (int layer = max_level_; layer >= 0; --layer) {
            const bool connect = layer <= height;
            entries = SearchLayer(query, entries, layer, connect ? config_.ef_construction : 1, all, insert_visited_);
            if (connect) {
                // 下探时保留整个候选集，选边只影响当前层。
                const auto selected = Select(entries, config_.m);
                auto slots = Slots(id, layer);
                slots[0] = static_cast<uint32_t>(selected.size());
                std::copy(selected.begin(), selected.end(), slots.begin() + 1);
                for (RowId neighbor : selected) {
                    LinkBack(neighbor, id, layer);
                }
            }
        }
    }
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
    thread_local VisitedList visited;
    const auto all = RowFilter::AllowAll(accessor_->size());
    std::vector<Hit> entries{Score(query, entry_)};
    for (int layer = max_level_; layer > 0; --layer) {
        entries = SearchLayer(query, entries, layer, 1, all, visited);
    }
    auto hits = SearchLayer(query, entries, 0, std::max(top_k, params.ef_search), filter, visited);
    hits.resize(std::min<size_t>(hits.size(), top_k));
    return hits;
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
    return bytes;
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
